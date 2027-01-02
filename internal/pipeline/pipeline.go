// Package pipeline generates text with a model whose layers are split into
// stages, each run by an executor that may be on another machine.
package pipeline

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/rrambul/shardwave/internal/executor"
	"github.com/rrambul/shardwave/internal/protocol"
)

const (
	releaseTimeout = 5 * time.Second

	// A long prefill is split, so that its activations fit in a frame. Only a
	// cache makes that possible. The first part shows the hidden size; it fits
	// for hidden sizes up to 16384.
	firstPassTokens = 250
	maxPassTokens   = 1024
	maxActivations  = protocol.MaxPayloadSize - 1024 // leaves room for the headers
)

// Stage is a range of layers, such as "gpt2/0:6", and where it runs.
type Stage struct {
	ID       executor.StageID
	Executor executor.Executor
}

// Pipeline is a model split into stages.
type Pipeline struct {
	stages []Stage
}

// Options controls one generation.
type Options struct {
	MaxTokens   int
	UseCache    bool    // send only the new token after the first step
	Temperature float64 // 0 always picks the most likely token
	Seed        uint64
	KeepLogits  bool // fill Step.Logits

	StageTimeout time.Duration // limit for one request to a stage; 0 is none
	// RetryFor is how long to keep trying to get past a lost stage, from its
	// first failure since the last progress; 0 gives up at once. An attempt that
	// is under way may finish later.
	RetryFor time.Duration
	OnRetry  func(error) // told about each failure that is retried, unless nil
}

// stagePicks reports whether the last stage picks the token, so that the logits
// need not travel. A random choice stays here, where a recovery cannot lose the
// state of the generator.
func (o Options) stagePicks() bool { return o.Temperature == 0 && !o.KeepLogits }

// Validate reports whether Generate accepts o.
func (o Options) Validate() error {
	if o.MaxTokens <= 0 {
		return fmt.Errorf("pipeline: MaxTokens is %d, want at least 1", o.MaxTokens)
	}
	if !(o.Temperature >= 0) || math.IsInf(o.Temperature, 1) { // the negation also catches NaN
		return fmt.Errorf("pipeline: temperature %v is not a finite number from 0", o.Temperature)
	}
	if o.StageTimeout < 0 || o.RetryFor < 0 {
		return fmt.Errorf("pipeline: StageTimeout %v and RetryFor %v must not be negative", o.StageTimeout, o.RetryFor)
	}
	return nil
}

// Result is what a generation produced and what it cost. Neither Text nor
// Tokens includes the prompt or the end-of-sequence token.
type Result struct {
	Text         string
	Tokens       []int64
	PromptTokens int
	Steps        []Step
	Recoveries   int // interruptions overcome, each in one or more attempts
}

// Step is what it takes to get one token. A long prefill passes through the
// stages in several parts, which Stages adds up.
type Step struct {
	Tokens int           // length of the input
	Wall   time.Duration // until the new token was decoded
	Stages []StageStats
	Decode StageStats // turning tokens into text; zero if the token ended the text
	Logits []float32  // nil unless Options.KeepLogits is set

	// Recovered marks a step that is not comparable to others: a failure
	// interrupted it, or one in the step before made it fill the caches again.
	// Wall then includes the failed attempts and the waiting, Tokens and Stages
	// only the attempt that succeeded.
	Recovered bool
}

// StageStats is the cost of one stage in one step. Bytes count tensor data
// without headers.
type StageStats struct {
	Stage    executor.StageID
	Wall     time.Duration
	Compute  time.Duration
	BytesIn  int
	BytesOut int
}

// Overhead returns the time spent on anything but computing.
func (s StageStats) Overhead() time.Duration { return s.Wall - s.Compute }

func (s StageStats) plus(o StageStats) StageStats {
	return StageStats{
		Stage: o.Stage, Wall: s.Wall + o.Wall, Compute: s.Compute + o.Compute,
		BytesIn: s.BytesIn + o.BytesIn, BytesOut: s.BytesOut + o.BytesOut,
	}
}

// New returns a pipeline over stages, whose IDs must pass Check.
func New(stages []Stage) (*Pipeline, error) {
	ids := make([]executor.StageID, len(stages))
	for i, s := range stages {
		if s.Executor == nil {
			return nil, fmt.Errorf("pipeline: stage %q has no executor", s.ID)
		}
		ids[i] = s.ID
	}
	if err := Check(ids); err != nil {
		return nil, err
	}
	return &Pipeline{stages: slices.Clone(stages)}, nil
}

// Check reports whether stages cover one model from layer 0 without gaps. How
// many layers the model has is known only to its executors.
func Check(stages []executor.StageID) error {
	if len(stages) == 0 {
		return errors.New("pipeline: no stages")
	}
	var model string
	next := 0
	for i, id := range stages {
		m, first, end, err := ParseStage(id)
		if err != nil {
			return err
		}
		if i == 0 {
			model = m
		}
		switch {
		case m != model:
			return fmt.Errorf("pipeline: stage %q is not part of model %q", id, model)
		case first != next:
			return fmt.Errorf("pipeline: stage %q starts at layer %d, want %d", id, first, next)
		}
		next = end
	}
	return nil
}

// ParseStage splits a stage ID into its model and nonempty layer range.
func ParseStage(id executor.StageID) (model string, first, end int, err error) {
	bad := fmt.Errorf(`pipeline: stage %q does not look like "model/0:6"`, id)
	i := strings.LastIndex(string(id), "/") // the model name may contain slashes
	if i <= 0 {
		return "", 0, 0, bad
	}
	from, to, ok := strings.Cut(string(id[i+1:]), ":")
	if !ok {
		return "", 0, 0, bad
	}
	first, err1 := strconv.Atoi(from)
	end, err2 := strconv.Atoi(to)
	if err1 != nil || err2 != nil || first < 0 || end <= first {
		return "", 0, 0, bad
	}
	return string(id[:i]), first, end, nil
}

// Generate continues prompt until the model ends the text or MaxTokens is
// reached. It calls onText, unless nil, with each piece of Result.Text as it
// becomes available. On error the Result holds what was generated before it.
//
// With Options.RetryFor it survives the loss of a stage: it runs the prompt and
// the tokens so far through all stages in a new session, and goes on.
func (p *Pipeline) Generate(ctx context.Context, prompt string, opts Options, onText func(string)) (res Result, err error) {
	if err := opts.Validate(); err != nil {
		return Result{}, err
	}
	sample := newSampler(opts.Temperature, opts.Seed)
	g := &generation{p: p, opts: opts, session: executor.NewSession()}
	defer func() {
		res.Recoveries = g.recoveries
		err = errors.Join(err, g.close(ctx))
	}()

	eos, err := g.tokens(ctx, "eos", nil)
	if err != nil {
		return res, err
	}
	seq, err := g.tokens(ctx, "encode", []byte(prompt)) // grows by each new token
	if err != nil {
		return res, err
	}
	if len(seq) == 0 {
		return res, errors.New("pipeline: prompt has no tokens")
	}

	res.PromptTokens = len(seq)
	out := textStream{onText: onText}
	defer func() {
		out.flush()
		res.Text = out.text.String()
	}()

	for len(res.Tokens) < opts.MaxTokens {
		if err := ctx.Err(); err != nil {
			return res, err
		}
		start, recoveries := time.Now(), g.recoveries
		refill := opts.UseCache && g.cached == 0 && len(res.Tokens) > 0
		var step Step
		finish := func() {
			step.Recovered = refill || g.recoveries > recoveries
			step.Wall = time.Since(start)
			res.Steps = append(res.Steps, step)
		}
		var last protocol.Tensor
		err := g.try(ctx, func() (err error) {
			step.Tokens = len(seq) - g.cached
			last, step.Stages, err = g.forward(ctx, seq)
			return err
		})
		if err != nil {
			return res, err
		}
		token, logits, err := g.next(sample, last)
		if err != nil {
			return res, err
		}
		if opts.KeepLogits {
			step.Logits = logits
		}
		if slices.Contains(eos, token) {
			finish()
			return res, nil
		}
		seq = append(seq, token)
		var text []byte
		err = g.try(ctx, func() (err error) {
			// The whole text each time: a character can span tokens.
			text, step.Decode, err = g.decode(ctx, seq[res.PromptTokens:])
			return err
		})
		if err != nil {
			return res, err // without token, to keep Tokens in step with Text
		}
		res.Tokens = append(res.Tokens, token)
		finish()
		if err := out.update(text); err != nil {
			return res, err
		}
	}
	return res, nil
}

// forward runs every stage on the tokens of seq that are not cached and
// returns the output of the last stage.
func (g *generation) forward(ctx context.Context, seq []int64) (protocol.Tensor, []StageStats, error) {
	stats := make([]StageStats, len(g.p.stages))
	pos := g.cached
	for g.opts.UseCache {
		n := g.passTokens()
		if len(seq)-pos <= n {
			break
		}
		if _, err := g.pass(ctx, pos, seq[pos:pos+n], stats); err != nil {
			return protocol.Tensor{}, nil, err
		}
		pos += n
	}
	x, err := g.pass(ctx, pos, seq[pos:], stats)
	if err != nil {
		return protocol.Tensor{}, nil, err
	}
	if g.opts.UseCache {
		g.cached = len(seq)
	}
	return x, stats, nil
}

// passTokens returns how many tokens one pass may have.
func (g *generation) passTokens() int {
	switch {
	case len(g.p.stages) == 1: // no activations leave the stage
		return maxPassTokens
	case g.hidden == 0:
		return firstPassTokens
	}
	return max(1, min(maxPassTokens, maxActivations/(4*g.hidden)))
}

// stageID returns the name to call stage i by.
func (g *generation) stageID(i int) executor.StageID {
	id := g.p.stages[i].ID
	if i == len(g.p.stages)-1 && g.opts.stagePicks() {
		return id + "/next"
	}
	return id
}

// next returns the token that the last stage picked, or draws one from its
// logits and returns them too.
func (g *generation) next(sample *sampler, x protocol.Tensor) (int64, []float32, error) {
	last := g.stageID(len(g.p.stages) - 1)
	if g.opts.stagePicks() {
		if x.DType != protocol.I64 || !slices.Equal(x.Shape, []int{1}) {
			return 0, nil, fmt.Errorf("pipeline: stage %q returned dtype %v of shape %v, want one I64 token", last, x.DType, x.Shape)
		}
		ids, err := x.Int64s()
		if err != nil {
			return 0, nil, stageError(last, err)
		}
		return ids[0], nil, nil
	}
	if x.DType != protocol.F32 || len(x.Shape) != 2 || x.Shape[0] != 1 || x.Shape[1] == 0 {
		return 0, nil, fmt.Errorf("pipeline: final stage %q does not end the model: it returned dtype %v of shape %v, want F32 logits [1 vocab]", last, x.DType, x.Shape)
	}
	logits, err := x.Float32s()
	if err != nil {
		return 0, nil, stageError(last, err)
	}
	token, err := sample.next(logits)
	return token, logits, err
}

// pass sends input through every stage once and adds the cost to stats.
func (g *generation) pass(ctx context.Context, pos int, input []int64, stats []StageStats) (protocol.Tensor, error) {
	x := protocol.NewI64(input, 1, len(input))
	for i, s := range g.p.stages {
		id := g.stageID(i)
		out, cost, err := execute(ctx, g.opts.StageTimeout, s.Executor, executor.Request{
			Session: g.session, Stage: id, UseCache: g.opts.UseCache, Pos: pos, Input: x,
		})
		if err != nil {
			return protocol.Tensor{}, err
		}
		stats[i] = stats[i].plus(cost)
		x = out
		if i < len(g.p.stages)-1 {
			if x.DType != protocol.F32 || len(x.Shape) != 3 || x.Shape[0] != 1 || x.Shape[1] != len(input) {
				return protocol.Tensor{}, fmt.Errorf("pipeline: stage %q returned dtype %v of shape %v, want F32 [1 %d hidden]", s.ID, x.DType, x.Shape, len(input))
			}
			g.hidden = x.Shape[2]
		}
	}
	return x, nil
}

// execute runs req on e, for at most timeout unless that is 0.
func execute(ctx context.Context, timeout time.Duration, e executor.Executor, req executor.Request) (protocol.Tensor, StageStats, error) {
	limited := ctx
	if timeout > 0 {
		var cancel context.CancelFunc
		limited, cancel = context.WithTimeoutCause(ctx, timeout, ErrStageTimeout)
		defer cancel()
	}
	start := time.Now()
	resp, err := e.Execute(limited, req)
	if err != nil {
		// The cause tells this limit from a deadline that ctx had already.
		if errors.Is(err, context.DeadlineExceeded) && errors.Is(context.Cause(limited), ErrStageTimeout) && ctx.Err() == nil {
			err = fmt.Errorf("%w: limit %v", ErrStageTimeout, timeout)
		}
		return protocol.Tensor{}, StageStats{}, stageError(req.Stage, err)
	}
	return resp.Output, StageStats{
		Stage: req.Stage, Wall: time.Since(start), Compute: resp.Compute,
		BytesIn: len(req.Input.Data), BytesOut: len(resp.Output.Data),
	}, nil
}

// Devices returns where each stage computes, such as "mps" or "cuda".
func (p *Pipeline) Devices(ctx context.Context) (devices []string, err error) {
	session := executor.NewSession()
	defer func() { err = errors.Join(err, p.release(ctx, session)) }()
	for _, s := range p.stages {
		out, _, err := execute(ctx, 0, s.Executor, executor.Request{
			Session: session, Stage: s.ID + "/device", Input: protocol.NewU8(nil),
		})
		if err != nil {
			return nil, err
		}
		devices = append(devices, string(out.Data))
	}
	return devices, nil
}

// textStage names one of the model's text stages, which come with layer 0.
func (p *Pipeline) textStage(name string) executor.StageID {
	return p.stages[0].ID + executor.StageID("/"+name)
}

func (g *generation) text(ctx context.Context, name string, input protocol.Tensor) (protocol.Tensor, StageStats, error) {
	return execute(ctx, g.opts.StageTimeout, g.p.stages[0].Executor, executor.Request{
		Session: g.session, Stage: g.p.textStage(name), Input: input,
	})
}

func (g *generation) tokens(ctx context.Context, name string, input []byte) ([]int64, error) {
	var out protocol.Tensor
	err := g.try(ctx, func() (err error) {
		out, _, err = g.text(ctx, name, protocol.NewU8(input))
		return err
	})
	if err != nil {
		return nil, err
	}
	ids, err := out.Int64s()
	if err != nil {
		return nil, stageError(g.p.textStage(name), err)
	}
	return ids, nil
}

func (g *generation) decode(ctx context.Context, tokens []int64) ([]byte, StageStats, error) {
	out, cost, err := g.text(ctx, "decode", protocol.NewI64(tokens, 1, len(tokens)))
	if err != nil {
		return nil, StageStats{}, err
	}
	if out.DType != protocol.U8 {
		return nil, StageStats{}, fmt.Errorf("pipeline: stage %q returned dtype %v, want U8", g.p.textStage("decode"), out.DType)
	}
	return out.Data, cost, nil
}

// release frees the session on every stage, even if ctx is cancelled.
func (p *Pipeline) release(ctx context.Context, session executor.Session) error {
	ctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), releaseTimeout)
	defer cancel()
	errs := make([]error, len(p.stages))
	var wg sync.WaitGroup
	for i, s := range p.stages {
		wg.Go(func() {
			if err := s.Executor.Release(ctx, session); err != nil {
				errs[i] = stageError(s.ID, err)
			}
		})
	}
	wg.Wait()
	return errors.Join(errs...)
}

func stageError(id executor.StageID, err error) error {
	return fmt.Errorf("pipeline: stage %q: %w", id, err)
}
