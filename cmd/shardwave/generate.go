package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"time"

	"github.com/rrambul/shardwave/internal/executor/python"
	"github.com/rrambul/shardwave/internal/pipeline"
)

// modelFlags are the flags that generate and bench share.
type modelFlags struct {
	stages, prompt, device, dtype, key *string
	maxTokens                          *int
}

func addModelFlags(fs *flag.FlagSet) modelFlags {
	return modelFlags{
		stages:    fs.String("stages", "", stagesUsage),
		prompt:    fs.String("prompt", "", "text to continue"),
		maxTokens: fs.Int("max-tokens", 32, "most tokens to generate"),
		device:    fs.String("device", "auto", deviceUsage),
		dtype:     fs.String("dtype", "f32", dtypeUsage),
		key:       fs.String("key", "", keyUsage),
	}
}

// parse checks what can be checked before any model is loaded. Whether the
// stages reach the model's last layer is not known until then.
func (m modelFlags) parse() ([]placement, error) {
	if *m.prompt == "" {
		return nil, errors.New("--prompt is required")
	}
	if *m.maxTokens < 1 {
		return nil, errors.New("--max-tokens must be at least 1")
	}
	if err := checkDevice(*m.device); err != nil {
		return nil, err
	}
	if err := checkDType(*m.dtype); err != nil {
		return nil, err
	}
	return parsePlacements(*m.stages)
}

func runGenerate(ctx context.Context, args []string, stdout, stderr io.Writer, log *slog.Logger) (err error) {
	fs := newFlags("generate", stderr)
	model := addModelFlags(fs)
	noCache := fs.Bool("no-cache", false, "send the whole sequence at every step")
	temperature := fs.Float64("temperature", 0, "randomness; 0 always picks the likeliest token")
	seed := fs.Uint64("seed", 0, "seed for a temperature above 0")
	stageTimeout := fs.Duration("stage-timeout", defaultStageTimeout,
		"how long a local worker may take for a request before it is restarted; an answer of a node may take twice as long")
	restartTimeout := fs.Duration("restart-timeout", defaultRestartTimeout, restartTimeoutUsage)
	retryFor := fs.Duration("retry-for", 2*time.Minute, "how long to keep trying to get past a lost stage; 0 gives up at once")
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	plan, err := model.parse()
	if err != nil {
		return usageError(fs, err)
	}
	if err := checkTimeout("--stage-timeout", *stageTimeout); err != nil {
		return usageError(fs, err)
	}
	if err := checkTimeout("--restart-timeout", *restartTimeout); err != nil {
		return usageError(fs, err)
	}
	if *retryFor < 0 {
		return usageError(fs, fmt.Errorf("--retry-for is %v, want 0 or more", *retryFor))
	}
	opts := pipeline.Options{
		MaxTokens:   *model.maxTokens,
		UseCache:    !*noCache,
		Temperature: *temperature,
		Seed:        *seed,
		// Twice the limit of a worker, so that the node that has the worker is
		// the first to notice, and says what is wrong.
		StageTimeout: 2 * *stageTimeout,
		RetryFor:     *retryFor,
		OnRetry:      func(err error) { log.Warn("generation interrupted, retrying", "err", err) },
	}
	if err := opts.Validate(); err != nil {
		return usageError(fs, err)
	}

	c, err := openCluster(ctx, *model.key, log)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, c.close()) }()
	ps, err := c.pipelines(ctx, python.Config{
		Device:         *model.device,
		DType:          *model.dtype,
		Stderr:         stderr,
		RequestTimeout: *stageTimeout,
		RestartTimeout: *restartTimeout,
	}, plan)
	if err != nil {
		return err
	}

	genCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	var writeErr error
	res, err := ps[0].Generate(genCtx, *model.prompt, opts, func(text string) {
		// Generate may flush a final piece of text after cancellation.
		if writeErr != nil {
			return
		}
		if _, writeErr = fmt.Fprint(stdout, text); writeErr != nil {
			cancel()
		}
	})
	if writeErr != nil {
		return writeErr
	}
	if _, writeErr = fmt.Fprintln(stdout); writeErr != nil {
		return errors.Join(err, writeErr)
	}
	writeSummary(stderr, res)
	return err
}

func writeSummary(w io.Writer, res pipeline.Result) {
	if len(res.Steps) == 0 {
		return
	}
	// Zero stands for a figure without any step that was not interrupted.
	s := summarize([]pipeline.Result{res})
	fmt.Fprintf(w, "\n%d prompt tokens, %d generated", res.PromptTokens, len(res.Tokens))
	if s.TokensPerSecond > 0 {
		fmt.Fprintf(w, ", %.1f tokens/s", s.TokensPerSecond)
	}
	if s.PrefillMs.P50 > 0 {
		fmt.Fprintf(w, ", prefill %.1f ms", s.PrefillMs.P50)
	}
	fmt.Fprintln(w)
	if res.Recoveries > 0 {
		fmt.Fprintf(w, "interruptions recovered from: %d, not included in the timings\n", res.Recoveries)
	}
	if s.TokenMs == (quantiles{}) {
		return // nothing but a prefill and interrupted steps
	}
	fmt.Fprintf(w, "after the prefill, p50 per token: %.1f ms\n", s.TokenMs.P50)
	for _, st := range s.Stages {
		fmt.Fprintf(w, "%-18s compute %.1f ms, overhead %.1f ms, last step %d bytes in, %d out\n",
			st.Stage, st.ComputeMs.P50, st.OverheadMs.P50, st.BytesIn.Last, st.BytesOut.Last)
	}
}

func ms(d time.Duration) float64 { return float64(d) / float64(time.Millisecond) }
