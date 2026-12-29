package pipeline

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"hash/fnv"
	"math"
	"math/rand/v2"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/rrambul/shardwave/internal/executor"
	"github.com/rrambul/shardwave/internal/protocol"
	"github.com/rrambul/shardwave/internal/transport"
)

const (
	layers0  executor.StageID = "m/0:2"
	layers1  executor.StageID = "m/2:3"
	vocab                     = "ab \xc3\xa9" // é takes two tokens
	latency                   = time.Millisecond
	shortRun                  = "ab a"
)

// lossyModel is two stages that can fail. Its logits depend on every token
// before them, so a token that is lost, repeated or sampled twice changes the
// text from there on. The text ends at length tokens, prompt included.
type lossyModel struct {
	length  int
	latency time.Duration
	// fault decides what happens to request n, counted from 0. A nil error lets
	// it through.
	fault   func(ctx context.Context, n int, s *lossyStage, req executor.Request) error
	release func(ctx context.Context, n int, s *lossyStage) error

	mu       sync.Mutex
	stages   []*lossyStage
	requests []executor.StageID
	releases int
}

type lossyStage struct {
	model    *lossyModel
	id       executor.StageID
	sessions map[executor.Session][]int64 // cached tokens; empty for one that only decodes
	released map[executor.Session]bool
}

func (s *lossyStage) Execute(ctx context.Context, req executor.Request) (executor.Response, error) {
	m := s.model
	m.mu.Lock()
	n := len(m.requests)
	m.requests = append(m.requests, req.Stage)
	m.mu.Unlock()
	select {
	case <-time.After(m.latency):
	case <-ctx.Done():
		return executor.Response{}, ctx.Err()
	}
	if m.fault != nil {
		if err := m.fault(ctx, n, s, req); err != nil {
			return executor.Response{}, err
		}
	}
	out, err := s.run(req)
	return executor.Response{Output: out, Compute: m.latency / 2}, err
}

func (s *lossyStage) run(req executor.Request) (protocol.Tensor, error) {
	s.model.mu.Lock()
	defer s.model.mu.Unlock()
	if s.released[req.Session] { // the release may take effect at any time
		return protocol.Tensor{}, errors.New("request in a session that was released")
	}
	cached := s.sessions[req.Session]
	s.sessions[req.Session] = cached
	switch req.Stage {
	case layers0 + "/eos":
		return protocol.NewI64([]int64{int64(len(vocab))}, 1), nil
	case layers0 + "/encode":
		ids := make([]int64, len(req.Input.Data))
		for i, b := range req.Input.Data {
			ids[i] = int64(strings.IndexByte(vocab, b))
		}
		return protocol.NewI64(ids, 1, len(ids)), nil
	case layers0 + "/decode":
		ids, err := req.Input.Int64s()
		text := make([]byte, len(ids))
		for i, id := range ids {
			text[i] = vocab[id]
		}
		return protocol.NewU8(text), err
	}

	var ids []int64
	if req.Stage == layers0 {
		in, err := req.Input.Int64s()
		if err != nil {
			return protocol.Tensor{}, err
		}
		ids = in
	} else {
		in, err := req.Input.Float32s()
		if err != nil {
			return protocol.Tensor{}, err
		}
		for _, v := range in {
			ids = append(ids, int64(v))
		}
	}
	seq := ids
	if req.Pos != 0 {
		if len(cached) != req.Pos {
			return protocol.Tensor{}, executor.ErrCacheMiss
		}
		seq = slices.Concat(cached, ids)
	}
	if req.UseCache {
		s.sessions[req.Session] = seq
	}
	if req.Stage == layers0 {
		hidden := make([]float32, len(ids))
		for i, id := range ids {
			hidden[i] = float32(id)
		}
		return protocol.NewF32(hidden, 1, len(ids), 1), nil
	}

	h := fnv.New64a()
	_ = binary.Write(h, binary.LittleEndian, seq) // a hash never fails
	rng := rand.New(rand.NewPCG(h.Sum64(), 0))    //nolint:gosec // must be the same in every run
	logits := make([]float32, len(vocab)+1)
	for i := range vocab {
		logits[i] = rng.Float32()
	}
	logits[len(vocab)] = float32(math.Inf(-1))
	if len(seq) >= s.model.length {
		logits[len(vocab)] = 1000
	}
	if req.Stage == layers1+"/next" {
		return protocol.NewI64([]int64{int64(slices.Index(logits, slices.Max(logits)))}, 1), nil
	}
	return protocol.NewF32(logits, 1, len(logits)), nil
}

func (s *lossyStage) Release(ctx context.Context, id executor.Session) error {
	m := s.model
	m.mu.Lock()
	n := m.releases
	m.releases++
	s.released[id] = true
	m.mu.Unlock()
	if m.release != nil {
		if err := m.release(ctx, n, s); err != nil {
			return err
		}
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	delete(s.sessions, id)
	return ctx.Err()
}

// loseSessions is what a worker that dies does.
func (s *lossyStage) loseSessions() {
	s.model.mu.Lock()
	defer s.model.mu.Unlock()
	clear(s.sessions)
}

type lossyRun struct {
	Result
	err      error
	pieces   []string
	retries  []error
	retryAt  []time.Duration // since the start
	took     time.Duration
	requests []executor.StageID
}

func (m *lossyModel) pipeline(t *testing.T) *Pipeline {
	t.Helper()
	m.stages = nil
	ids := []executor.StageID{layers0, layers1}
	stages := make([]Stage, len(ids))
	for i, id := range ids {
		s := &lossyStage{model: m, id: id, sessions: map[executor.Session][]int64{}, released: map[executor.Session]bool{}}
		m.stages = append(m.stages, s)
		stages[i] = Stage{ID: id, Executor: s}
	}
	p, err := New(stages)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

// generate runs m once and checks that no stage still holds a session when
// Generate returns. Its own callbacks come before those of opts and onText.
func (m *lossyModel) generate(ctx context.Context, t *testing.T, prompt string, opts Options, onText func(string)) lossyRun {
	t.Helper()
	p := m.pipeline(t)
	var run lossyRun
	start := time.Now()
	onRetry := opts.OnRetry
	opts.OnRetry = func(err error) {
		run.retries = append(run.retries, err)
		run.retryAt = append(run.retryAt, time.Since(start))
		if onRetry != nil {
			onRetry(err)
		}
	}
	run.Result, run.err = p.Generate(ctx, prompt, opts, func(s string) {
		run.pieces = append(run.pieces, s)
		if onText != nil {
			onText(s)
		}
	})
	run.took = time.Since(start)
	run.requests = m.requests
	for _, s := range m.stages {
		if len(s.sessions) != 0 {
			t.Errorf("stage %s still holds %d sessions", s.id, len(s.sessions))
		}
	}
	return run
}

func checkSameText(t *testing.T, got, want lossyRun) {
	t.Helper()
	if got.err != nil {
		t.Fatalf("Generate() error = %v", got.err)
	}
	if got.Text != want.Text || !slices.Equal(got.Tokens, want.Tokens) || got.PromptTokens != want.PromptTokens {
		t.Errorf("Generate() = %q, tokens %v, want %q, %v", got.Text, got.Tokens, want.Text, want.Tokens)
	}
	if !slices.Equal(got.pieces, want.pieces) {
		t.Errorf("streamed %q, want %q", got.pieces, want.pieces)
	}
}

// Every request of a generation fails once, in every way.
func TestRecoversFromAnyLostRequest(t *testing.T) {
	const timeout = time.Second
	faults := []struct {
		name string
		want error
		fail func(ctx context.Context, s *lossyStage, req executor.Request) error
	}{
		{"request lost", transport.ErrNotConnected, func(context.Context, *lossyStage, executor.Request) error {
			return transport.ErrNotConnected
		}},
		{"answer lost", transport.ErrNotConnected, func(_ context.Context, s *lossyStage, req executor.Request) error {
			_, err := s.run(req)
			return errors.Join(err, transport.ErrNotConnected)
		}},
		{"worker dies", executor.ErrStageDown, func(_ context.Context, s *lossyStage, _ executor.Request) error {
			s.loseSessions()
			return executor.ErrStageDown
		}},
		{"cache lost", executor.ErrCacheMiss, func(_ context.Context, s *lossyStage, _ executor.Request) error {
			s.loseSessions()
			return executor.ErrCacheMiss
		}},
		{"stage hangs", ErrStageTimeout, func(ctx context.Context, _ *lossyStage, _ executor.Request) error {
			<-ctx.Done()
			return ctx.Err()
		}},
	}
	texts := []struct {
		name   string
		prompt string
		tokens int
		eos    bool // the model ends the text, not MaxTokens
	}{
		{"max tokens", shortRun, 7, false},
		{"eos", shortRun, 7, true},
		{"prefill in three passes", strings.Repeat("ab ", 700), 3, false},
		{"prefill in other passes when resuming", strings.Repeat("a", maxPassTokens-1), 4, false},
	}
	for _, text := range texts {
		for _, useCache := range []bool{true, false} {
			for _, pick := range []struct {
				name        string
				temperature float64
				keepLogits  bool
			}{
				{"on the last stage", 0, false},
				{"from logits", 0, true},
				{"at random", 1, true},
			} {
				opts := Options{
					MaxTokens: text.tokens, UseCache: useCache, Temperature: pick.temperature, Seed: 3,
					KeepLogits: pick.keepLogits, StageTimeout: timeout, RetryFor: time.Minute,
				}
				length := math.MaxInt
				if text.eos {
					length = len(text.prompt) + text.tokens
					opts.MaxTokens++
				}
				for _, fault := range faults {
					name := fmt.Sprintf("%s/cache %t/%s/%s", text.name, useCache, pick.name, fault.name)
					t.Run(name, func(t *testing.T) {
						t.Parallel()
						synctest.Test(t, func(t *testing.T) {
							want := (&lossyModel{length: length, latency: latency}).generate(t.Context(), t, text.prompt, opts, nil)
							if want.err != nil || len(want.Tokens) != text.tokens || want.Recoveries != 0 {
								t.Fatalf("undisturbed run: %d tokens, %d recoveries, error %v", len(want.Tokens), want.Recoveries, want.err)
							}
							withLogits := opts
							withLogits.KeepLogits = true
							checkSameText(t, want, (&lossyModel{length: length, latency: latency}).generate(t.Context(), t, text.prompt, withLogits, nil))
							for lost, stage := range want.requests {
								m := &lossyModel{length: length, latency: latency}
								m.fault = func(ctx context.Context, n int, s *lossyStage, req executor.Request) error {
									if n != lost {
										return nil
									}
									return fault.fail(ctx, s, req)
								}
								got := m.generate(t.Context(), t, text.prompt, opts, nil)
								checkSameText(t, got, want)
								if got.Recoveries != 1 || len(got.retries) != 1 || !errors.Is(got.retries[0], fault.want) || !strings.Contains(got.retries[0].Error(), string(stage)) {
									t.Errorf("%d recoveries, told about %v, want one from %v of %s", got.Recoveries, got.retries, fault.want, stage)
								}
								checkSteps(t, got, want, lost, useCache)
								if t.Failed() {
									t.Fatalf("request %d of %d, to %s", lost, len(want.requests), stage)
								}
							}
						})
					})
				}
			}
		}
	}
}

// checkSteps compares the steps of a run that lost one request with want.
func checkSteps(t *testing.T, got, want lossyRun, lost int, useCache bool) {
	t.Helper()
	step := 0 // the one that was interrupted
	for _, stage := range want.requests[:lost] {
		if stage == layers0+"/decode" {
			step++
		}
	}
	stage := want.requests[lost]
	early := stage == layers0+"/eos" || stage == layers0+"/encode"
	inDecode := stage == layers0+"/decode"

	if len(got.Steps) != len(want.Steps) {
		t.Fatalf("%d steps, want %d", len(got.Steps), len(want.Steps))
	}
	for i, s := range got.Steps {
		normal := want.Steps[i]
		interrupted := !early && i == step
		// After a failed decode the caches of the new session are still empty.
		refilled := useCache && (interrupted && !inDecode && i > 0 || inDecode && i == step+1)
		if s.Recovered != (interrupted || refilled) {
			t.Errorf("Steps[%d].Recovered = %t", i, s.Recovered)
		}
		if !s.Recovered {
			if !reflect.DeepEqual(s, normal) {
				t.Errorf("Steps[%d] = %+v, want %+v", i, s, normal)
			}
			continue
		}
		wantTokens := normal.Tokens
		if refilled {
			wantTokens = want.PromptTokens + i
		}
		if s.Tokens != wantTokens || s.Stages[0].BytesIn != 8*wantTokens || !slices.Equal(s.Logits, normal.Logits) {
			t.Errorf("Steps[%d]: %d tokens in %d bytes, logits %v, want %d tokens, logits %v", i, s.Tokens, s.Stages[0].BytesIn, s.Logits, wantTokens, normal.Logits)
		}
		if interrupted && s.Wall < normal.Wall+minRetryDelay {
			t.Errorf("Steps[%d].Wall = %v hides the wait", i, s.Wall)
		}
	}
}

// Two failures anywhere, also of the request that repeats the first one.
func TestRecoversFromTwoLostRequests(t *testing.T) {
	for _, useCache := range []bool{true, false} {
		t.Run(fmt.Sprintf("cache %t", useCache), func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				opts := Options{MaxTokens: 5, UseCache: useCache, Temperature: 1, RetryFor: time.Minute}
				want := (&lossyModel{length: math.MaxInt, latency: latency}).generate(t.Context(), t, shortRun, opts, nil)
				for first := range want.requests {
					for second := first + 1; second < len(want.requests); second++ {
						m := &lossyModel{length: math.MaxInt, latency: latency}
						m.fault = func(_ context.Context, n int, s *lossyStage, _ executor.Request) error {
							if n != first && n != second {
								return nil
							}
							s.loseSessions()
							return executor.ErrStageDown
						}
						got := m.generate(t.Context(), t, shortRun, opts, nil)
						checkSameText(t, got, want)
						if len(got.retries) != 2 || got.Recoveries < 1 || got.Recoveries > 2 {
							t.Errorf("%d retries, %d recoveries", len(got.retries), got.Recoveries)
						}
						if t.Failed() {
							t.Fatalf("requests %d and %d", first, second)
						}
					}
				}
			})
		})
	}
}

func TestStageThatLostItsCacheRecovers(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		opts := Options{MaxTokens: 5, UseCache: true, RetryFor: time.Minute}
		want := (&lossyModel{length: math.MaxInt}).generate(t.Context(), t, shortRun, opts, nil)
		m := &lossyModel{length: math.MaxInt}
		// A worker that was restarted between two requests fails neither.
		m.fault = func(_ context.Context, n int, s *lossyStage, _ executor.Request) error {
			if n == 9 {
				s.loseSessions()
			}
			return nil
		}
		got := m.generate(t.Context(), t, shortRun, opts, nil)
		checkSameText(t, got, want)
		if got.Recoveries != 1 || !errors.Is(got.retries[0], executor.ErrCacheMiss) {
			t.Errorf("%d recoveries from %v, want one from ErrCacheMiss", got.Recoveries, got.retries)
		}
	})
}

func seconds(s ...float64) []time.Duration {
	ds := make([]time.Duration, len(s))
	for i, v := range s {
		ds[i] = time.Duration(math.Round(v*1000)) * time.Millisecond
	}
	return ds
}

func TestGivesUpAfterRetryFor(t *testing.T) {
	tests := []struct {
		stage  executor.StageID
		from   int // first request that fails
		tokens int // generated before it
	}{
		{layers0 + "/eos", 0, 0},
		{layers0, 5, 1},
		{layers0 + "/decode", 7, 1},
	}
	for _, tt := range tests {
		t.Run(string(tt.stage), func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				m := &lossyModel{length: math.MaxInt}
				m.fault = func(_ context.Context, n int, _ *lossyStage, req executor.Request) error {
					if n >= tt.from && req.Stage == tt.stage {
						return fmt.Errorf("%w: attempt at %d", executor.ErrStageDown, n)
					}
					return nil
				}
				got := m.generate(t.Context(), t, shortRun, Options{MaxTokens: 5, UseCache: true, RetryFor: 30 * time.Second}, nil)
				if !errors.Is(got.err, executor.ErrStageDown) || got.took != 30*time.Second {
					t.Errorf("Generate() = %v after %v, want ErrStageDown after 30s", got.err, got.took)
				}
				if last := fmt.Sprintf("attempt at %d", len(got.requests)-1); !strings.Contains(got.err.Error(), last) {
					t.Errorf("Generate() = %v, want the last error, %s", got.err, last)
				}
				want := seconds(0, 0.1, 0.3, 0.7, 1.5)
				for s := 2.5; s < 30; s++ {
					want = append(want, seconds(s)...)
				}
				if !slices.Equal(got.retryAt, want) {
					t.Errorf("retried after failures at %v, want %v", got.retryAt, want)
				}
				if len(got.Tokens) != tt.tokens || len(got.Steps) != tt.tokens || got.Text != strings.Join(got.pieces, "") || got.Recoveries != 0 {
					t.Errorf("Result = %q, %d tokens, %d steps, %d recoveries, want %d tokens and steps", got.Text, len(got.Tokens), len(got.Steps), got.Recoveries, tt.tokens)
				}
			})
		})
	}
}

// The clock starts with the failure, so a request that took long to fail is
// retried like any other.
func TestRetriesAfterLongAttempt(t *testing.T) {
	const limit = 2 * time.Minute // both limits, as in the defaults of generate
	opts := Options{MaxTokens: 3, UseCache: true, StageTimeout: limit, RetryFor: limit}
	tests := []struct {
		name    string
		prompt  string
		latency time.Duration
		lost    int
		fail    func(context.Context) error
		want    error
	}{
		{"hang", shortRun, 0, 6, func(ctx context.Context) error {
			<-ctx.Done()
			return ctx.Err()
		}, ErrStageTimeout},
		{"loss late in a prefill of six passes", strings.Repeat("ab ", 2000), 20 * time.Second, 12, func(context.Context) error {
			return transport.ErrNotConnected
		}, transport.ErrNotConnected},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				want := (&lossyModel{length: math.MaxInt, latency: tt.latency}).generate(t.Context(), t, tt.prompt, opts, nil)
				m := &lossyModel{length: math.MaxInt, latency: tt.latency}
				m.fault = func(ctx context.Context, n int, _ *lossyStage, _ executor.Request) error {
					if n != tt.lost {
						return nil
					}
					return tt.fail(ctx)
				}
				got := m.generate(t.Context(), t, tt.prompt, opts, nil)
				checkSameText(t, got, want)
				if len(got.retries) != 1 || !errors.Is(got.retries[0], tt.want) || got.retryAt[0] < limit {
					t.Errorf("retried after %v at %v, want one %v at %v or later", got.retries, got.retryAt, tt.want, limit)
				}
			})
		})
	}
}

// Neither earlier outages nor a slow reader of the text use up RetryFor.
func TestRetryForStartsOverWithProgress(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		opts := Options{MaxTokens: 4, UseCache: true, RetryFor: 10 * time.Second}
		want := (&lossyModel{length: math.MaxInt}).generate(t.Context(), t, shortRun, opts, nil)
		m := &lossyModel{length: math.MaxInt}
		var downUntil time.Time
		steps := 0
		m.fault = func(_ context.Context, _ int, _ *lossyStage, req executor.Request) error {
			if req.Stage == layers0 && time.Now().After(downUntil) {
				if steps++; steps%2 == 1 { // each step is an outage, then a success
					downUntil = time.Now().Add(8 * time.Second)
				}
			}
			if time.Now().Before(downUntil) {
				return transport.ErrNotConnected
			}
			return nil
		}
		got := m.generate(t.Context(), t, shortRun, opts, func(string) { <-time.After(time.Minute) })
		checkSameText(t, got, want)
		if got.Recoveries != 4 {
			t.Errorf("Recoveries = %d, want one per step", got.Recoveries)
		}
		// Attempts at 0, 0.1, 0.3, 0.7, 1.5 s and then each second to 7.5 s fail,
		// for each step.
		if len(got.retryAt) != 4*11 {
			t.Fatalf("%d retries, want 44", len(got.retryAt))
		}
		for i := range 4 {
			outage := got.retryAt[11*i : 11*i+11]
			if d := outage[1] - outage[0]; d != minRetryDelay {
				t.Errorf("outage %d: first delay %v, want %v", i, d, minRetryDelay)
			}
		}
	})
}

func hang(from int) func(context.Context, int, *lossyStage, executor.Request) error {
	return func(ctx context.Context, n int, _ *lossyStage, _ executor.Request) error {
		if n < from {
			return nil
		}
		<-ctx.Done()
		return ctx.Err()
	}
}

func TestStageTimeout(t *testing.T) {
	t.Run("ends the generation without RetryFor", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			m := &lossyModel{length: math.MaxInt, fault: hang(6)}
			got := m.generate(t.Context(), t, shortRun, Options{MaxTokens: 5, StageTimeout: time.Minute}, nil)
			if !errors.Is(got.err, ErrStageTimeout) || errors.Is(got.err, context.DeadlineExceeded) || !strings.Contains(got.err.Error(), string(layers1)) {
				t.Errorf("Generate() = %v, want ErrStageTimeout of %s", got.err, layers1)
			}
			if got.took != time.Minute || len(got.Tokens) != 1 || len(got.retries) != 0 {
				t.Errorf("took %v for %d tokens with %d retries, want 1m, 1 and 0", got.took, len(got.Tokens), len(got.retries))
			}
		})
	})
	t.Run("limits each request, not the generation", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			m := &lossyModel{length: math.MaxInt, latency: latency}
			got := m.generate(t.Context(), t, shortRun, Options{MaxTokens: 5, StageTimeout: 2 * latency}, nil)
			if got.err != nil || got.took <= 2*latency {
				t.Errorf("Generate() = %v after %v", got.err, got.took)
			}
		})
	})
	t.Run("an earlier deadline of the caller wins", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), time.Second)
			defer cancel()
			m := &lossyModel{length: math.MaxInt, fault: hang(6)}
			got := m.generate(ctx, t, shortRun, Options{MaxTokens: 5, StageTimeout: time.Minute, RetryFor: time.Hour}, nil)
			if !errors.Is(got.err, context.DeadlineExceeded) || errors.Is(got.err, ErrStageTimeout) || got.took != time.Second || len(got.retries) != 0 {
				t.Errorf("Generate() = %v after %v and %d retries, want DeadlineExceeded after 1s", got.err, got.took, len(got.retries))
			}
		})
	})
	t.Run("a deadline of the caller that passes before the request returns wins", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), time.Minute+time.Millisecond)
			defer cancel()
			m := &lossyModel{length: math.MaxInt}
			m.fault = func(limited context.Context, n int, _ *lossyStage, _ executor.Request) error {
				if n < 6 {
					return nil
				}
				<-limited.Done()
				<-ctx.Done()
				return limited.Err()
			}
			// RetryFor stays 0: a retry would end with the caller's error in any case.
			got := m.generate(ctx, t, shortRun, Options{MaxTokens: 5, StageTimeout: time.Minute}, nil)
			if !errors.Is(got.err, context.DeadlineExceeded) || errors.Is(got.err, ErrStageTimeout) || got.took != time.Minute+time.Millisecond {
				t.Errorf("Generate() = %v after %v, want DeadlineExceeded after 1m0.001s", got.err, got.took)
			}
		})
	})
}

func TestCancelEndsRecovery(t *testing.T) {
	down := func(_ context.Context, n int, _ *lossyStage, _ executor.Request) error {
		if n < 6 {
			return nil
		}
		return executor.ErrStageDown
	}
	tests := []struct {
		name  string
		fault func(context.Context, int, *lossyStage, executor.Request) error
		after time.Duration
	}{
		{"while waiting", down, 20 * time.Second}, // between the attempts at 16.3 and 21.3 s
		{"while a stage hangs", hang(6), 90 * time.Second},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				ctx, cancel := context.WithCancel(t.Context())
				defer time.AfterFunc(tt.after, cancel).Stop()
				m := &lossyModel{length: math.MaxInt, fault: tt.fault}
				got := m.generate(ctx, t, shortRun, Options{MaxTokens: 5, StageTimeout: time.Minute, RetryFor: time.Hour}, nil)
				if !errors.Is(got.err, context.Canceled) || got.took != tt.after || len(got.Tokens) != 1 || got.Text == "" {
					t.Errorf("Generate() = %q, %v after %v, want the first token and context.Canceled after %v", got.Text, got.err, got.took, tt.after)
				}
			})
		})
	}
	t.Run("when a stage fails too", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			m := &lossyModel{length: math.MaxInt}
			m.fault = func(context.Context, int, *lossyStage, executor.Request) error {
				cancel()
				return executor.ErrStageDown
			}
			got := m.generate(ctx, t, shortRun, Options{MaxTokens: 5, RetryFor: time.Hour}, nil)
			if !errors.Is(got.err, context.Canceled) || len(got.retries) != 0 {
				t.Errorf("Generate() = %v after %d retries, want context.Canceled after none", got.err, len(got.retries))
			}
		})
	})
}

func TestOtherErrorsAreNotRetried(t *testing.T) {
	for _, want := range []error{executor.ErrUnknownStage, transport.ErrClosed, context.DeadlineExceeded, errors.New("out of memory")} {
		t.Run(want.Error(), func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				m := &lossyModel{length: math.MaxInt}
				m.fault = func(_ context.Context, n int, _ *lossyStage, _ executor.Request) error {
					if n == 6 {
						return want
					}
					return nil
				}
				got := m.generate(t.Context(), t, shortRun, Options{MaxTokens: 5, StageTimeout: time.Minute, RetryFor: time.Hour}, nil)
				if !errors.Is(got.err, want) || got.took != 0 || len(got.retries) != 0 || len(got.Tokens) != 1 {
					t.Errorf("Generate() = %v after %v, %d retries and %d tokens, want %v at once", got.err, got.took, len(got.retries), len(got.Tokens), want)
				}
			})
		})
	}
}

func TestAbandonedSessionIsReleasedInTheBackground(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		opts := Options{MaxTokens: 5, UseCache: true, RetryFor: time.Minute}
		want := (&lossyModel{length: math.MaxInt}).generate(t.Context(), t, shortRun, opts, nil)

		m := &lossyModel{length: math.MaxInt}
		m.fault = func(_ context.Context, n int, _ *lossyStage, _ executor.Request) error {
			if n == 6 {
				return executor.ErrStageDown
			}
			return nil
		}
		m.release = func(ctx context.Context, n int, s *lossyStage) error {
			if n >= 2 { // the two stages of the first session come first
				return nil
			}
			<-ctx.Done()
			s.loseSessions() // it cannot be released, so the check for leaks is not for it
			return ctx.Err()
		}
		start := time.Now()
		var lastText time.Duration
		got := m.generate(t.Context(), t, shortRun, opts, func(string) { lastText = time.Since(start) })
		checkSameText(t, got, want)
		if lastText != minRetryDelay {
			t.Errorf("text was complete after %v, want %v", lastText, minRetryDelay)
		}
		if got.took != releaseTimeout {
			t.Errorf("Generate() took %v, want it to wait %v for the release", got.took, releaseTimeout)
		}
	})
}

func TestRecoversWithoutOnRetry(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		m := &lossyModel{length: math.MaxInt, fault: func(_ context.Context, n int, _ *lossyStage, _ executor.Request) error {
			if n == 0 {
				return transport.ErrNotConnected
			}
			return nil
		}}
		res, err := m.pipeline(t).Generate(t.Context(), shortRun, Options{MaxTokens: 1, RetryFor: time.Second}, nil)
		if err != nil || res.Recoveries != 1 {
			t.Errorf("Generate() = %d recoveries, %v, want 1", res.Recoveries, err)
		}
	})
}

// The comparisons above are worth little if the text is always the same.
func TestLossyModelVaries(t *testing.T) {
	texts := map[string]bool{}
	for _, opts := range []Options{{}, {Temperature: 1}, {Temperature: 1, Seed: 1}} {
		opts.MaxTokens = 40
		got := (&lossyModel{length: math.MaxInt}).generate(t.Context(), t, shortRun, opts, nil)
		used := slices.Compact(slices.Sorted(slices.Values(got.Tokens)))
		if got.err != nil || len(used) < len(vocab)-1 {
			t.Errorf("Generate() = %q, %v, want a text with at least %d different tokens", got.Text, got.err, len(vocab)-1)
		}
		texts[got.Text] = true
	}
	if len(texts) != 3 {
		t.Errorf("%d different texts, want 3", len(texts))
	}
}
