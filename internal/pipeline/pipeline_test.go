package pipeline

import (
	"bytes"
	"cmp"
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/rrambul/shardwave/internal/executor"
	"github.com/rrambul/shardwave/internal/protocol"
)

const eosToken = 256

// fakeModel has one token per byte. After a prompt of any length it writes
// script, then ends the text. Each stage passes the token ids along as the
// hidden state and checks what the pipeline sends it.
type fakeModel struct {
	script string
	split  int // first layer of the final stage
	hidden int // default: 4
	hook   func(ctx context.Context, req executor.Request) (*protocol.Tensor, error)

	mu        sync.Mutex
	promptLen int
	cached    map[executor.StageID]int
	session   executor.Session
	released  int
	release   func(ctx context.Context) error
}

func (m *fakeModel) Execute(ctx context.Context, req executor.Request) (executor.Response, error) {
	if m.hook != nil {
		if out, err := m.hook(ctx, req); err != nil || out != nil {
			if err != nil {
				return executor.Response{}, err
			}
			return executor.Response{Output: *out}, nil
		}
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.session == (executor.Session{}) {
		m.session = req.Session
	}
	if m.session != req.Session {
		return executor.Response{}, errors.New("session changed")
	}
	switch req.Stage {
	case "org/m/0:2/eos":
		return executor.Response{Output: protocol.NewI64([]int64{999, eosToken}, 2)}, nil
	case "org/m/0:2/encode":
		ids := make([]int64, len(req.Input.Data))
		for i, b := range req.Input.Data {
			ids[i] = int64(b)
		}
		m.promptLen = len(ids)
		return executor.Response{Output: protocol.NewI64(ids, 1, len(ids))}, nil
	case "org/m/0:2/decode":
		ids, err := req.Input.Int64s()
		text := make([]byte, len(ids))
		for i, id := range ids {
			text[i] = byte(id) //nolint:gosec // the script is made of bytes
		}
		return executor.Response{Output: protocol.NewU8(text)}, err
	}
	return m.layers(req)
}

func (m *fakeModel) layers(req executor.Request) (executor.Response, error) {
	seq := req.Input.Shape[1]
	name, pick := strings.CutSuffix(string(req.Stage), "/next")
	stage := executor.StageID(name)
	if req.UseCache {
		if req.Pos != m.cached[stage] {
			return executor.Response{}, executor.ErrCacheMiss
		}
		if m.cached == nil {
			m.cached = make(map[executor.StageID]int)
		}
		m.cached[stage] += seq
	} else if req.Pos != 0 {
		return executor.Response{}, fmt.Errorf("position %d without a cache", req.Pos)
	}

	if req.Stage == executor.StageID(fmt.Sprintf("org/m/0:%d", m.split)) {
		if _, err := req.Input.Int64s(); err != nil {
			return executor.Response{}, err
		}
		hidden := cmp.Or(m.hidden, 4)
		return executor.Response{Output: protocol.NewF32(make([]float32, hidden*seq), 1, seq, hidden), Compute: time.Nanosecond}, nil
	}
	next := eosToken
	if done := req.Pos + seq - m.promptLen; done >= 0 && done < len(m.script) {
		next = int(m.script[done])
	}
	if pick {
		return executor.Response{Output: protocol.NewI64([]int64{int64(next)}, 1), Compute: time.Nanosecond}, nil
	}
	logits := make([]float32, eosToken+1)
	logits[next] = 50
	return executor.Response{Output: protocol.NewF32(logits, 1, len(logits)), Compute: time.Nanosecond}, nil
}

func (m *fakeModel) Release(ctx context.Context, s executor.Session) error {
	if m.release != nil {
		return m.release(ctx)
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if s == m.session {
		m.released++
	}
	return ctx.Err()
}

func newPipeline(t *testing.T, m *fakeModel) *Pipeline {
	t.Helper()
	m.split = 2
	p, err := New([]Stage{{ID: "org/m/0:2", Executor: m}, {ID: "org/m/2:3", Executor: m}})
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func TestNewRejects(t *testing.T) {
	m := &fakeModel{}
	tests := []struct {
		name   string
		stages []Stage
	}{
		{"no stages", nil},
		{"no executor", []Stage{{ID: "m/0:1"}}},
		{"no model", []Stage{{ID: "/0:1", Executor: m}}},
		{"no slash", []Stage{{ID: "0:1", Executor: m}}},
		{"no range", []Stage{{ID: "m/encode", Executor: m}}},
		{"not a number", []Stage{{ID: "m/0:x", Executor: m}}},
		{"negative", []Stage{{ID: "m/-1:1", Executor: m}}},
		{"empty range", []Stage{{ID: "m/0:0", Executor: m}}},
		{"first layer missing", []Stage{{ID: "m/1:2", Executor: m}}},
		{"gap", []Stage{{ID: "m/0:1", Executor: m}, {ID: "m/2:3", Executor: m}}},
		{"overlap", []Stage{{ID: "m/0:2", Executor: m}, {ID: "m/1:3", Executor: m}}},
		{"two models", []Stage{{ID: "m/0:1", Executor: m}, {ID: "n/1:2", Executor: m}}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := New(tt.stages); err == nil {
				t.Errorf("New(%v) succeeded", tt.stages)
			}
		})
	}
}

func TestGenerate(t *testing.T) {
	const prompt = "abc"
	tests := []struct {
		name      string
		script    string
		opts      Options
		want      string
		wantSteps []int // input length of each step
	}{
		{"stops at eos", "xy", Options{MaxTokens: 10}, "xy", []int{3, 4, 5}},
		{"stops at eos, cached", "xy", Options{MaxTokens: 10, UseCache: true}, "xy", []int{3, 1, 1}},
		{"stops at max tokens", "xyz", Options{MaxTokens: 2}, "xy", []int{3, 4}},
		{"stops at max tokens, cached", "xyz", Options{MaxTokens: 2, UseCache: true}, "xy", []int{3, 1}},
		{"sampled", "xy", Options{MaxTokens: 10, Temperature: 0.5, Seed: 1}, "xy", []int{3, 4, 5}},
		{"multibyte", "é€😀.", Options{MaxTokens: 20, UseCache: true}, "é€😀.", slices.Concat([]int{3}, slices.Repeat([]int{1}, 10))},
		{"cut inside a character", "a€", Options{MaxTokens: 3, UseCache: true}, "a\uFFFD", []int{3, 1, 1}},
		{"nothing", "", Options{MaxTokens: 1}, "", []int{3}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m := &fakeModel{script: tt.script}
			var pieces []string
			res, err := newPipeline(t, m).Generate(t.Context(), prompt, tt.opts, func(s string) {
				if !utf8.ValidString(s) {
					t.Errorf("streamed %q, which is not valid UTF-8", s)
				}
				pieces = append(pieces, s)
			})
			if err != nil {
				t.Fatal(err)
			}
			if res.Text != tt.want || strings.Join(pieces, "") != res.Text {
				t.Errorf("Text = %q and streamed %q, want %q", res.Text, pieces, tt.want)
			}
			if res.PromptTokens != len(prompt) {
				t.Errorf("PromptTokens = %d, want %d", res.PromptTokens, len(prompt))
			}
			var steps []int
			for _, s := range res.Steps {
				steps = append(steps, s.Tokens)
			}
			if !reflect.DeepEqual(steps, tt.wantSteps) {
				t.Errorf("step inputs = %v, want %v", steps, tt.wantSteps)
			}
			if m.released != 2 {
				t.Errorf("released %d times, want once per stage", m.released)
			}
		})
	}
}

func TestStats(t *testing.T) {
	m := &fakeModel{script: "x"}
	res, err := newPipeline(t, m).Generate(t.Context(), "abc", Options{MaxTokens: 1, KeepLogits: true}, nil)
	if err != nil {
		t.Fatal(err)
	}
	step := res.Steps[0]
	if len(step.Logits) != eosToken+1 || step.Logits['x'] != 50 {
		t.Errorf("Logits = %v", step.Logits)
	}
	var stages time.Duration
	for i, want := range []StageStats{
		{Stage: "org/m/0:2", BytesIn: 3 * 8, BytesOut: 3 * 4 * 4},
		{Stage: "org/m/2:3", BytesIn: 3 * 4 * 4, BytesOut: (eosToken + 1) * 4},
	} {
		got := step.Stages[i]
		if got.Stage != want.Stage || got.BytesIn != want.BytesIn || got.BytesOut != want.BytesOut {
			t.Errorf("Stages[%d] = %+v, want %+v", i, got, want)
		}
		if got.Compute != time.Nanosecond || got.Overhead() != got.Wall-time.Nanosecond {
			t.Errorf("Stages[%d]: compute %v, overhead %v of %v", i, got.Compute, got.Overhead(), got.Wall)
		}
		stages += got.Wall
	}
	if d := step.Decode; d.Stage != "org/m/0:2/decode" || d.BytesIn != 8 || d.BytesOut != 1 {
		t.Errorf("Decode = %+v, want one token in and one byte out", d)
	}
	stages += step.Decode.Wall
	if step.Wall < stages {
		t.Errorf("step took %v, less than its stages (%v)", step.Wall, stages)
	}
	if !reflect.DeepEqual(res.Tokens, []int64{'x'}) {
		t.Errorf("Tokens = %v, want [%d]", res.Tokens, 'x')
	}

	for _, tt := range []struct {
		temperature float64
		stage       executor.StageID
		bytes       int
	}{
		{0, "org/m/2:3/next", 8},
		{1, "org/m/2:3", (eosToken + 1) * 4},
	} {
		res, err := newPipeline(t, &fakeModel{}).Generate(t.Context(), "abc", Options{MaxTokens: 1, Temperature: tt.temperature}, nil)
		if err != nil {
			t.Fatal(err)
		}
		if got := res.Steps[0].Logits; got != nil {
			t.Errorf("temperature %v: Logits = %v, want none unless asked for", tt.temperature, got)
		}
		if got := res.Steps[0].Stages[1]; got.Stage != tt.stage || got.BytesOut != tt.bytes {
			t.Errorf("temperature %v: %d bytes from %s, want %d from %s", tt.temperature, got.BytesOut, got.Stage, tt.bytes, tt.stage)
		}
	}
}

func TestOneStageHoldsTheModel(t *testing.T) {
	for _, keepLogits := range []bool{false, true} {
		var asked []executor.StageID
		m := &fakeModel{script: "xy", hook: func(_ context.Context, req executor.Request) (*protocol.Tensor, error) {
			if strings.Count(string(req.Stage), "/") == 2 || strings.HasSuffix(string(req.Stage), "/next") {
				asked = append(asked, req.Stage)
			}
			return nil, nil
		}}
		p, err := New([]Stage{{ID: "org/m/0:2", Executor: m}})
		if err != nil {
			t.Fatal(err)
		}
		res, err := p.Generate(t.Context(), "abc", Options{MaxTokens: 9, UseCache: true, KeepLogits: keepLogits}, nil)
		if err != nil || res.Text != "xy" {
			t.Errorf("KeepLogits %t: Generate() = %q, %v, want xy", keepLogits, res.Text, err)
		}
		want := executor.StageID("org/m/0:2/next")
		if keepLogits {
			want = "org/m/0:2"
		}
		if !slices.Equal(asked, []executor.StageID{want, want, want}) {
			t.Errorf("KeepLogits %t: asked %q, want %s three times", keepLogits, asked, want)
		}
	}
}

func TestGenerateRejects(t *testing.T) {
	tensor := func(x protocol.Tensor) *protocol.Tensor { return &x }
	nan := float32(math.NaN())
	tests := []struct {
		name   string
		prompt string
		opts   Options
		stage  executor.StageID // whose output is replaced
		output *protocol.Tensor
		want   string
	}{
		{"no tokens allowed", "a", Options{}, "", nil, "MaxTokens"},
		{"negative temperature", "a", Options{MaxTokens: 1, Temperature: -1}, "", nil, "temperature"},
		{"empty prompt", "", Options{MaxTokens: 1}, "", nil, "no tokens"},
		{"bad eos", "a", Options{MaxTokens: 1}, "org/m/0:2/eos", tensor(protocol.NewU8(nil)), "org/m/0:2/eos"},
		{"bad encode", "a", Options{MaxTokens: 1}, "org/m/0:2/encode", tensor(protocol.NewU8(nil)), "org/m/0:2/encode"},
		{"bad decode", "a", Options{MaxTokens: 1}, "org/m/0:2/decode", tensor(protocol.NewI64(nil, 0)), `"org/m/0:2/decode" returned dtype I64, want U8`},
		{"stage ends too early", "a", Options{MaxTokens: 1}, "org/m/0:2", tensor(protocol.NewF32([]float32{1}, 1, 1)), "returned dtype F32 of shape [1 1], want F32 [1 1 hidden]"},
		{"token is not I64", "a", Options{MaxTokens: 1}, "org/m/2:3/next", tensor(protocol.NewF32([]float32{1}, 1)), "want one I64 token"},
		{"two tokens", "a", Options{MaxTokens: 1}, "org/m/2:3/next", tensor(protocol.NewI64([]int64{1, 2}, 2)), "want one I64 token"},
		{"corrupt token", "a", Options{MaxTokens: 1}, "org/m/2:3/next", &protocol.Tensor{DType: protocol.I64, Shape: []int{1}}, "malformed"},
		{"final stage is not final", "a", Options{MaxTokens: 1, KeepLogits: true}, "org/m/2:3", tensor(protocol.NewF32([]float32{1}, 1, 1, 1)), "does not end the model: it returned dtype F32"},
		{"corrupt logits", "a", Options{MaxTokens: 1, KeepLogits: true}, "org/m/2:3", &protocol.Tensor{DType: protocol.F32, Shape: []int{1, 2}}, "malformed"},
		{"nan", "a", Options{MaxTokens: 1, KeepLogits: true}, "org/m/2:3", tensor(protocol.NewF32([]float32{1, nan}, 1, 2)), "NaN"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m := &fakeModel{script: "x", hook: func(_ context.Context, req executor.Request) (*protocol.Tensor, error) {
				if req.Stage == tt.stage {
					return tt.output, nil
				}
				return nil, nil
			}}
			_, err := newPipeline(t, m).Generate(t.Context(), tt.prompt, tt.opts, nil)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("Generate() = %v, want an error about %q", err, tt.want)
			}
		})
	}
}

func TestOptionsValidate(t *testing.T) {
	for _, temperature := range []float64{-1, math.NaN(), math.Inf(1)} {
		if err := (Options{MaxTokens: 1, Temperature: temperature}).Validate(); err == nil {
			t.Errorf("temperature %v was accepted", temperature)
		}
	}
	for _, opts := range []Options{{MaxTokens: 1, StageTimeout: -1}, {MaxTokens: 1, RetryFor: -1}} {
		if err := opts.Validate(); err == nil {
			t.Errorf("%+v was accepted", opts)
		}
	}
	if err := (Options{MaxTokens: 1, Temperature: 0.5}).Validate(); err != nil {
		t.Errorf("Validate() = %v", err)
	}
}

func TestLongPrefillIsSplit(t *testing.T) {
	prompt := strings.Repeat("a", 2*maxPassTokens+5)
	tests := []struct {
		name     string
		hidden   int
		useCache bool
		want     []int // tokens of each pass
	}{
		{"small model", 4, true, []int{250, 1024, 779, 1}},
		{"last size with the longest passes", 4095, true, []int{250, 1024, 779, 1}},
		{"hidden 4096", 4096, true, []int{250, 1023, 780, 1}},
		{"hidden 16384", 16384, true, []int{250, 255, 255, 255, 255, 255, 255, 255, 18, 1}},
		{"no cache", 4, false, []int{len(prompt), len(prompt) + 1}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var sizes []int
			m := &fakeModel{script: "xy", hidden: tt.hidden, hook: func(_ context.Context, req executor.Request) (*protocol.Tensor, error) {
				if req.Stage == "org/m/2:3/next" {
					sizes = append(sizes, req.Input.Shape[1])
					// The largest message: a frame in the payload of another.
					b, err := (&protocol.Execute{Stage: string(req.Stage), Input: req.Input}).MarshalBinary()
					if err != nil {
						return nil, err
					}
					var buf bytes.Buffer
					if err := protocol.WriteFrame(&buf, protocol.Frame{Type: protocol.MsgExecute, Payload: b}); err != nil {
						return nil, err
					}
					if buf.Len() > protocol.MaxPayloadSize {
						t.Errorf("message of %d bytes for %d tokens", buf.Len(), req.Input.Shape[1])
					}
				}
				return nil, nil
			}}
			res, err := newPipeline(t, m).Generate(t.Context(), prompt, Options{MaxTokens: 2, UseCache: tt.useCache}, nil)
			if err != nil || res.Text != "xy" {
				t.Fatalf("Generate() = %q, %v, want xy", res.Text, err)
			}
			if !slices.Equal(sizes, tt.want) {
				t.Errorf("passes of %v tokens, want %v", sizes, tt.want)
			}
			step := res.Steps[0]
			if got := step.Stages[0].BytesIn; step.Tokens != len(prompt) || got != 8*len(prompt) {
				t.Errorf("prefill of %d tokens and %d bytes, want %d and %d", step.Tokens, got, len(prompt), 8*len(prompt))
			}
		})
	}
}

func TestPassTokens(t *testing.T) {
	two := &Pipeline{stages: make([]Stage, 2)}
	tests := []struct {
		name   string
		p      *Pipeline
		hidden int
		want   int
	}{
		{"one stage", &Pipeline{stages: make([]Stage, 1)}, 0, maxPassTokens},
		{"hidden size not known", two, 0, firstPassTokens},
		{"small", two, 768, maxPassTokens},
		{"one token does not fit", two, protocol.MaxPayloadSize, 1},
	}
	for _, tt := range tests {
		if got := (&generation{p: tt.p, hidden: tt.hidden}).passTokens(); got != tt.want {
			t.Errorf("%s: passTokens() = %d, want %d", tt.name, got, tt.want)
		}
	}
}

func TestDevices(t *testing.T) {
	broken := errors.New("cable pulled")
	m := &fakeModel{hook: func(_ context.Context, req executor.Request) (*protocol.Tensor, error) {
		device := protocol.NewU8([]byte(req.Stage))
		return &device, nil
	}}
	got, err := newPipeline(t, m).Devices(t.Context())
	if want := []string{"org/m/0:2/device", "org/m/2:3/device"}; err != nil || !slices.Equal(got, want) {
		t.Errorf("Devices() = %q, %v, want %q", got, err, want)
	}
	m.hook = func(context.Context, executor.Request) (*protocol.Tensor, error) { return nil, broken }
	if _, err := newPipeline(t, m).Devices(t.Context()); !errors.Is(err, broken) {
		t.Errorf("Devices() = %v, want %v", err, broken)
	}
}

func TestStageFailure(t *testing.T) {
	broken := errors.New("cable pulled")
	for _, stage := range []executor.StageID{"org/m/0:2/eos", "org/m/0:2/encode", "org/m/0:2", "org/m/2:3", "org/m/2:3/next", "org/m/0:2/decode"} {
		t.Run(string(stage), func(t *testing.T) {
			calls := 0
			m := &fakeModel{script: "xyz", hook: func(_ context.Context, req executor.Request) (*protocol.Tensor, error) {
				if req.Stage != stage {
					return nil, nil
				}
				// The stages that run once per token fail on the second one.
				if calls++; calls == 2 || stage == "org/m/0:2/eos" || stage == "org/m/0:2/encode" {
					return nil, broken
				}
				return nil, nil
			}}
			res, err := newPipeline(t, m).Generate(t.Context(), "a", Options{MaxTokens: 3, KeepLogits: stage == "org/m/2:3"}, nil)
			if !errors.Is(err, broken) || !strings.Contains(err.Error(), string(stage)) {
				t.Errorf("Generate() = %v, want %v on %s", err, broken, stage)
			}
			if stage == "org/m/0:2/eos" || stage == "org/m/0:2/encode" {
				return
			}
			if res.Text != "x" || len(res.Tokens) != 1 || len(res.Steps) != 1 {
				t.Errorf("Result = %q, %d tokens, %d steps, want what came before the error", res.Text, len(res.Tokens), len(res.Steps))
			}
			if m.released != 2 {
				t.Errorf("released %d times, want once per stage", m.released)
			}
		})
	}
}

func TestCancelReleases(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	m := &fakeModel{script: "xyz"}
	res, err := newPipeline(t, m).Generate(ctx, "a", Options{MaxTokens: 3}, func(string) { cancel() })
	if !errors.Is(err, context.Canceled) || res.Text != "x" {
		t.Errorf("Generate() = %q, %v, want %q, context.Canceled", res.Text, err, "x")
	}
	// Release fails on a cancelled context, which would show in err too.
	if m.released != 2 || strings.Count(err.Error(), "canceled") != 1 {
		t.Errorf("released %d times, err %v", m.released, err)
	}
}

func TestReleaseFailureIsReported(t *testing.T) {
	broken := errors.New("worker is gone")
	m := &fakeModel{script: "x", release: func(context.Context) error { return broken }}
	res, err := newPipeline(t, m).Generate(t.Context(), "a", Options{MaxTokens: 3}, nil)
	if !errors.Is(err, broken) || res.Text != "x" {
		t.Errorf("Generate() = %q, %v, want the text and %v", res.Text, err, broken)
	}
}

func TestTextStream(t *testing.T) {
	tests := []struct {
		name    string
		updates []string
		want    []string
		wantErr bool
	}{
		{"invalid byte in the middle", []string{"a\xffb"}, []string{"a\uFFFDb"}, false},
		{"decoder writes replacement characters", []string{"a\uFFFD", "a\uFFFD\uFFFD", "a€"}, []string{"a", "€"}, false},
		{"never completed", []string{"a\xe2"}, []string{"a", "\uFFFD"}, false},
		{"decoder changes its mind", []string{"a ", "a."}, []string{"a "}, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var got []string
			s := textStream{onText: func(p string) { got = append(got, p) }}
			var err error
			for _, u := range tt.updates {
				err = errors.Join(err, s.update([]byte(u)))
			}
			s.flush()
			if !reflect.DeepEqual(got, tt.want) || s.text.String() != strings.Join(got, "") {
				t.Errorf("streamed %q with text %q, want %q", got, s.text.String(), tt.want)
			}
			if (err != nil) != tt.wantErr {
				t.Errorf("update() = %v, want error: %t", err, tt.wantErr)
			}
		})
	}
}

func TestSampler(t *testing.T) {
	inf := float32(math.Inf(1))
	draw := func(temperature float64, seed uint64, logits ...float32) []int {
		t.Helper()
		s := newSampler(temperature, seed)
		counts := make([]int, len(logits))
		for range 1000 {
			i, err := s.next(logits)
			if err != nil {
				t.Fatal(err)
			}
			counts[i]++
		}
		return counts
	}

	if got := draw(0, 1, 1, 3, 3, 2); !reflect.DeepEqual(got, []int{0, 1000, 0, 0}) {
		t.Errorf("greedy counts = %v, want always the first maximum", got)
	}
	// At temperature 2, log(9) becomes log(3), so the second token has probability 3/4.
	if counts := draw(2, 1, 0, float32(math.Log(9))); counts[1] < 700 || counts[1] > 800 {
		t.Errorf("temperature 2 counts = %v, want about [250 750]", counts)
	}
	// Probabilities 0, 1/4 and 3/4; the large offset must not overflow.
	got := draw(1, 1, -inf, 5000, 5000+float32(math.Log(3)))
	if got[0] != 0 || got[1] < 200 || got[1] > 300 {
		t.Errorf("counts = %v, want about [0 250 750]", got)
	}
	if again := draw(1, 1, -inf, 5000, 5000+float32(math.Log(3))); !reflect.DeepEqual(again, got) {
		t.Errorf("same seed gave %v, then %v", got, again)
	}

	s := newSampler(0, 0)
	for _, logits := range [][]float32{{1, inf}, {-inf, -inf}} {
		if _, err := s.next(logits); err == nil {
			t.Errorf("next(%v) succeeded", logits)
		}
	}
}

// zeroOnce is a source whose second number is 0.
type zeroOnce struct {
	rand.Source
	calls int
}

func (z *zeroOnce) Uint64() uint64 {
	if z.calls++; z.calls == 2 {
		return 0
	}
	return z.Source.Uint64()
}

func TestSamplerSurvivesZero(t *testing.T) {
	src := &zeroOnce{Source: rand.NewPCG(1, 1)}
	s := &sampler{temperature: 1, rng: rand.New(src)} //nolint:gosec // reproducible test data
	if got, err := s.next([]float32{100, 0, 0}); got != 0 || err != nil {
		t.Errorf("next() = %d, %v, want 0, the only likely token", got, err)
	}
	if src.calls != 4 {
		t.Errorf("drew %d numbers, want 4: one for each token and one again", src.calls)
	}
}

// The logits of a resumed generation differ by rounding from those of an
// undisturbed one: by 1e-4 for GPT-2, which has this many tokens. Ten times that
// makes the test sharper.
func TestSamplerToleratesRounding(t *testing.T) {
	const vocab, rounding, draws = 50257, 1e-3, 200
	rng := rand.New(rand.NewPCG(1, 2)) //nolint:gosec // reproducible test data
	exact, rounded := make([]float32, vocab), make([]float32, vocab)
	a, b := newSampler(1, 1), newSampler(1, 1)
	differ := 0
	for range draws {
		for i := range exact {
			exact[i] = float32(3 * rng.NormFloat64())
			rounded[i] = exact[i] + float32(rounding*rng.NormFloat64())
		}
		want, err := a.next(exact)
		if err != nil {
			t.Fatal(err)
		}
		got, err := b.next(rounded)
		if err != nil {
			t.Fatal(err)
		}
		if got != want {
			differ++
		}
	}
	if differ > 5 {
		t.Errorf("%d of %d tokens changed", differ, draws)
	}
}
