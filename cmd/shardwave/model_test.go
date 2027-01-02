package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"log/slog"
	"slices"
	"strings"
	"testing"

	"github.com/rrambul/shardwave/internal/executor"
	"github.com/rrambul/shardwave/internal/pipeline"
)

// logOnFailure prints what log collected if the test fails.
func logOnFailure(t *testing.T, log *logBuffer) {
	t.Helper()
	t.Cleanup(func() {
		if t.Failed() {
			t.Logf("log:\n%s", log)
		}
	})
}

func TestGenerate(t *testing.T) {
	fakeUV(t, fakeServe)
	var log logBuffer
	logOnFailure(t, &log)
	split := "m/0:2@local,m/2:4@" + startNode(t, &log, "--serve", "m/2:4")

	generate := func(stages string, args ...string) (stdout, stderr string) {
		t.Helper()
		var out bytes.Buffer
		var errs logBuffer
		args = append([]string{"generate", "--prompt", "hello", "--max-tokens", "40", "--stages", stages}, args...)
		if got := run(t.Context(), args, &out, &errs); got != 0 {
			t.Fatalf("run(%q) = %d, want 0; it logged:\n%s", args, got, &errs)
		}
		return out.String(), errs.String()
	}
	want, _ := generate("m/0:4@local")
	if len(want) != 41 { // a letter per token and the final newline
		t.Fatalf("generate printed %q, want 40 letters", want)
	}
	for _, args := range [][]string{nil, {"--no-cache"}} {
		got, summary := generate(split, args...)
		if got != want {
			t.Errorf("split over two nodes, %q: printed %q, want %q", args, got, want)
		}
		for _, part := range []string{"5 prompt tokens, 40 generated", "prefill", "m/0:2", "m/2:4/next", " bytes in, 8 out"} {
			if !strings.Contains(summary, part) {
				t.Errorf("%q: summary %q does not mention %q", args, summary, part)
			}
		}
	}
	if got, summary := generate(split, "--max-tokens", "1"); got != want[:1]+"\n" || strings.Contains(summary, "per token") {
		t.Errorf("one token: printed %q and %q, want only a prefill", got, summary)
	}
}

func TestGenerateWriteFailure(t *testing.T) {
	fakeUV(t, fakeServe)
	for _, tc := range []struct {
		name        string
		newlineOnly bool
	}{
		{"first write", false},
		{"final newline", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var log logBuffer
			logOnFailure(t, &log)
			writes := 0
			failure := errors.New("output full")
			stdout := writerFunc(func(p []byte) (int, error) {
				writes++
				if tc.newlineOnly && string(p) != "\n" {
					return len(p), nil
				}
				return 0, failure
			})
			args := []string{"generate", "--prompt", "hello", "--max-tokens", "8", "--stages", "m/0:4@local"}
			if got := run(t.Context(), args, stdout, &log); got != 1 {
				t.Errorf("exit code = %d, want 1", got)
			}
			if !strings.Contains(log.String(), failure.Error()) {
				t.Errorf("log does not mention %q", failure)
			}
			if !tc.newlineOnly && writes != 1 {
				t.Errorf("writes = %d, want 1", writes)
			}
		})
	}
}

func TestGenerateSurvivesDeadWorker(t *testing.T) {
	args := []string{"generate", "--prompt", "hello", "--max-tokens", "40", "--stages", "m/0:2@local,m/2:4@local"}
	generate := func(mode string, extra ...string) (status int, stdout, stderr string) {
		fakeUV(t, mode)
		var out bytes.Buffer
		var log logBuffer
		status = run(t.Context(), append(args, extra...), &out, &log)
		return status, out.String(), log.String()
	}
	status, want, log := generate(fakeServe)
	if status != 0 || strings.Contains(log, "interrupt") {
		t.Fatalf("undisturbed: run() = %d, logged:\n%s", status, log)
	}
	status, got, log := generate(fakeCrash)
	if status != 0 || got != want {
		t.Errorf("run() = %d and printed %q, want 0 and %q; it logged:\n%s", status, got, want, log)
	}
	for _, part := range []string{"worker is down", "generation interrupted, retrying", "worker restarted", "interruptions recovered from: 1"} {
		if !strings.Contains(log, part) {
			t.Errorf("nothing about %q in the log:\n%s", part, log)
		}
	}

	status, got, log = generate(fakeCrash, "--retry-for", "0")
	partial := strings.TrimSuffix(got, "\n")
	if status != 1 || partial == "" || !strings.HasPrefix(want, partial) || !strings.Contains(log, "stage is down") {
		t.Errorf("--retry-for 0: run() = %d and printed %q, want 1 and a part of %q; it logged:\n%s", status, got, want, log)
	}
	if strings.Contains(log, "retrying") {
		t.Errorf("--retry-for 0 retried:\n%s", log)
	}
}

func TestWorkerRestartTimeout(t *testing.T) {
	for _, owner := range []string{"generate", "node"} {
		t.Run(owner, func(t *testing.T) {
			fakeUV(t, fakeCrash)
			const want = "worker was not ready within 1ns"
			ctx, cancel := context.WithTimeout(t.Context(), patience)
			defer cancel()
			var generateLog, nodeLog logBuffer
			args := []string{"generate", "--prompt", "hello", "--max-tokens", "40"}
			if owner == "node" {
				addr := startNode(t, &nodeLog, "--serve", "m/0:4", "--restart-timeout", "1ns")
				args = append(args, "--stages", "m/0:4@"+addr, "--retry-for", "2s")
				if got := run(ctx, args, io.Discard, &generateLog); got != 1 {
					t.Fatalf("run(%q) = %d, want 1; it logged:\n%s", args, got, &generateLog)
				}
				// The node can still be stopping the replacement after generate gives up.
				nodeLog.await(t, ctx.Done(), want, func(log string) bool { return strings.Contains(log, want) })
				return
			}

			// Keep the local supervisor alive until it reports the failed restart.
			args = append(args, "--stages", "m/0:4@local", "--restart-timeout", "1ns", "--retry-for", patience.String())
			run(ctx, args, io.Discard, on(want, &generateLog, cancel))
			if got := generateLog.String(); !strings.Contains(got, want) {
				t.Errorf("generate logged %q, want it to mention %q", got, want)
			}
		})
	}
}

func TestWorkerThatCannotLoad(t *testing.T) {
	fakeUV(t, fakeBroken)
	for _, args := range [][]string{
		{"node", "--listen", "127.0.0.1:0", "--serve", "m/0:4"},
		{"generate", "--prompt", "x", "--stages", "m/0:4@local"},
		{"bench", "--prompt", "x", "--stages", "m/0:4@local"},
	} {
		var log logBuffer
		args = append(args, "--dtype", "bf16", "--device", "cpu")
		if got := run(t.Context(), args, io.Discard, &log); got != 1 {
			t.Errorf("run(%q) = %d, want 1", args, got)
		}
		if got := log.String(); !strings.Contains(got, "no such layers in bf16 on cpu") || strings.Contains(got, "retry") {
			t.Errorf("run(%q) logged %q, want the dtype, device, and no retry", args, got)
		}
	}
}

// checkBench runs a split of a model with 4 layers against the whole of it.
func checkBench(t *testing.T, log *logBuffer, device string, bytesPerToken int, args ...string) {
	t.Helper()
	const maxTokens = 4
	var stdout bytes.Buffer
	args = append([]string{"bench", "--max-tokens", "4", "--repeat", "1"}, args...)
	if got := run(t.Context(), args, &stdout, log); got != 0 {
		t.Fatalf("run(%q) = %d, want 0", args, got)
	}
	var r report
	if err := json.Unmarshal(stdout.Bytes(), &r); err != nil {
		t.Fatal(err)
	}
	if r.DType != "f32" {
		t.Errorf("dtype = %q, want f32", r.DType)
	}
	if len(r.Measurements) != 4 || r.PromptTokens == 0 {
		t.Fatalf("got %d measurements of %d prompt tokens, want 4 of some", len(r.Measurements), r.PromptTokens)
	}
	for _, m := range r.Measurements[:2] {
		if c := m.VsBaseline; c == nil || !c.SameTokens || c.Steps != maxTokens || c.MaxAbsDiff > 1e-2 {
			t.Errorf("cache %v: compared with the baseline: %+v", m.Cache, c)
		}
		if want := []string{device, device}; !slices.Equal(m.Devices, want) {
			t.Errorf("cache %v: devices = %q, want %q", m.Cache, m.Devices, want)
		}
		want := bytesPerToken
		if !m.Cache {
			want *= r.PromptTokens + maxTokens - 1
		}
		if got := m.Stages[1].BytesIn.Last; got != want {
			t.Errorf("cache %v: last step sent %d bytes to stage 1, want %d", m.Cache, got, want)
		}
		if got := m.Stages[1].BytesOut; got.Prefill != 8 || got.Last != 8 {
			t.Errorf("cache %v: stage 1 returned %d bytes, then %d, want 8 for a token", m.Cache, got.Prefill, got.Last)
		}
	}
}

func TestBench(t *testing.T) {
	fakeUV(t, fakeServe)
	var log logBuffer
	logOnFailure(t, &log)
	addr := startNode(t, &log, "--serve", "m/2:4")
	checkBench(t, &log, "fake", 4, "--prompt", "hello", "--stages", "m/0:2@local,m/2:4@"+addr, "--baseline", "m/0:4@local")
}

func TestBenchSettings(t *testing.T) {
	fakeUV(t, fakeServe)
	var stdout bytes.Buffer
	var log logBuffer
	logOnFailure(t, &log)
	args := []string{"bench", "--stages", "m/0:4@local", "--prompt", "hello", "--dtype", "bf16", "--repeat", "3", "--max-tokens", "4"}
	if got := run(t.Context(), args, &stdout, &log); got != 0 {
		t.Fatalf("run(%q) = %d, want 0", args, got)
	}
	var r report
	if err := json.Unmarshal(stdout.Bytes(), &r); err != nil {
		t.Fatal(err)
	}
	if r.DType != "bf16" || r.Repetitions != 3 || r.MaxTokens != 4 || r.Prompt != "hello" {
		t.Errorf("got dtype=%q repeat=%d max-tokens=%d prompt=%q, want bf16, 3, 4, hello", r.DType, r.Repetitions, r.MaxTokens, r.Prompt)
	}
}

type benchExecutor struct{ fakeModel }

func (e *benchExecutor) Execute(_ context.Context, req executor.Request) (executor.Response, error) {
	output, err := e.run(req)
	return executor.Response{Output: output}, err
}

func (*benchExecutor) Release(context.Context, executor.Session) error { return nil }

func TestMeasureKeepsEveryRepetition(t *testing.T) {
	e := &benchExecutor{fakeModel{end: fakeLayers, cache: make(map[executor.Session][fakeLayers]float32)}}
	p, err := pipeline.New([]pipeline.Stage{{ID: "m/0:4", Executor: e}})
	if err != nil {
		t.Fatal(err)
	}
	runs := []*measurement{{pipeline: p, Cache: true}, {pipeline: p, Cache: false}}
	if err := measure(t.Context(), slog.New(slog.DiscardHandler), runs, "hello", 4, 3); err != nil {
		t.Fatal(err)
	}
	for _, m := range runs {
		if got := len(m.results); got != 3 {
			t.Errorf("cache=%t: got %d results, want 3", m.Cache, got)
		}
	}
}

func TestBenchDoesNotRetry(t *testing.T) {
	fakeUV(t, fakeCrash)
	var stdout bytes.Buffer
	var log logBuffer
	args := []string{"bench", "--prompt", "hello", "--stages", "m/0:4@local"}
	if got := run(t.Context(), args, &stdout, &log); got != 1 || stdout.Len() > 0 {
		t.Errorf("run() = %d and printed %q, want 1 and nothing", got, stdout.String())
	}
	if got := log.String(); !strings.Contains(got, "stage is down") || strings.Contains(got, "retrying") {
		t.Errorf("logged %q, want the lost stage and no retry", got)
	}
}

// cancelOnWrite stops a command once it has printed something.
type cancelOnWrite struct{ cancel context.CancelFunc }

func (c cancelOnWrite) Write(p []byte) (int, error) {
	c.cancel()
	return len(p), nil
}

// TestSplitModel runs a tiny SmolLM2 with its second half on another node.
func TestSplitModel(t *testing.T) {
	requireWorker(t)
	t.Chdir(repoRoot) // where the python project is found
	for _, v := range workerEnv(t) {
		name, value, _ := strings.Cut(v, "=")
		t.Setenv(name, value)
	}
	var log logBuffer
	logOnFailure(t, &log)
	addr := startNode(t, &log, "--serve", "smollm2/2:4", "--device", "cpu")
	flags := []string{"--device", "cpu", "--prompt", prompt, "--stages", "smollm2/0:2@local,smollm2/2:4@" + addr}

	t.Run("bench", func(t *testing.T) {
		const hidden = 48
		checkBench(t, &log, "cpu", 4*hidden, append(flags, "--baseline", "smollm2/0:4@local")...)
	})
	t.Run("interrupted", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		args := append([]string{"generate", "--max-tokens", "2000"}, flags...)
		if got := run(ctx, args, cancelOnWrite{cancel}, &log); got != 0 {
			t.Errorf("run() = %d, want 0", got)
		}
	})
}
