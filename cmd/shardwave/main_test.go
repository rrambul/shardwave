package main

import (
	"bytes"
	"context"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/rrambul/shardwave/internal/peer"
	"github.com/rrambul/shardwave/internal/pipeline"
	"github.com/rrambul/shardwave/internal/transport"
	"github.com/rrambul/shardwave/internal/transport/tcp"
)

const patience = 60 * time.Second

// logBuffer collects what several goroutines write.
type logBuffer struct {
	mu   sync.Mutex
	buf  bytes.Buffer
	grew chan struct{} // closed by the next Write, if anybody waits
}

func (b *logBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.grew != nil {
		close(b.grew)
		b.grew = nil
	}
	return b.buf.Write(p)
}

func (b *logBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}

// await returns everything written so far once ok accepts it. It fails the test
// if that does not happen before done is closed or patience runs out.
func (b *logBuffer) await(t *testing.T, done <-chan struct{}, what string, ok func(string) bool) string {
	t.Helper()
	timeout := time.After(patience)
	for ended := false; ; {
		b.mu.Lock()
		text := b.buf.String()
		if b.grew == nil {
			b.grew = make(chan struct{})
		}
		grew := b.grew
		b.mu.Unlock()
		if ok(text) {
			return text
		}
		if ended {
			t.Fatalf("ended without %s:\n%s", what, text)
		}
		select {
		case <-grew:
		case <-done:
			ended = true // look once more
		case <-timeout:
			t.Fatalf("no %s within %v:\n%s", what, patience, text)
		}
	}
}

func listen(t *testing.T) (*tcp.Transport, peer.ID) {
	t.Helper()
	id, err := peer.Generate()
	if err != nil {
		t.Fatal(err)
	}
	tr := tcp.New(id, tcp.Options{})
	t.Cleanup(func() { _ = tr.Close() }) // Close never fails
	if err := tr.Listen(t.Context(), "127.0.0.1:0"); err != nil {
		t.Fatal(err)
	}
	return tr, id.ID()
}

func TestUsage(t *testing.T) {
	tests := []struct {
		name string
		args []string
		want int
		says string
	}{
		{"no command", nil, 2, "usage: shardwave"},
		{"unknown command", []string{"dance"}, 2, "unknown command \"dance\"\nusage: shardwave"},
		{"short help without a command", []string{"-h"}, 0, "usage: shardwave"},
		{"long help without a command", []string{"--help"}, 0, "usage: shardwave"},
		{"help", []string{"node", "-h"}, 0, "-listen"},
		{"unknown flag", []string{"node", "--nope"}, 2, "-nope"},
		{"stray argument", []string{"node", "extra"}, 2, `"extra"`},
		{"no prompt", []string{"generate", "--stages", "m/0:1@local"}, 2, "--prompt"},
		{"no stages", []string{"generate", "--prompt", "x"}, 2, "--stages"},
		{"no tokens", []string{"generate", "--prompt", "x", "--max-tokens", "0"}, 2, "--max-tokens"},
		{"stage without place", []string{"generate", "--prompt", "x", "--stages", "m/0:1"}, 2, "m/0:1"},
		{"gap", []string{"generate", "--prompt", "x", "--stages", "m/0:4@local,m/6:12@local"}, 2, "want 4"},
		{"local and a node", []string{"generate", "--prompt", "x", "--stages", "m/0:1@h:1+local"}, 2, "local cannot be combined"},
		{"missing address", []string{"generate", "--prompt", "x", "--stages", "m/0:1@h:1+"}, 2, "next to a + is missing"},
		{"same address twice", []string{"generate", "--prompt", "x", "--stages", "m/0:1@h:1+h:2+h:1"}, 2, "h:1 is there twice"},
		{"bench with two addresses", []string{"bench", "--prompt", "x", "--stages", "m/0:1@h:1+h:2"}, 2, `stage "m/0:1" has several addresses`},
		{"baseline with two addresses", []string{"bench", "--prompt", "x", "--stages", "m/0:1@local", "--baseline", "m/0:1@h:1+h:2"}, 2, `stage "m/0:1" has several addresses`},
		{"bad temperature", []string{"generate", "--prompt", "x", "--stages", "m/0:1@local", "--temperature", "-1"}, 2, "temperature -1"},
		{"bad address", []string{"node", "--listen", "not an address"}, 2, "not an address"},
		{"listen without port before serve", []string{"node", "--listen", "7000", "--serve", "m/0:1"}, 2, "--listen: "},
		{"listen with oversized port", []string{"node", "--listen", "127.0.0.1:99999"}, 2, "--listen: "},
		{"listen with negative port", []string{"node", "--listen", "127.0.0.1:-1"}, 2, "--listen: "},
		{"peer without port", []string{"node", "--listen", "not an address", "--peers", "localhost"}, 2, `--peers: address "localhost"`},
		{"peer with oversized port", []string{"node", "--listen", "not an address", "--peers", "127.0.0.1:99999"}, 2, `--peers: address "127.0.0.1:99999"`},
		{"peer with zero port", []string{"node", "--listen", "not an address", "--peers", "localhost:0"}, 2, `--peers: address "localhost:0"`},
		{"second peer without port", []string{"node", "--listen", "not an address", "--peers", "127.0.0.1:7001,localhost"}, 2, `--peers: address "localhost"`},
		{"stage without port", []string{"generate", "--prompt", "x", "--stages", "m/0:1@localhost"}, 2, `stage "m/0:1@localhost": address "localhost"`},
		{"bench stage without port", []string{"bench", "--prompt", "x", "--stages", "m/0:1@localhost"}, 2, `stage "m/0:1@localhost": address "localhost"`},
		{"second stage address without port", []string{"generate", "--prompt", "x", "--stages", "m/0:1@127.0.0.1:1+localhost"}, 2, `stage "m/0:1@127.0.0.1:1+localhost": address "localhost"`},
		{"stage with empty port", []string{"generate", "--prompt", "x", "--stages", "m/0:1@localhost:"}, 2, `stage "m/0:1@localhost:": address "localhost:"`},
		{"baseline without port", []string{"bench", "--prompt", "x", "--stages", "m/0:1@local", "--baseline", "m/0:1@localhost"}, 2, `--baseline: stage "m/0:1@localhost": address "localhost"`},
		{"bad baseline", []string{"bench", "--prompt", "x", "--stages", "m/0:1@local", "--baseline", "m"}, 2, `"m"`},
		{"gap in the baseline", []string{"bench", "--prompt", "x", "--stages", "m/0:1@local", "--baseline", "n/1:2@local"}, 2, `--baseline: pipeline: stage "n/1:2" starts at layer 1`},
		{"empty baseline", []string{"bench", "--prompt", "x", "--stages", "m/0:1@local", "--baseline", ","}, 2, "--baseline has no stages"},
		{"one token bench", []string{"bench", "--prompt", "x", "--stages", "m/0:1@local", "--max-tokens", "1"}, 2, "--max-tokens"},
		{"no time for a worker", []string{"node", "--stage-timeout", "0"}, 2, "--stage-timeout"},
		{"no time for a stage", []string{"generate", "--prompt", "x", "--stages", "m/0:1@local", "--stage-timeout", "-1s"}, 2, "--stage-timeout"},
		{"node with zero restart timeout", []string{"node", "--restart-timeout", "0"}, 2, "--restart-timeout"},
		{"node with negative restart timeout", []string{"node", "--restart-timeout", "-1s"}, 2, "--restart-timeout"},
		{"generate with zero restart timeout", []string{"generate", "--prompt", "x", "--stages", "m/0:1@local", "--restart-timeout", "0"}, 2, "--restart-timeout"},
		{"generate with negative restart timeout", []string{"generate", "--prompt", "x", "--stages", "m/0:1@local", "--restart-timeout", "-1s"}, 2, "--restart-timeout"},
		{"negative retry", []string{"generate", "--prompt", "x", "--stages", "m/0:1@local", "--retry-for", "-1s"}, 2, "--retry-for is -1s"},
		{"node on an unknown device", []string{"node", "--serve", "m/0:1", "--device", "gpu"}, 2, `--device is "gpu", want auto, cpu, mps or cuda`},
		{"generate on an unknown device", []string{"generate", "--prompt", "x", "--stages", "m/0:1@local", "--device", "gpu"}, 2, `--device is "gpu", want auto, cpu, mps or cuda`},
		{"node with an unknown dtype", []string{"node", "--serve", "m/0:1", "--dtype", "f16"}, 2, `--dtype is "f16", want f32 or bf16`},
		{"generate with an unknown dtype", []string{"generate", "--prompt", "x", "--stages", "m/0:1@local", "--dtype", "f16"}, 2, `--dtype is "f16", want f32 or bf16`},
		{"mdns on the default address", []string{"node", "--mdns"}, 2, "such as 0.0.0.0:7000, not 127.0.0.1:7000"},
		{"mdns on localhost", []string{"node", "--mdns", "--listen", "localhost:7001"}, 2, "such as 0.0.0.0:7001"},
		{"mdns on one IPv6 address", []string{"node", "--mdns", "--listen", "[2001:db8::1]:7001"}, 2, "such as 0.0.0.0:7001"},
		{"mdns on a bad address", []string{"node", "--mdns", "--listen", "7001"}, 2, "--listen"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var stderr logBuffer
			if got := run(t.Context(), tt.args, io.Discard, &stderr); got != tt.want {
				t.Errorf("run(%q) = %d, want %d", tt.args, got, tt.want)
			}
			if !strings.Contains(stderr.String(), tt.says) {
				t.Errorf("run(%q) printed %q, want it to mention %q", tt.args, stderr.String(), tt.says)
			}
		})
	}
}

func TestNodeServeUsage(t *testing.T) {
	t.Setenv("PATH", t.TempDir())
	for _, stages := range []struct {
		list string
		bad  string
	}{
		{"gpt2", "gpt2"},
		{"gpt2/six", "gpt2/six"},
		{"gpt2/6:0", "gpt2/6:0"},
		{"gpt2/6:6", "gpt2/6:6"},
		{"gpt2/-1:6", "gpt2/-1:6"},
		{"gpt2/0:6,m/six", "m/six"},
	} {
		t.Run(stages.list, func(t *testing.T) {
			dir := filepath.Join(t.TempDir(), "identity")
			key := filepath.Join(dir, "node.key")
			var stderr logBuffer
			args := []string{"node", "--serve", stages.list, "--key", key}
			if got := run(t.Context(), args, io.Discard, &stderr); got != 2 {
				t.Errorf("run(%q) = %d, want 2", args, got)
			}
			log := stderr.String()
			if !strings.Contains(log, "--serve: pipeline: stage "+strconv.Quote(stages.bad)) || !strings.Contains(log, "Usage of shardwave node:") {
				t.Errorf("run(%q) logged %q, want usage with the invalid stage", args, log)
			}
			if strings.Contains(log, "loading stages") {
				t.Errorf("run(%q) tried to load stages", args)
			}
			if _, err := os.Stat(dir); !os.IsNotExist(err) {
				t.Errorf("run(%q) created the key directory or stat failed: %v", args, err)
			}
		})
	}
}

func TestNodeServeIndependentStages(t *testing.T) {
	t.Setenv("PATH", t.TempDir())
	blocker := filepath.Join(t.TempDir(), "file")
	if err := os.WriteFile(blocker, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	for _, stages := range []string{"gpt2/6:12", "org/model/6:12,gpt2/0:6", ""} {
		var stderr logBuffer
		args := []string{"node", "--serve", stages, "--key", filepath.Join(blocker, "node.key")}
		if got := run(t.Context(), args, io.Discard, &stderr); got != 1 || !strings.Contains(stderr.String(), "create key directory:") {
			t.Errorf("run(%q) = %d, logged %q, want the key directory error", args, got, stderr.String())
		}
	}
}

func TestCheckAddr(t *testing.T) {
	tests := []struct {
		addr  string
		valid bool
	}{
		{"localhost:1", true},
		{"127.0.0.1:65535", true},
		{":7001", true},
		{"host:0001", true},
		{"[::1]:7001", true},
		{"[fe80::1%eth0]:7001", true},
		{"local", false},
		{"localhost", false},
		{"localhost:", false},
		{"localhost:0", false},
		{"localhost:65536", false},
		{"localhost:-1", false},
		{"localhost:http", false},
		{"::1:7001", false},
	}
	for _, tt := range tests {
		t.Run(tt.addr, func(t *testing.T) {
			err := checkAddr(tt.addr)
			if (err == nil) != tt.valid {
				t.Errorf("checkAddr(%q) = %v, want valid: %v", tt.addr, err, tt.valid)
			}
		})
	}
}

func TestCheckReachable(t *testing.T) {
	for _, listen := range []string{":7000", "0.0.0.0:7000", "[::]:7000", "192.0.2.1:7000"} {
		if err := checkReachable(listen); err != nil {
			t.Errorf("checkReachable(%q) = %v", listen, err)
		}
	}
}

func TestNodeListenAccepted(t *testing.T) {
	for _, listen := range []string{"127.0.0.1:0", ":7000", "[::]:7000", "[::1]:0"} {
		t.Run(listen, func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			cancel()
			var stderr logBuffer
			if got := run(ctx, []string{"node", "--listen", listen}, io.Discard, &stderr); got != 0 {
				t.Errorf("run() = %d, want 0; it logged:\n%s", got, stderr.String())
			}
		})
	}
}

func TestNodeListenCheckedBeforeLoading(t *testing.T) {
	var stderr logBuffer
	if got := run(t.Context(), []string{"node", "--listen", "7000", "--serve", "m/0:1"}, io.Discard, &stderr); got != 2 {
		t.Errorf("run() = %d, want 2; it logged:\n%s", got, stderr.String())
	}
	if got := stderr.String(); strings.Contains(got, "loading stages") || !strings.Contains(got, "--listen: ") {
		t.Errorf("stderr = %q, want --listen error and no stage loading", got)
	}
}

func TestParsePlacements(t *testing.T) {
	got, err := parsePlacements("gpt2/0:6@local, gpt2/6:12@[::1]:7001")
	want := []placement{{"gpt2/0:6", "local"}, {"gpt2/6:12", "[::1]:7001"}}
	if err != nil || !reflect.DeepEqual(got, want) {
		t.Errorf("parsePlacements() = %v, %v, want %v", got, err, want)
	}
}

func TestLoadIdentity(t *testing.T) {
	path := filepath.Join(t.TempDir(), "keys", "a.key")
	first, err := loadIdentity(path)
	if err != nil {
		t.Fatal(err)
	}
	again, err := loadIdentity(path)
	if err != nil {
		t.Fatal(err)
	}
	if first.ID() != again.ID() {
		t.Error("loadIdentity() made a new key although one was saved")
	}
	info, err := os.Stat(filepath.Dir(path))
	if err != nil {
		t.Fatal(err)
	}
	if got := info.Mode().Perm(); runtime.GOOS != "windows" && got != 0o700 {
		t.Errorf("key directory has mode %v, want 0700", got)
	}
}

func TestNodeCommand(t *testing.T) {
	tr, id := listen(t)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	var stderr logBuffer
	key := filepath.Join(t.TempDir(), "node.key")
	status := make(chan int, 1)
	go func() {
		status <- run(ctx, []string{
			"node", "--listen", "127.0.0.1:0", "--peers", tr.Addr().String(), "--key", key,
		}, io.Discard, &stderr)
	}()

	next := func() transport.PeerEvent {
		t.Helper()
		select {
		case ev := <-tr.Events():
			return ev
		case <-time.After(patience):
			t.Fatalf("no event; the node logged:\n%s", stderr.String())
			panic("unreachable")
		}
	}
	joined := next()
	saved, err := peer.Load(key)
	if err != nil {
		t.Fatal(err)
	}
	if joined.Type != transport.Connected || joined.Peer != saved.ID() || joined.Peer == id {
		t.Errorf("event = %+v, want Connected from the node with the saved key", joined)
	}
	cancel()
	if left := next(); left.Type != transport.Disconnected {
		t.Errorf("event = %+v, want Disconnected", left)
	}
	if got := <-status; got != 0 {
		t.Errorf("run() = %d after a cancel, want 0; it logged:\n%s", got, stderr.String())
	}
}

type writerFunc func(p []byte) (int, error)

func (f writerFunc) Write(p []byte) (int, error) { return f(p) }

func TestUnreachablePeer(t *testing.T) {
	tr, _ := listen(t)
	addr := tr.Addr().String()
	if err := tr.Close(); err != nil {
		t.Fatal(err)
	}
	var stderr logBuffer
	args := []string{"generate", "--prompt", "x", "--stages", "gpt2/0:6@local,gpt2/6:12@" + addr}
	if got := run(t.Context(), args, io.Discard, &stderr); got != 1 {
		t.Errorf("run() = %d, want 1", got)
	}
	if got := stderr.String(); !strings.Contains(got, addr) || strings.Contains(got, "retry") {
		t.Errorf("run() logged %q, want it to name %s and not to retry", got, addr)
	}
}

func TestSummarize(t *testing.T) {
	step := func(wall, compute time.Duration, in int) pipeline.Step {
		return pipeline.Step{
			Wall: wall,
			Stages: []pipeline.StageStats{
				{Stage: "m/0:1", Wall: compute + 2*time.Millisecond, Compute: compute, BytesIn: in, BytesOut: 2 * in},
			},
			Decode: pipeline.StageStats{Wall: 2 * time.Millisecond, Compute: time.Millisecond},
		}
	}
	recovered := step(time.Hour, time.Minute, 1000)
	recovered.Recovered = true
	got := summarize([]pipeline.Result{{Steps: []pipeline.Step{
		step(70*time.Millisecond, 60*time.Millisecond, 100),
		step(10*time.Millisecond, 5*time.Millisecond, 8),
		recovered,
		step(20*time.Millisecond, 15*time.Millisecond, 16),
		recovered,
	}}})
	want := summary{
		TokensPerSecond: 30,
		PrefillMs:       quantiles{70, 70},
		TokenMs:         quantiles{10, 20},
		TextMs:          quantiles{3, 3},
		TextOverheadMs:  quantiles{1, 1},
		OverheadShare:   6. / 30,
		Stages: []stageSummary{{
			Stage: "m/0:1", ComputeMs: quantiles{5, 15}, OverheadMs: quantiles{2, 2},
			BytesIn: byteCounts{100, 12, 16}, BytesOut: byteCounts{200, 24, 32},
		}},
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("summarize() = %+v, want %+v", got, want)
	}

	var out bytes.Buffer
	writeSummary(&out, pipeline.Result{PromptTokens: 5, Tokens: []int64{1}, Steps: []pipeline.Step{recovered}, Recoveries: 1})
	const only = "\n5 prompt tokens, 1 generated\ninterruptions recovered from: 1, not included in the timings\n"
	if out.String() != only {
		t.Errorf("writeSummary() of a recovered step printed %q, want %q", out.String(), only)
	}
}

func TestCompare(t *testing.T) {
	result := func(tokens []int64, logits ...[]float32) pipeline.Result {
		r := pipeline.Result{Tokens: tokens}
		for _, l := range logits {
			r.Steps = append(r.Steps, pipeline.Step{Logits: l})
		}
		return r
	}
	ref := result([]int64{1, 0}, []float32{0, 1}, []float32{5, 2})
	tests := []struct {
		name string
		got  pipeline.Result
		want comparison
	}{
		{"identical", ref, comparison{SameTokens: true, Steps: 2, Identical: true}},
		{"close", result([]int64{1, 0}, []float32{0, 1}, []float32{5, 2.5}), comparison{SameTokens: true, Steps: 2, MaxAbsDiff: 0.5}},
		{"diverged", result([]int64{0, 0}, []float32{1, 0.5}, []float32{99, 0}), comparison{Steps: 1, MaxAbsDiff: 1}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := compare(tt.got, ref)
			if err != nil || got != tt.want {
				t.Errorf("compare() = %+v, %v, want %+v", got, err, tt.want)
			}
		})
	}
	if _, err := compare(result([]int64{1}, []float32{0}), ref); err == nil {
		t.Error("compare() of different vocabularies: no error")
	}
	none := result([]int64{1}, []float32(nil))
	if _, err := compare(none, none); err == nil {
		t.Error("compare() without logits: no error")
	}
}

func TestSummarizeUnmeasurablyShortRun(t *testing.T) {
	got := summarize([]pipeline.Result{{Steps: []pipeline.Step{{Tokens: 1}}}})
	if got.TokensPerSecond != 0 {
		t.Errorf("TokensPerSecond = %v, want 0", got.TokensPerSecond)
	}
}
