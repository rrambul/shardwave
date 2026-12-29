package python

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"io"
	"net"
	"os"
	"reflect"
	"runtime"
	"runtime/pprof"
	"strings"
	"testing"
	"time"

	"github.com/rrambul/shardwave/internal/executor"
	"github.com/rrambul/shardwave/internal/protocol"
)

const (
	matmul = executor.StageID("matmul/0:1")

	// Bounds a wait that only a bug makes long.
	patience = 30 * time.Second
)

// witness hears from fake worker processes; see runFake.
type witness struct{ ln *net.TCPListener }

func newWitness(t *testing.T) *witness {
	t.Helper()
	var lc net.ListenConfig
	ln, err := lc.Listen(t.Context(), "tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ln.Close() })
	t.Setenv(witnessEnv, ln.Addr().String())
	return &witness{ln: ln.(*net.TCPListener)}
}

// fakeProcess is one fake worker process, as seen through its witness connection.
type fakeProcess struct {
	conn  net.Conn
	lines *bufio.Reader
}

// next returns the next process that comes up.
func (w *witness) next(t *testing.T) *fakeProcess {
	t.Helper()
	_ = w.ln.SetDeadline(time.Now().Add(patience)) // an error shows up in Accept
	conn, err := w.ln.Accept()
	if err != nil {
		t.Fatalf("no fake worker came up: %v", err)
	}
	t.Cleanup(func() { _ = conn.Close() })
	_ = conn.SetDeadline(time.Now().Add(patience)) // an error shows up in the reads
	p := &fakeProcess{conn: conn, lines: bufio.NewReader(conn)}
	p.expect(t, "up")
	return p
}

func (p *fakeProcess) expect(t *testing.T, want string) {
	t.Helper()
	got, err := p.lines.ReadString('\n')
	if err != nil || strings.TrimSpace(got) != want {
		t.Fatalf("fake worker said %q, %v, want %q", got, err, want)
	}
}

func (p *fakeProcess) resume(t *testing.T) {
	t.Helper()
	if _, err := p.conn.Write([]byte{1}); err != nil {
		t.Fatal(err)
	}
}

// waitGone returns once the process has exited.
func (p *fakeProcess) waitGone(t *testing.T) {
	t.Helper()
	_, err := io.Copy(io.Discard, p.lines)
	if errors.Is(err, os.ErrDeadlineExceeded) {
		t.Fatal("fake worker process is still running")
	}
}

func fakeConfig(t *testing.T, mode string) Config {
	t.Helper()
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv(modeEnv, mode)
	t.Setenv("GORACE", "atexit_sleep_ms=0") // else each fake worker takes a second to exit
	return Config{Command: []string{exe}, Model: "matmul", Layers: "0:1"}
}

func startFake(t *testing.T, mode string) (*Worker, *fakeProcess) {
	t.Helper()
	wit := newWitness(t)
	w, err := Start(t.Context(), fakeConfig(t, mode))
	if err != nil {
		t.Fatalf("Start() error = %v", err)
	}
	t.Cleanup(func() { _ = w.Close() })
	return w, wit.next(t)
}

func request(stage executor.StageID, v ...float32) executor.Request {
	return executor.Request{Stage: stage, Input: protocol.NewF32(v, 1, len(v))}
}

func checkMatmul(t *testing.T, w executor.Executor) {
	t.Helper()
	resp, err := w.Execute(t.Context(), request(matmul, 4, 8))
	if err != nil {
		t.Fatalf("Execute() error = %v", err)
	}
	if want := protocol.NewF32([]float32{-5, -2}, 1, 2); !reflect.DeepEqual(resp.Output, want) {
		t.Errorf("Execute() = %+v, want %+v", resp.Output, want)
	}
}

type outcome struct {
	resp executor.Response
	err  error
}

func executeAsync(ctx context.Context, w executor.Executor, req executor.Request) <-chan outcome {
	ch := make(chan outcome, 1)
	go func() {
		resp, err := w.Execute(ctx, req)
		ch <- outcome{resp, err}
	}()
	return ch
}

// checkNoGoroutines fails if code of this package still runs outside the test.
func checkNoGoroutines(t *testing.T) {
	t.Helper()
	var stacks bytes.Buffer
	deadline := time.Now().Add(patience)
	for {
		stacks.Reset()
		if err := pprof.Lookup("goroutine").WriteTo(&stacks, 2); err != nil {
			t.Fatal(err)
		}
		leaked := false
		for g := range strings.SplitSeq(stacks.String(), "\n\n") {
			leaked = leaked || strings.Contains(g, "executor/python.") && !strings.Contains(g, "testing.tRunner(")
		}
		if !leaked {
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("goroutines are still running:\n%s", stacks.String())
		}
		runtime.Gosched() // a goroutine may be between its last statement and its end
	}
}

func TestExecute(t *testing.T) {
	w, _ := startFake(t, modeServe)
	checkMatmul(t, w)

	tests := []struct {
		name  string
		stage executor.StageID
		want  error
	}{
		{"unknown stage", "gpt2/0:6", executor.ErrUnknownStage},
		{"cache miss", stageCacheMiss, executor.ErrCacheMiss},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := w.Execute(t.Context(), request(tc.stage, 1)); !errors.Is(err, tc.want) {
				t.Errorf("Execute() error = %v, want %v", err, tc.want)
			}
		})
	}

	_, err := w.Execute(t.Context(), request(stageBroken, 1))
	if err == nil || !strings.Contains(err.Error(), "out of memory") || errors.Is(err, ErrWorkerExited) {
		t.Errorf("Execute() error = %v, want the worker's message", err)
	}
	checkMatmul(t, w)
}

func TestExecuteRejectsRequest(t *testing.T) {
	w, _ := startFake(t, modeServe)
	badPos := request(matmul, 1)
	badPos.Pos = -1
	badTensor := request(matmul, 1)
	badTensor.Input.Shape = []int{7}
	tooLarge := request(matmul)
	tooLarge.Input = protocol.NewU8(make([]byte, protocol.MaxPayloadSize))
	for name, tc := range map[string]struct {
		req  executor.Request
		want error
	}{
		"position":  {badPos, nil},
		"tensor":    {badTensor, protocol.ErrMalformed},
		"too large": {tooLarge, protocol.ErrPayloadTooLarge},
	} {
		t.Run(name, func(t *testing.T) {
			_, err := w.Execute(t.Context(), tc.req)
			if err == nil || tc.want != nil && !errors.Is(err, tc.want) {
				t.Errorf("Execute() error = %v, want %v", err, tc.want)
			}
		})
	}
	checkMatmul(t, w) // the worker is unaffected
}

func TestRelease(t *testing.T) {
	w, _ := startFake(t, modeServe)
	req := request(matmul, 4, 8)
	req.Session, req.UseCache = executor.NewSession(), true
	if _, err := w.Execute(t.Context(), req); err != nil {
		t.Fatalf("Execute() error = %v", err)
	}
	if err := w.Release(t.Context(), req.Session); err != nil {
		t.Fatalf("Release() error = %v", err)
	}
	req.Pos = 1
	if _, err := w.Execute(t.Context(), req); !errors.Is(err, executor.ErrCacheMiss) {
		t.Errorf("Execute() after Release error = %v, want ErrCacheMiss", err)
	}
}

func TestExecuteConcurrentAnswersOutOfOrder(t *testing.T) {
	w, p := startFake(t, modeServe)
	var pending [8]<-chan outcome
	for i := range pending {
		pending[i] = executeAsync(t.Context(), w, request(stageHold, float32(i)))
	}
	for range pending {
		p.expect(t, "held")
	}
	if _, err := w.Execute(t.Context(), request(stageFlush)); err != nil {
		t.Fatalf("Execute(flush) error = %v", err)
	}
	for i, ch := range pending {
		got := <-ch
		want := executor.Response{Output: protocol.NewF32([]float32{float32(i)}, 1, 1), Compute: 42}
		if got.err != nil || !reflect.DeepEqual(got.resp, want) {
			t.Errorf("call %d = %+v, %v, want %+v", i, got.resp, got.err, want)
		}
	}
}

func TestExecuteCancelledDropsLateAnswer(t *testing.T) {
	w, p := startFake(t, modeServe)
	ctx, cancel := context.WithCancel(t.Context())
	cancelled := executeAsync(ctx, w, request(stageHold, 1))
	p.expect(t, "held")
	other := executeAsync(t.Context(), w, request(stageHold, 2))
	p.expect(t, "held")

	cancel()
	if got := <-cancelled; !errors.Is(got.err, context.Canceled) {
		t.Fatalf("Execute() error = %v, want context.Canceled", got.err)
	}
	if _, err := w.Execute(ctx, request(matmul, 1)); !errors.Is(err, context.Canceled) {
		t.Errorf("Execute() with a cancelled ctx error = %v, want context.Canceled", err)
	}

	if _, err := w.Execute(t.Context(), request(stageFlush)); err != nil {
		t.Fatalf("Execute(flush) error = %v", err)
	}
	if got := <-other; got.err != nil {
		t.Errorf("other call error = %v", got.err)
	}
	checkMatmul(t, w) // sent after the late answer, so that has been read
}

func TestExecuteCancelledWhileWriting(t *testing.T) {
	w, p := startFake(t, modeServe)
	stalled := executeAsync(t.Context(), w, request(stageStall, 1))

	// Far beyond what the socket buffers hold, so the frame is half-written.
	big := request("test/none")
	big.Input = protocol.NewU8(make([]byte, protocol.MaxPayloadSize-1024))
	ctx, cancel := context.WithCancel(t.Context())
	writing := executeAsync(ctx, w, big)
	p.expect(t, "stalled")
	queued := executeAsync(ctx, w, request(matmul, 1))

	cancel()
	for name, ch := range map[string]<-chan outcome{"writing": writing, "queued": queued} {
		if got := <-ch; !errors.Is(got.err, context.Canceled) {
			t.Errorf("%s call error = %v, want context.Canceled", name, got.err)
		}
	}

	p.resume(t)
	if got := <-stalled; got.err != nil {
		t.Errorf("stalled call error = %v", got.err)
	}
	checkMatmul(t, w) // the stream is still in sync
}

func TestWorkerDies(t *testing.T) {
	for _, stage := range []executor.StageID{
		stageCrash, stageGarbage, stageUnknownID, stageMalformed, stageBadError, stageWrongType,
	} {
		t.Run(strings.TrimPrefix(string(stage), "test/"), func(t *testing.T) {
			w, p := startFake(t, modeServe)
			held := executeAsync(t.Context(), w, request(stageHold, 1))
			p.expect(t, "held")

			if _, err := w.Execute(t.Context(), request(stage, 1)); !errors.Is(err, ErrWorkerExited) {
				t.Errorf("Execute() error = %v, want ErrWorkerExited", err)
			}
			if got := <-held; !errors.Is(got.err, ErrWorkerExited) {
				t.Errorf("pending call error = %v, want ErrWorkerExited", got.err)
			}
			if _, err := w.Execute(t.Context(), request(matmul, 1)); !errors.Is(err, ErrWorkerExited) {
				t.Errorf("later Execute() error = %v, want ErrWorkerExited", err)
			}
			if err := w.Release(t.Context(), executor.Session{}); !errors.Is(err, ErrWorkerExited) {
				t.Errorf("later Release() error = %v, want ErrWorkerExited", err)
			}
			p.waitGone(t) // without Close: losing the connection is enough
			if err := w.Close(); err != nil {
				t.Errorf("Close() error = %v", err)
			}
			checkNoGoroutines(t)
		})
	}
}

func TestClose(t *testing.T) {
	for _, mode := range []string{modeServe, modeParent} {
		t.Run(mode, func(t *testing.T) {
			w, p := startFake(t, mode)
			held := executeAsync(t.Context(), w, request(stageHold, 1))
			p.expect(t, "held")

			first := make(chan error, 1)
			go func() { first <- w.Close() }()
			if err := errors.Join(w.Close(), <-first, w.Close()); err != nil {
				t.Errorf("Close() error = %v", err)
			}
			if got := <-held; !errors.Is(got.err, ErrWorkerExited) {
				t.Errorf("pending call error = %v, want ErrWorkerExited", got.err)
			}
			p.waitGone(t)
			checkNoGoroutines(t)
		})
	}
}

func TestCloseKillsHungWorker(t *testing.T) {
	for _, mode := range []string{modeHang, modeParentHang} {
		t.Run(mode, func(t *testing.T) {
			wit := newWitness(t)
			cfg := fakeConfig(t, mode)
			cfg.closeGrace = 100 * time.Millisecond
			w, err := Start(t.Context(), cfg)
			if err != nil {
				t.Fatalf("Start() error = %v", err)
			}
			p := wit.next(t)
			for range 2 {
				if err := w.Close(); err == nil || !strings.Contains(err.Error(), "killed") {
					t.Errorf("Close() error = %v, want it to report the kill", err)
				}
			}
			p.waitGone(t)
			checkNoGoroutines(t)
		})
	}
}

func TestStartIgnoresStrangers(t *testing.T) {
	w, _ := startFake(t, modeStrangers)
	checkMatmul(t, w)
	if err := w.Close(); err != nil {
		t.Errorf("Close() error = %v", err)
	}
	checkNoGoroutines(t)
}

func TestStartWorkerCrashes(t *testing.T) {
	cfg := fakeConfig(t, modeCrash)
	var stderr bytes.Buffer
	cfg.Stderr = &stderr
	began := time.Now()
	_, err := Start(t.Context(), cfg)
	if !errors.Is(err, ErrWorkerExited) {
		t.Fatalf("Start() error = %v, want ErrWorkerExited", err)
	}
	if elapsed := time.Since(began); elapsed >= patience {
		t.Errorf("Start() took %v, want it to fail when the worker does", elapsed)
	}
	const said = "cannot load matmul 0:1 on auto in f32"
	for _, want := range []string{"exit status 3", said} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("Start() error = %v, want it to contain %q", err, want)
		}
	}
	if got := strings.TrimSpace(stderr.String()); got != said {
		t.Errorf("Stderr got %q, want %q", got, said)
	}
	checkNoGoroutines(t)
}

func TestStartGivesUp(t *testing.T) {
	wit := newWitness(t)
	t.Run("timeout", func(t *testing.T) {
		cfg := fakeConfig(t, modeNeverReady)
		ctx, cancel := context.WithTimeout(t.Context(), 100*time.Millisecond)
		defer cancel()
		if _, err := Start(ctx, cfg); !errors.Is(err, context.DeadlineExceeded) {
			t.Errorf("Start() error = %v, want context.DeadlineExceeded", err)
		}
		checkNoGoroutines(t) // the process may have been killed before it came up
	})
	t.Run("cancelled", func(t *testing.T) {
		cfg := fakeConfig(t, modeNeverReady)
		ctx, cancel := context.WithCancel(t.Context())
		failed := make(chan error, 1)
		go func() {
			_, err := Start(ctx, cfg)
			failed <- err
		}()
		p := wit.next(t)
		cancel()
		if err := <-failed; !errors.Is(err, context.Canceled) {
			t.Errorf("Start() error = %v, want context.Canceled", err)
		}
		p.waitGone(t)
		checkNoGoroutines(t)
	})
}

func TestStartErrors(t *testing.T) {
	if _, err := Start(t.Context(), Config{Command: []string{"shardwave-no-such-command"}}); err == nil {
		t.Error("Start() with a missing command: error = nil")
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := Start(ctx, fakeConfig(t, modeServe)); !errors.Is(err, context.Canceled) {
		t.Errorf("Start() with a cancelled ctx error = %v, want context.Canceled", err)
	}
}

func TestTailKeepsTheEnd(t *testing.T) {
	var tl tail
	if got := tl.String(); got != "no output on stderr" {
		t.Errorf("empty tail = %q", got)
	}
	for range 3 {
		if _, err := tl.Write(bytes.Repeat([]byte("x"), tailSize)); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := tl.Write([]byte("end\n")); err != nil {
		t.Fatal(err)
	}
	if got := tl.String(); len(tl.buf) != tailSize || !strings.HasSuffix(got, "xend") {
		t.Errorf("tail holds %d bytes ending in %q, want %d ending in xend", len(tl.buf), got[len(got)-4:], tailSize)
	}
}
