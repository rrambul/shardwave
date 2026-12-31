package main

import (
	"context"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/rrambul/shardwave/internal/executor"
	"github.com/rrambul/shardwave/internal/protocol"
)

// The test binary stands in for uv, and so for the worker, when fakeEnv is set.
const (
	fakeEnv    = "SHARDWAVE_FAKE_UV"
	fakeServe  = "serve"  // serves fakeModel and logs each Release
	fakeCrash  = "crash"  // the same, but one worker dies in mid-generation
	fakeHang   = "hang"   // survives the end of the connection
	fakeBroken = "broken" // cannot load its stage
)

// noExitDelay is a value of GORACE. With -race, a process that exits with 0
// would otherwise wait for a second.
const noExitDelay = "atexit_sleep_ms=0"

// crashAt is the request that kills a fakeCrash worker, after the prefill of
// both generate and bench.
const crashAt = 20

func fakeWorker(mode string) error {
	arg := func(name string) string { return os.Args[slices.Index(os.Args, name)+1] }
	model := &fakeModel{cache: make(map[executor.Session][fakeLayers]float32)}
	if _, err := fmt.Sscanf(arg("--layers"), "%d:%d", &model.first, &model.end); err != nil || mode == fakeBroken {
		return fmt.Errorf("no such layers in %s on %s", arg("--dtype"), arg("--device"))
	}
	var ready protocol.Ready
	if _, err := hex.Decode(ready.Token[:], []byte(os.Getenv("SHARDWAVE_WORKER_TOKEN"))); err != nil {
		return err
	}
	payload, err := ready.MarshalBinary()
	if err != nil {
		return err
	}
	var d net.Dialer
	conn, err := d.DialContext(context.Background(), "tcp", arg("--connect"))
	if err != nil {
		return err
	}
	if err := protocol.WriteFrame(conn, protocol.Frame{Type: protocol.MsgReady, Payload: payload}); err != nil {
		return err
	}
	for requests := 0; ; {
		f, err := protocol.ReadFrame(conn)
		if mode == fakeHang && err != nil {
			time.Sleep(time.Minute) // the node kills us long before
		}
		if errors.Is(err, io.EOF) {
			return nil
		}
		if err != nil {
			return err
		}
		switch f.Type {
		case protocol.MsgRelease:
			var m protocol.Release
			if err := m.UnmarshalBinary(f.Payload); err != nil {
				return err
			}
			delete(model.cache, m.Session)
			fmt.Fprintln(os.Stderr, "released")
		case protocol.MsgExecute:
			if requests++; mode == fakeCrash && requests == crashAt && firstToCrash() {
				return errors.New("crashed on request")
			}
			if err := model.answer(conn, f.Payload); err != nil {
				return err
			}
		default:
			return fmt.Errorf("unexpected %v frame", f.Type)
		}
	}
}

// firstToCrash reports whether no other worker of this test has crashed.
func firstToCrash() bool {
	self, err := os.Executable()
	if err != nil {
		return false
	}
	f, err := os.OpenFile(filepath.Join(filepath.Dir(self), "crashed"), os.O_CREATE|os.O_EXCL, 0o600)
	if err != nil {
		return false
	}
	return f.Close() == nil
}

const (
	fakeLayers = 4
	fakeVocab  = 26 // the letters; any byte can be encoded
)

// fakeModel is a tiny language model. Each layer adds up what it saw so far,
// so that a token depends on all tokens before it, and the state of the layers
// is a KV cache that has to match the position.
type fakeModel struct {
	first, end int
	cache      map[executor.Session][fakeLayers]float32
}

func (m *fakeModel) answer(w io.Writer, payload []byte) error {
	var msg protocol.Execute
	if err := msg.UnmarshalBinary(payload); err != nil {
		return err
	}
	f := protocol.Frame{Type: protocol.MsgResult}
	out, err := m.run(executor.RequestFrom(&msg))
	if err == nil {
		f.Payload, err = executor.Response{Output: out, Compute: time.Microsecond}.Message(msg.ID).MarshalBinary()
	}
	if err != nil {
		f.Type = protocol.MsgError
		if f.Payload, err = executor.ErrorMessage(msg.ID, err).MarshalBinary(); err != nil {
			return err
		}
	}
	return protocol.WriteFrame(w, f)
}

func (m *fakeModel) run(req executor.Request) (protocol.Tensor, error) {
	switch _, name, _ := cutStage(req.Stage); name {
	case "device":
		return protocol.NewU8([]byte("fake")), nil
	case "eos":
		return protocol.NewI64([]int64{fakeVocab}, 1), nil // never predicted
	case "encode":
		tokens := make([]int64, len(req.Input.Data))
		for i, b := range req.Input.Data {
			tokens[i] = int64(b % fakeVocab)
		}
		return protocol.NewI64(tokens, 1, len(tokens)), nil
	case "decode":
		tokens, err := req.Input.Int64s()
		text := make([]byte, len(tokens))
		for i, token := range tokens {
			text[i] = "abcdefghijklmnopqrstuvwxyz"[token]
		}
		return protocol.NewU8(text), err
	default:
		return m.forward(req)
	}
}

func (m *fakeModel) forward(req executor.Request) (protocol.Tensor, error) {
	var x []float32
	var err error
	if m.first == 0 {
		var tokens []int64
		tokens, err = req.Input.Int64s()
		for _, token := range tokens {
			x = append(x, float32(token))
		}
	} else {
		x, err = req.Input.Float32s()
	}
	if err != nil {
		return protocol.Tensor{}, err
	}
	state, cached := m.cache[req.Session]
	if req.UseCache && cached != (req.Pos > 0) {
		return protocol.Tensor{}, executor.ErrCacheMiss
	}
	for layer := m.first; layer < m.end; layer++ {
		sum := state[layer]
		for i := range x {
			sum = float32((int(sum+x[i]) + 1) % fakeVocab)
			x[i] = sum
		}
		state[layer] = sum
	}
	if req.UseCache {
		m.cache[req.Session] = state
	}
	if m.end < fakeLayers {
		return protocol.NewF32(x, 1, len(x), 1), nil
	}
	token := int(x[len(x)-1])
	if strings.HasSuffix(string(req.Stage), "/next") {
		return protocol.NewI64([]int64{int64(token)}, 1), nil
	}
	logits := make([]float32, fakeVocab)
	logits[token] = 1
	return protocol.NewF32(logits, 1, fakeVocab), nil
}

// fakeUV puts the test binary on PATH under the name uv.
func fakeUV(t *testing.T, mode string) {
	t.Helper()
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	binary, err := os.ReadFile(self)
	if err != nil {
		t.Fatal(err)
	}
	dir, name := t.TempDir(), "uv"
	if runtime.GOOS == "windows" {
		name += ".exe"
	}
	if err := os.WriteFile(filepath.Join(dir, name), binary, 0o700); err != nil { //nolint:gosec // it has to be executable
		t.Fatal(err)
	}
	t.Setenv("PATH", dir+string(os.PathListSeparator)+os.Getenv("PATH"))
	t.Setenv(fakeEnv, mode)
	t.Setenv("GORACE", noExitDelay)
}

// startNode runs the node command in this process until the test ends, and
// returns its address.
func startNode(t *testing.T, log *logBuffer, args ...string) string {
	t.Helper()
	status, done := 0, make(chan struct{})
	go func() {
		defer close(done)
		status = run(t.Context(), append([]string{"node", "--listen", "127.0.0.1:0"}, args...), io.Discard, log)
	}()
	t.Cleanup(func() { // t.Context() has ended
		if <-done; status != 0 {
			t.Errorf("run(node) = %d, want 0", status)
		}
	})
	_, rest, _ := strings.Cut(log.await(t, done, "address", listening), "addr=")
	return strings.Fields(rest)[0]
}

// listening reports whether a node has logged its address.
func listening(log string) bool {
	_, rest, ok := strings.Cut(log, "msg=listening")
	return ok && strings.Contains(rest, "\n")
}
