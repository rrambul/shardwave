// Package python runs model stages in a Python worker process, reached over
// loopback TCP with the frames of package protocol.
package python

import (
	"bytes"
	"cmp"
	"context"
	"crypto/rand"
	"crypto/subtle"
	"errors"
	"fmt"
	"io"
	"net"
	"sync"
	"time"

	"github.com/rrambul/shardwave/internal/protocol"
)

const (
	defaultRestartTimeout  = time.Minute
	defaultRequestTimeout  = time.Minute
	defaultCloseGrace      = 5 * time.Second
	defaultRestartDelay    = time.Second
	defaultMaxRestartDelay = 30 * time.Second
	defaultStableAfter     = time.Minute
)

// ErrWorkerExited is returned by every call once the worker is gone, whether
// it crashed, hung, broke the protocol, or was closed.
var ErrWorkerExited = errors.New("python: worker exited")

// Config describes the worker to start.
type Config struct {
	Command []string // default: uv run --project python python -m shardwave_worker
	Model   string
	Layers  string    // half-open range, "A:B"
	Device  string    // default: auto
	DType   string    // of the parameters and the KV cache, f32 or bf16; default: f32
	Stderr  io.Writer // the worker's logs; nil discards them

	// RestartTimeout is how long a worker that Supervise starts again may take
	// to be ready. The first start has no limit but its context, because it may
	// download weights, and a download that is stopped starts over.
	// Default: 60 seconds.
	RestartTimeout time.Duration

	// RequestTimeout is how long the worker may owe answers without giving one
	// before it counts as hung and is killed. Default: 60 seconds.
	RequestTimeout time.Duration

	closeGrace      time.Duration
	restartDelay    time.Duration // the first one; it doubles up to maxRestartDelay
	maxRestartDelay time.Duration
	stableAfter     time.Duration // a worker that ran this long resets the delay
}

func (c Config) withDefaults() Config {
	if len(c.Command) == 0 {
		c.Command = []string{"uv", "run", "--project", "python", "python", "-m", "shardwave_worker"}
	}
	if c.Device == "" {
		c.Device = "auto"
	}
	if c.DType == "" {
		c.DType = "f32"
	}
	if c.Stderr == nil {
		c.Stderr = io.Discard
	}
	c.RestartTimeout = cmp.Or(c.RestartTimeout, defaultRestartTimeout)
	c.RequestTimeout = cmp.Or(c.RequestTimeout, defaultRequestTimeout)
	c.closeGrace = cmp.Or(c.closeGrace, defaultCloseGrace)
	c.restartDelay = cmp.Or(c.restartDelay, defaultRestartDelay)
	c.maxRestartDelay = cmp.Or(c.maxRestartDelay, defaultMaxRestartDelay)
	c.stableAfter = cmp.Or(c.stableAfter, defaultStableAfter)
	return c
}

// Start spawns a worker and waits until its stage is loaded. ctx bounds the
// start only; the worker then runs until Close.
func Start(ctx context.Context, cfg Config) (*Worker, error) {
	cfg = cfg.withDefaults()
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	var lc net.ListenConfig
	ln, err := lc.Listen(ctx, "tcp", "127.0.0.1:0")
	if err != nil {
		return nil, fmt.Errorf("python: listen: %w", err)
	}
	var token [32]byte
	_, _ = rand.Read(token[:]) // never fails: crypto/rand aborts the program instead

	proc, err := startProcess(ctx, cfg, ln.Addr().String(), token)
	if err != nil {
		_ = ln.Close() // the start error is the one that matters
		return nil, fmt.Errorf("python: start worker: %w", err)
	}
	conn, err := awaitReady(ctx, cancel, ln, token, proc)
	if err != nil {
		proc.stop(0)
		return nil, err
	}
	return newWorker(conn, proc, cfg), nil
}

// awaitReady returns the first connection that presents token. It calls
// cancel, which drops all other connections, and closes ln.
func awaitReady(ctx context.Context, cancel context.CancelFunc, ln net.Listener, token [32]byte, proc *process) (net.Conn, error) {
	ready := make(chan net.Conn, 1)
	var wg sync.WaitGroup
	wg.Go(func() {
		for {
			conn, err := ln.Accept()
			if err != nil {
				return
			}
			// One goroutine each, so a silent stranger cannot block the worker.
			wg.Go(func() {
				if !authenticate(ctx, conn, token) {
					_ = conn.Close() // not our worker
					return
				}
				select {
				case ready <- conn:
				default:
					_ = conn.Close() // the token was already used
				}
			})
		}
	})

	var conn net.Conn
	var err error
	select {
	case conn = <-ready:
	case <-proc.exited:
		err = fmt.Errorf("%w before it was ready (%s): %s", ErrWorkerExited, proc.status(), proc.tail.String())
	case <-ctx.Done():
		err = fmt.Errorf("python: start worker: %w", context.Cause(ctx))
	}

	cancel()
	_ = ln.Close() // unblocks Accept
	wg.Wait()
	select {
	case late := <-ready:
		_ = late.Close() // lost the race against an error or another connection
	default:
	}
	return conn, err
}

// authenticate reports whether conn opens with Ready{token} before ctx ends.
func authenticate(ctx context.Context, conn net.Conn, token [32]byte) bool {
	stop := context.AfterFunc(ctx, func() { _ = conn.Close() })

	msg := protocol.Ready{Token: token}
	payload, _ := msg.MarshalBinary() // Ready.MarshalBinary has no failure path
	var want bytes.Buffer
	_ = protocol.WriteFrame(&want, protocol.Frame{Type: protocol.MsgReady, Payload: payload}) // cannot fail: valid type, 32 bytes

	// Comparing raw bytes means a stranger cannot make us allocate a payload.
	got := make([]byte, want.Len())
	_, err := io.ReadFull(conn, got)
	return stop() && err == nil && subtle.ConstantTimeCompare(got, want.Bytes()) == 1
}
