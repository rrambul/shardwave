package python

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"sync"
	"sync/atomic"
	"time"

	"github.com/rrambul/shardwave/internal/executor"
)

// Supervisor keeps a worker running: one that dies or hangs is replaced.
type Supervisor struct {
	cfg    Config
	log    *slog.Logger
	worker atomic.Pointer[Worker] // the last one that was ready, possibly dead

	cancel   context.CancelFunc
	wg       sync.WaitGroup
	closeErr error // safe to read after wg.Wait
}

// Supervise starts a worker and restarts it until Close. ctx bounds the first
// start only, and an error of that start is returned: it is a configuration
// mistake more often than an accident.
func Supervise(ctx context.Context, cfg Config, log *slog.Logger) (*Supervisor, error) {
	cfg = cfg.withDefaults()
	w, err := Start(ctx, cfg)
	if err != nil {
		return nil, err
	}
	ctx, cancel := context.WithCancel(context.WithoutCancel(ctx))
	s := &Supervisor{cfg: cfg, log: log, cancel: cancel}
	s.worker.Store(w)
	s.wg.Go(func() { s.run(ctx, w) })
	return s, nil
}

// Execute runs req in the current worker. The error matches
// executor.ErrStageDown if the worker is gone or dies before it answers.
func (s *Supervisor) Execute(ctx context.Context, req executor.Request) (executor.Response, error) {
	resp, err := s.worker.Load().Execute(ctx, req)
	if errors.Is(err, ErrWorkerExited) {
		err = fmt.Errorf("%w: %w", executor.ErrStageDown, err)
	}
	return resp, err
}

// Release frees the session's KV cache, which a dead worker has already done.
func (s *Supervisor) Release(ctx context.Context, session executor.Session) error {
	err := s.worker.Load().Release(ctx, session)
	if errors.Is(err, ErrWorkerExited) {
		return nil
	}
	return err
}

// Close stops the worker, or the attempt to restart it. Nothing is left
// running. It returns an error if it had to kill a worker that was serving.
func (s *Supervisor) Close() error {
	s.cancel()
	s.wg.Wait()
	return s.closeErr
}

func (s *Supervisor) run(ctx context.Context, w *Worker) {
	delay := s.cfg.restartDelay
	for w != nil {
		ready := time.Now()
		select {
		case <-w.dead:
		case <-ctx.Done():
			s.closeErr = w.Close()
			return
		}
		if time.Since(ready) >= s.cfg.stableAfter {
			delay = s.cfg.restartDelay
		}
		_ = w.Close() // if it had to kill, the exit status says so
		s.log.Error("worker is down", "err", w.err, "status", w.proc.status(), "restart_in", delay)
		w, delay = s.restart(ctx, delay)
	}
}

// restart tries until a worker is ready, and returns it with the delay to use
// if it dies early. The worker is nil if ctx ended first.
func (s *Supervisor) restart(ctx context.Context, delay time.Duration) (*Worker, time.Duration) {
	for {
		select {
		case <-time.After(delay):
		case <-ctx.Done():
			return nil, 0
		}
		delay = min(2*delay, s.cfg.maxRestartDelay)
		limited, cancel := context.WithTimeoutCause(ctx, s.cfg.RestartTimeout,
			fmt.Errorf("worker was not ready within %v: %w", s.cfg.RestartTimeout, context.DeadlineExceeded))
		w, err := Start(limited, s.cfg)
		cancel()
		if err == nil {
			s.worker.Store(w)
			s.log.Info("worker restarted")
			return w, delay
		}
		if ctx.Err() != nil {
			return nil, 0
		}
		s.log.Error("worker did not restart", "err", err, "retry_in", delay)
	}
}
