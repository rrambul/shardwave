package python

import (
	"bytes"
	"context"
	"errors"
	"log/slog"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/rrambul/shardwave/internal/executor"
)

// logTap is a slog.Handler that lets a test wait for what the supervisor logs.
type logTap chan slog.Record

func (logTap) Enabled(context.Context, slog.Level) bool { return true }
func (l logTap) WithAttrs([]slog.Attr) slog.Handler     { return l }
func (l logTap) WithGroup(string) slog.Handler          { return l }
func (l logTap) Handle(_ context.Context, r slog.Record) error {
	l <- r
	return nil
}

func (l logTap) next(t *testing.T) slog.Record {
	t.Helper()
	select {
	case r := <-l:
		return r
	case <-time.After(patience):
		t.Fatal("the supervisor logged nothing")
		return slog.Record{}
	}
}

func (l logTap) expect(t *testing.T, msg string) slog.Record {
	t.Helper()
	r := l.next(t)
	if r.Message != msg {
		t.Fatalf("supervisor logged %q, want %q", r.Message, msg)
	}
	return r
}

func (l logTap) skipTo(t *testing.T, msg string) {
	t.Helper()
	for {
		if l.next(t).Message == msg {
			return
		}
	}
}

// delayOf returns the delay that r announces.
func delayOf(r slog.Record) time.Duration {
	var d time.Duration
	r.Attrs(func(a slog.Attr) bool {
		if a.Key == "restart_in" || a.Key == "retry_in" {
			d = a.Value.Duration()
		}
		return true
	})
	return d
}

// errorOf returns the error that r carries.
func errorOf(r slog.Record) string {
	var msg string
	r.Attrs(func(a slog.Attr) bool {
		if a.Key == "err" {
			msg = a.Value.String()
		}
		return true
	})
	return msg
}

const (
	logDown      = "worker is down"
	logRestarted = "worker restarted"
	logFailed    = "worker did not restart"
)

// superviseFake supervises a fake worker with cfg, which comes from fakeConfig.
func superviseFake(t *testing.T, cfg Config) (*Supervisor, logTap) {
	t.Helper()
	log := make(logTap, 1000) // never blocks the supervisor
	ctx, cancel := context.WithCancel(t.Context())
	s, err := Supervise(ctx, cfg, slog.New(log))
	cancel() // must not matter after the start
	if err != nil {
		t.Fatalf("Supervise() error = %v", err)
	}
	t.Cleanup(func() { _ = s.Close() })
	return s, log
}

func crash(t *testing.T, s *Supervisor) {
	t.Helper()
	if _, err := s.Execute(t.Context(), request(stageCrash, 1)); !errors.Is(err, executor.ErrStageDown) {
		t.Fatalf("Execute(crash) error = %v, want ErrStageDown", err)
	}
}

func TestSuperviseRestartsWorker(t *testing.T) {
	wit := newWitness(t)
	cfg := fakeConfig(t, modeServe)
	cfg.restartDelay = time.Millisecond
	s, log := superviseFake(t, cfg)
	p := wit.next(t)

	cached := request(matmul, 4, 8)
	cached.Session, cached.UseCache = executor.NewSession(), true
	for _, stage := range []executor.StageID{stageCrash, stageGarbage} {
		if _, err := s.Execute(t.Context(), cached); err != nil {
			t.Fatalf("Execute() error = %v", err)
		}
		held := executeAsync(t.Context(), s, request(stageHold, 1))
		p.expect(t, "held")
		if _, err := s.Execute(t.Context(), request(stage, 1)); !errors.Is(err, executor.ErrStageDown) {
			t.Errorf("Execute(%s) error = %v, want ErrStageDown", stage, err)
		}
		if got := <-held; !errors.Is(got.err, executor.ErrStageDown) {
			t.Errorf("pending call error = %v, want ErrStageDown", got.err)
		}
		log.expect(t, logDown)
		p.waitGone(t)

		p = wit.next(t)
		log.expect(t, logRestarted)
		checkMatmul(t, s)
		lost := cached
		lost.Pos = 1
		if _, err := s.Execute(t.Context(), lost); !errors.Is(err, executor.ErrCacheMiss) {
			t.Errorf("Execute() with the cache of the old worker error = %v, want ErrCacheMiss", err)
		}
	}
	if err := s.Close(); err != nil {
		t.Errorf("Close() error = %v", err)
	}
	p.waitGone(t)
	checkNoGoroutines(t)
}

// executeUntilUp calls Execute as a client that recovers does: again while the
// stage is down.
func executeUntilUp(t *testing.T, s *Supervisor, log logTap) {
	t.Helper()
	for {
		_, err := s.Execute(t.Context(), request(matmul, 1))
		if err == nil {
			return
		}
		if !errors.Is(err, executor.ErrStageDown) {
			t.Fatalf("Execute() error = %v, want ErrStageDown", err)
		}
		log.skipTo(t, logRestarted)
	}
}

func TestSuperviseRestartsHungWorker(t *testing.T) {
	wit := newWitness(t)
	cfg := fakeConfig(t, modeHang) // would survive losing its connection
	cfg.RequestTimeout = 300 * time.Millisecond
	cfg.restartDelay = time.Millisecond
	cfg.closeGrace = patience
	s, log := superviseFake(t, cfg)
	t.Setenv(modeEnv, modeServe) // the replacement ends with its connection
	p := wit.next(t)
	if _, err := s.Execute(t.Context(), request(stageHold, 1)); !errors.Is(err, executor.ErrStageDown) {
		t.Errorf("Execute() error = %v, want ErrStageDown", err)
	}
	p.waitGone(t)
	executeUntilUp(t, s, log)
}

func TestSuperviseReplacesWorkerHungInRestart(t *testing.T) {
	wit := newWitness(t)
	cfg := fakeConfig(t, modeServe)
	cfg.RestartTimeout = 500 * time.Millisecond
	cfg.restartDelay = time.Millisecond
	s, log := superviseFake(t, cfg)
	wit.next(t)

	t.Setenv(modeEnv, modeNeverReady)
	crash(t, s)
	log.expect(t, logDown)
	hung := wit.next(t)
	t.Setenv(modeEnv, modeServe)
	hung.waitGone(t)
	if got, want := errorOf(log.expect(t, logFailed)), "worker was not ready within 500ms"; !strings.Contains(got, want) {
		t.Errorf("logged error = %q, want it to contain %q", got, want)
	}
	executeUntilUp(t, s, log)
}

func TestSuperviseFirstStartIgnoresRestartTimeout(t *testing.T) {
	newWitness(t)
	cfg := fakeConfig(t, modeServe)
	cfg.RestartTimeout = time.Nanosecond
	s, _ := superviseFake(t, cfg)
	checkMatmul(t, s)
}

func TestSuperviseWhileDown(t *testing.T) {
	newWitness(t)
	cfg := fakeConfig(t, modeServe)
	cfg.restartDelay = time.Hour
	s, log := superviseFake(t, cfg)

	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if err := s.Release(ctx, executor.NewSession()); !errors.Is(err, context.Canceled) {
		t.Errorf("Release() with a cancelled ctx error = %v, want context.Canceled", err)
	}
	if err := s.Release(t.Context(), executor.NewSession()); err != nil {
		t.Errorf("Release() error = %v", err)
	}

	crash(t, s)
	log.expect(t, logDown)
	crash(t, s) // at once: the restart is an hour away
	if err := s.Release(t.Context(), executor.NewSession()); err != nil {
		t.Errorf("Release() while down error = %v", err)
	}
	if err := s.Close(); err != nil {
		t.Errorf("Close() error = %v", err)
	}
	crash(t, s) // and after Close
	checkNoGoroutines(t)
}

func TestSuperviseBacksOff(t *testing.T) {
	newWitness(t)
	cfg := fakeConfig(t, modeServe)
	cfg.restartDelay = 5 * time.Millisecond
	cfg.maxRestartDelay = 20 * time.Millisecond
	cfg.stableAfter = time.Hour
	s, log := superviseFake(t, cfg)

	t.Setenv(modeEnv, modeCrash)
	crash(t, s)
	last := log.expect(t, logDown)
	if got := delayOf(last); got != cfg.restartDelay {
		t.Errorf("first delay = %v, want %v", got, cfg.restartDelay)
	}
	for _, want := range []time.Duration{10, 20, 20} {
		r := log.expect(t, logFailed)
		if gap := r.Time.Sub(last.Time); gap < delayOf(last) {
			t.Errorf("the restart came after %v, want at least %v", gap, delayOf(last))
		}
		if got := delayOf(r); got != want*time.Millisecond {
			t.Errorf("delay = %v, want %v", got, want*time.Millisecond)
		}
		last = r
	}

	t.Setenv(modeEnv, modeServe)
	log.skipTo(t, logRestarted)
	checkMatmul(t, s)
	crash(t, s) // this worker did not run for long
	if got := delayOf(log.expect(t, logDown)); got != cfg.maxRestartDelay {
		t.Errorf("delay after an early crash = %v, want %v", got, cfg.maxRestartDelay)
	}
}

func TestRestartDefaults(t *testing.T) {
	c := Config{}.withDefaults()
	if c.RestartTimeout != time.Minute {
		t.Errorf("restart timeout = %v, want 1m0s", c.RestartTimeout)
	}
	got := []time.Duration{c.restartDelay, c.maxRestartDelay, c.stableAfter}
	if want := []time.Duration{time.Second, 30 * time.Second, time.Minute}; !slices.Equal(got, want) {
		t.Errorf("first delay, longest delay, stable after = %v, want %v", got, want)
	}
}

func TestSuperviseResetsDelay(t *testing.T) {
	newWitness(t)
	cfg := fakeConfig(t, modeServe)
	cfg.restartDelay = time.Millisecond
	cfg.stableAfter = time.Nanosecond
	s, log := superviseFake(t, cfg)
	for range 3 {
		crash(t, s)
		if got := delayOf(log.expect(t, logDown)); got != cfg.restartDelay {
			t.Errorf("delay = %v, want %v", got, cfg.restartDelay)
		}
		log.expect(t, logRestarted)
	}
}

func TestSuperviseReturnsFirstError(t *testing.T) {
	log := make(logTap, 1)
	_, err := Supervise(t.Context(), fakeConfig(t, modeCrash), slog.New(log))
	if !errors.Is(err, ErrWorkerExited) || !strings.Contains(err.Error(), "cannot load") {
		t.Errorf("Supervise() error = %v, want ErrWorkerExited with the worker's message", err)
	}
	if len(log) != 0 {
		t.Errorf("Supervise() logged %q as well as returning it", (<-log).Message)
	}
	checkNoGoroutines(t)
}

func TestSuperviseClose(t *testing.T) {
	// Each case brings the supervisor to one moment of a restart and returns the
	// processes that Close must not leave behind.
	tests := []struct {
		name  string
		mode  string
		delay time.Duration
		until func(t *testing.T, s *Supervisor, log logTap, wit *witness) []*fakeProcess
	}{
		{"running", modeServe, time.Hour, func(t *testing.T, _ *Supervisor, _ logTap, wit *witness) []*fakeProcess {
			t.Helper()
			return []*fakeProcess{wit.next(t)}
		}},
		{"dead and not gone", modeHang, time.Hour, func(t *testing.T, s *Supervisor, _ logTap, wit *witness) []*fakeProcess {
			t.Helper()
			p := wit.next(t)
			if _, err := s.Execute(t.Context(), request(stageGarbage, 1)); !errors.Is(err, executor.ErrStageDown) {
				t.Errorf("Execute() error = %v, want ErrStageDown", err)
			}
			p.expect(t, "disconnected")
			return []*fakeProcess{p}
		}},
		{"waiting", modeServe, time.Hour, func(t *testing.T, s *Supervisor, log logTap, wit *witness) []*fakeProcess {
			t.Helper()
			p := wit.next(t)
			crash(t, s)
			log.expect(t, logDown)
			return []*fakeProcess{p}
		}},
		{"starting", modeServe, time.Millisecond, func(t *testing.T, s *Supervisor, _ logTap, wit *witness) []*fakeProcess {
			t.Helper()
			p := wit.next(t)
			t.Setenv(modeEnv, modeNeverReady)
			crash(t, s)
			return []*fakeProcess{p, wit.next(t)}
		}},
		{"ready again", modeServe, time.Millisecond, func(t *testing.T, s *Supervisor, _ logTap, wit *witness) []*fakeProcess {
			t.Helper()
			p := wit.next(t)
			crash(t, s)
			return []*fakeProcess{p, wit.next(t)} // up, and about to connect
		}},
		{"failing", modeServe, time.Microsecond, func(t *testing.T, s *Supervisor, log logTap, wit *witness) []*fakeProcess {
			t.Helper()
			p := wit.next(t)
			t.Setenv(modeEnv, modeCrash)
			crash(t, s)
			log.expect(t, logDown)
			log.expect(t, logFailed)
			return []*fakeProcess{p}
		}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			wit := newWitness(t)
			cfg := fakeConfig(t, tc.mode)
			cfg.restartDelay, cfg.maxRestartDelay = tc.delay, tc.delay
			cfg.closeGrace = 200 * time.Millisecond
			if tc.mode == modeServe {
				cfg.closeGrace = patience
			}
			s, log := superviseFake(t, cfg)
			procs := tc.until(t, s, log, wit)

			began := time.Now()
			first := make(chan error, 1)
			go func() { first <- s.Close() }()
			if err := errors.Join(s.Close(), <-first, s.Close()); err != nil {
				t.Errorf("Close() error = %v", err)
			}
			if took := time.Since(began); took >= patience {
				t.Errorf("Close() took %v", took)
			}
			for _, p := range procs {
				p.waitGone(t)
			}
			checkNoGoroutines(t)
		})
	}
}

func TestSuperviseConcurrentCalls(t *testing.T) {
	newWitness(t)
	cfg := fakeConfig(t, modeServe)
	cfg.restartDelay = time.Millisecond
	cfg.stableAfter = time.Nanosecond
	s, log := superviseFake(t, cfg)

	stop := make(chan struct{})
	callers := make(chan error, 4)
	for range cap(callers) {
		go func() {
			for {
				select {
				case <-stop:
					callers <- nil
					return
				default:
				}
				_, err := s.Execute(t.Context(), request(matmul, 1))
				if err == nil || errors.Is(err, executor.ErrStageDown) {
					err = s.Release(t.Context(), executor.Session{})
				}
				if err != nil {
					callers <- err
					return
				}
			}
		}()
	}
	for range 3 {
		crash(t, s)
		log.expect(t, logDown)
		log.expect(t, logRestarted)
	}
	if err := s.Close(); err != nil { // with calls under way
		t.Errorf("Close() error = %v", err)
	}
	close(stop)
	for range cap(callers) {
		if err := <-callers; err != nil {
			t.Errorf("a caller got %v, want only ErrStageDown", err)
		}
	}
	checkNoGoroutines(t)
}

func TestSuperviseLogsCause(t *testing.T) {
	newWitness(t)
	var out bytes.Buffer
	cfg := fakeConfig(t, modeServe)
	cfg.restartDelay = time.Hour
	s, err := Supervise(t.Context(), cfg, slog.New(slog.NewTextHandler(&out, nil)))
	if err != nil {
		t.Fatalf("Supervise() error = %v", err)
	}
	crash(t, s)
	if err := s.Close(); err != nil { // the log is complete after this
		t.Errorf("Close() error = %v", err)
	}
	if got := out.String(); !strings.Contains(got, `status="exit status 3"`) {
		t.Errorf("log = %q, want the exit status", got)
	}
}
