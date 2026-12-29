package pipeline

import (
	"context"
	"errors"
	"sync"
	"time"

	"github.com/rrambul/shardwave/internal/executor"
	"github.com/rrambul/shardwave/internal/transport"
)

const (
	minRetryDelay = 100 * time.Millisecond
	maxRetryDelay = time.Second // a retry runs the text again up to the lost stage
)

// ErrStageTimeout reports a request that took longer than Options.StageTimeout.
var ErrStageTimeout = errors.New("pipeline: stage did not answer in time")

func recoverable(err error) bool {
	return errors.Is(err, transport.ErrNotConnected) ||
		errors.Is(err, executor.ErrStageDown) ||
		errors.Is(err, executor.ErrCacheMiss) ||
		errors.Is(err, ErrStageTimeout)
}

// generation is the state of one call of Generate that a recovery changes.
type generation struct {
	p    *Pipeline
	opts Options

	session    executor.Session
	cached     int // tokens that every stage holds for session
	hidden     int // size of the activations of one token; 0 until a stage returned some
	recoveries int
	releases   sync.WaitGroup // of abandoned sessions
}

// try calls request until it succeeds, fails for good or has failed for
// Options.RetryFor. It counts from the first failure, so that one that takes
// long to show, such as a hang, is retried too. Each retry gets a new session.
func (g *generation) try(ctx context.Context, request func() error) error {
	delay := minRetryDelay
	var failed time.Time // for the first time; zero until then
	for {
		err := request()
		if err == nil {
			if !failed.IsZero() {
				g.recoveries++
			}
			return nil
		}
		if g.opts.RetryFor == 0 || !recoverable(err) {
			return err
		}
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if failed.IsZero() {
			failed = time.Now()
		}
		left := g.opts.RetryFor - time.Since(failed)
		if left <= 0 {
			return err
		}
		g.abandon(ctx)
		if g.opts.OnRetry != nil {
			g.opts.OnRetry(err)
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(min(delay, left)):
		}
		delay = min(2*delay, maxRetryDelay)
	}
}

// abandon replaces the session and releases the old one in the background.
func (g *generation) abandon(ctx context.Context) {
	old := g.session
	g.session, g.cached = executor.NewSession(), 0
	g.releases.Go(func() {
		// A stage that just failed may well fail here too. That must not turn a
		// generation that recovered into an error.
		_ = g.p.release(ctx, old)
	})
}

// close releases the session and waits for the abandoned ones.
func (g *generation) close(ctx context.Context) error {
	err := g.p.release(ctx, g.session)
	g.releases.Wait()
	return err
}
