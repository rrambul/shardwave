package node

import (
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/rrambul/shardwave/internal/executor"
	"github.com/rrambul/shardwave/internal/peer"
	"github.com/rrambul/shardwave/internal/protocol"
	"github.com/rrambul/shardwave/internal/transport"
)

const (
	maxRunning   = 64
	maxRejecting = 64
	// maxSessions is what a worker keeps caches for (MAX_SESSIONS in stages.py):
	// with more, a new session would evict one that is still generating. It also
	// bounds the releases in progress, one per session.
	maxSessions    = 64
	releaseTimeout = 5 * time.Second
)

var (
	// These two pass, so the caller may try again or go to another node.
	errBusy     = fmt.Errorf("%w: too many requests in progress", executor.ErrStageDown)
	errSessions = fmt.Errorf("%w: too many open sessions", executor.ErrStageDown)
	errNotOwner = errors.New("node: session belongs to another peer")
)

// execution is a request from a peer that has not been answered yet.
type execution struct {
	peer   peer.ID
	cancel context.CancelFunc
}

// session orders the operations on one session of a peer: each waits for the
// one before it.
type session struct {
	owner    peer.ID
	last     chan struct{} // closed when the newest operation is done
	released bool          // the newest operation is a release
}

func (n *Node) handleExecute(ctx context.Context, from peer.ID, m *protocol.Execute) {
	execCtx, cancel := context.WithCancel(ctx)
	e := &execution{peer: from, cancel: cancel}
	prev, done, err := n.admit(e, m.Session)
	if err != nil {
		cancel()
		n.reject(ctx, from, m.ID, err)
		return
	}
	n.wg.Go(func() {
		defer cancel()
		defer n.finish(e, done)
		// Not a select on ctx: leaving early would let the next operation
		// overlap prev, and whatever cancels this one cancels prev too.
		<-prev
		resp, err := n.cfg.Local.Execute(execCtx, executor.RequestFrom(m))
		n.answer(execCtx, from, m, resp, err)
	})
}

func (n *Node) admit(e *execution, id executor.Session) (prev, done chan struct{}, err error) {
	if n.cfg.Local == nil {
		return nil, nil, executor.ErrUnknownStage
	}
	n.mu.Lock()
	defer n.mu.Unlock()
	if len(n.running) >= maxRunning {
		return nil, nil, errBusy
	}
	s, ok := n.sessions[id]
	switch {
	case ok && s.owner != e.peer:
		return nil, nil, errNotOwner
	case !ok && len(n.sessions) >= maxSessions:
		return nil, nil, errSessions
	case !ok:
		s = &session{owner: e.peer, last: make(chan struct{})}
		close(s.last)
		n.sessions[id] = s
	}
	n.running[e] = struct{}{}
	prev, done = s.last, make(chan struct{})
	s.last, s.released = done, false
	return prev, done, nil
}

func (n *Node) finish(e *execution, done chan struct{}) {
	n.mu.Lock()
	delete(n.running, e)
	n.mu.Unlock()
	close(done)
}

func (n *Node) answer(ctx context.Context, to peer.ID, m *protocol.Execute, resp executor.Response, err error) {
	if err == nil {
		err = n.send(ctx, to, protocol.MsgResult, resp.Message(m.ID))
		if err == nil {
			return
		}
	}
	// A result that cannot be sent, such as one that is too large, must not
	// leave the peer waiting.
	if !errors.Is(err, transport.ErrNotConnected) {
		err = n.send(ctx, to, protocol.MsgError, executor.ErrorMessage(m.ID, err))
	}
	if err != nil {
		n.log.Warn("request not answered", "peer", to.Short(), "stage", m.Stage, "err", err)
	}
}

// reject refuses a request without blocking the receive loop on the send.
func (n *Node) reject(ctx context.Context, to peer.ID, id uint64, reason error) {
	select {
	case n.rejecting <- struct{}{}:
	default:
		n.log.Warn("request dropped", "peer", to.Short(), "err", reason)
		return
	}
	n.wg.Go(func() {
		defer func() { <-n.rejecting }()
		if err := n.send(ctx, to, protocol.MsgError, executor.ErrorMessage(id, reason)); err != nil {
			n.log.Warn("request not answered", "peer", to.Short(), "err", err)
		}
	})
}

func (n *Node) handleRelease(ctx context.Context, from peer.ID, id executor.Session) error {
	n.mu.Lock()
	defer n.mu.Unlock()
	s, ok := n.sessions[id]
	if !ok {
		return nil
	}
	if s.owner != from {
		return fmt.Errorf("release: %w", errNotOwner)
	}
	n.releaseLocked(ctx, id, s)
	return nil
}

// releaseLocked frees the session once the operations before it are done. ctx
// is that of Run.
func (n *Node) releaseLocked(ctx context.Context, id executor.Session, s *session) {
	if s.released {
		return
	}
	prev, done := s.last, make(chan struct{})
	s.last, s.released = done, true
	n.wg.Go(func() {
		defer close(done)
		<-prev
		// An executor can be busy for long, and a release that gives up leaks
		// the cache. Only a shutdown is in a hurry.
		ctx, cancel := withGrace(ctx, releaseTimeout)
		defer cancel()
		if err := n.cfg.Local.Release(ctx, id); err != nil {
			n.log.Warn("session not released", "peer", s.owner.Short(), "err", err)
		}
		n.mu.Lock()
		defer n.mu.Unlock()
		if s.last == done {
			delete(n.sessions, id)
		}
	})
}

// withGrace returns a context that is cancelled d after ctx is.
func withGrace(ctx context.Context, d time.Duration) (context.Context, context.CancelFunc) {
	graced, cancel := context.WithCancel(context.WithoutCancel(ctx))
	stop := context.AfterFunc(ctx, func() {
		timer := time.NewTimer(d)
		defer timer.Stop()
		select {
		case <-timer.C:
			cancel()
		case <-graced.Done():
		}
	})
	return graced, func() {
		stop()
		cancel()
	}
}

// dropGuestLocked cancels what the peer is running here and releases the
// sessions it opened.
func (n *Node) dropGuestLocked(ctx context.Context, id peer.ID) {
	for e := range n.running {
		if e.peer == id {
			e.cancel()
		}
	}
	for sid, s := range n.sessions {
		if s.owner == id {
			n.releaseLocked(ctx, sid, s)
		}
	}
}
