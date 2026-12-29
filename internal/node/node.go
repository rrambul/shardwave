// Package node composes discovery, transport and executor into a running
// peer: it keeps the peer table, runs stages for other nodes, and presents
// the stages of other nodes as executors.
package node

import (
	"bytes"
	"cmp"
	"context"
	"crypto/rand"
	"encoding"
	"encoding/binary"
	"errors"
	"fmt"
	"log/slog"
	"slices"
	"sync"
	"time"

	"github.com/rrambul/shardwave/internal/executor"
	"github.com/rrambul/shardwave/internal/peer"
	"github.com/rrambul/shardwave/internal/protocol"
	"github.com/rrambul/shardwave/internal/transport"
)

// Config is what a Node is made of. Discovery, Local and Logger are optional.
// The node asks every Discovery again and again, and keeps dialling a peer that
// is not connected for as long as one of them finds it.
// To accept peers, call Listen on the transport before Run.
type Config struct {
	ID        peer.ID
	Transport transport.Transport
	Discovery []transport.Discovery
	Local     executor.Executor // nil if this node serves no stages
	Logger    *slog.Logger
}

// Peer is a row of the peer table.
type Peer struct {
	ID        peer.ID
	Connected bool
	Since     time.Time // of the last change of Connected
}

// Node is one member of the mesh.
type Node struct {
	cfg  Config
	log  *slog.Logger
	wg   sync.WaitGroup
	done chan struct{} // closed when Run starts to shut down

	rejecting chan struct{}      // semaphore for refusals being sent
	catchUp   chan chan struct{} // closed by the loop once it handled the events so far
	conns     map[peer.ID]uint64 // number of the live connection; only for the loop

	mu       sync.Mutex
	started  bool
	peers    map[peer.ID]Peer
	changed  chan struct{}                 // closed and replaced when peers changes
	seen     map[string]peer.ID            // who answered last at an address
	dials    map[string]*dial              // in progress, by address
	keeping  map[string]context.CancelFunc // ends the keepConnected of an address
	nextID   uint64
	pending  map[uint64]call
	running  map[*execution]struct{}
	sessions map[executor.Session]*session
}

// New returns a node that is idle until Run.
func New(cfg Config) *Node {
	log := cfg.Logger
	if log == nil {
		log = slog.New(slog.DiscardHandler)
	}
	// A random start keeps a late answer to an earlier process with this key
	// from matching a request of this one.
	var firstID [8]byte
	_, _ = rand.Read(firstID[:]) // never fails: crypto/rand aborts the program instead
	return &Node{
		cfg:       cfg,
		nextID:    binary.BigEndian.Uint64(firstID[:]),
		log:       log.With("node", cfg.ID.Short()),
		done:      make(chan struct{}),
		rejecting: make(chan struct{}, maxRejecting),
		catchUp:   make(chan chan struct{}),
		conns:     make(map[peer.ID]uint64),
		peers:     make(map[peer.ID]Peer),
		changed:   make(chan struct{}),
		seen:      make(map[string]peer.ID),
		dials:     make(map[string]*dial),
		keeping:   make(map[string]context.CancelFunc),
		pending:   make(map[uint64]call),
		running:   make(map[*execution]struct{}),
		sessions:  make(map[executor.Session]*session),
	}
}

// Run serves until ctx is cancelled, which is not an error, or the transport
// fails. It closes the transport and returns once every goroutine it started
// has exited. A node runs once.
func (n *Node) Run(ctx context.Context) error {
	n.mu.Lock()
	started := n.started
	n.started = true
	n.mu.Unlock()
	if started {
		return errors.New("node: Run called twice")
	}

	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	err := n.serve(ctx)
	if ctx.Err() != nil {
		err = nil // we were asked to stop
	}
	cancel()
	return errors.Join(err, n.shutdown(ctx))
}

// Peers returns a snapshot of the peer table, ordered by ID.
func (n *Node) Peers() []Peer {
	n.mu.Lock()
	defer n.mu.Unlock()
	peers := make([]Peer, 0, len(n.peers))
	for _, p := range n.peers {
		peers = append(peers, p)
	}
	slices.SortFunc(peers, func(a, b Peer) int { return cmp.Compare(a.ID.String(), b.ID.String()) })
	return peers
}

// Connect dials addr. It needs Run to be running, and returns once the node has
// handled the events up to the new connection. An existing one is kept, even if
// it is dead and that has not been noticed yet.
func (n *Node) Connect(ctx context.Context, addr string) (peer.ID, error) {
	id, err := n.cfg.Transport.Connect(ctx, addr)
	if err != nil {
		return peer.ID{}, fmt.Errorf("node: connect to %s: %w", addr, err)
	}
	caughtUp := make(chan struct{})
	select {
	case n.catchUp <- caughtUp:
		<-caughtUp
		n.sawPeer(addr, id)
		return id, nil
	case <-ctx.Done():
		return peer.ID{}, fmt.Errorf("node: connect to %s: %w", addr, ctx.Err())
	case <-n.done:
		return peer.ID{}, fmt.Errorf("node: connect to %s: %w", addr, transport.ErrClosed)
	}
}

// serve returns after the receive loop has exited.
func (n *Node) serve(ctx context.Context) error {
	if len(n.cfg.Discovery) > 0 {
		n.wg.Go(func() { n.discover(ctx) })
	}

	messages := make(chan transport.Message)
	received := make(chan error, 1)
	n.wg.Go(func() { received <- n.receive(ctx, messages) })

	events := n.cfg.Transport.Events()
	for {
		select {
		case ev, ok := <-events:
			if !ok {
				events = nil
				continue
			}
			n.handleEvent(ctx, ev)
		case m := <-messages:
			// The end of a peer's old connection must not cancel what it asks
			// for on a new one, so the events that came first go first.
			n.handleReady(ctx, events)
			if n.conns[m.From] != m.Conn {
				// Its connection has ended: nobody waits for an answer, and
				// nothing would release a session that it opens.
				continue
			}
			if err := n.dispatch(ctx, m.From, m.Payload); err != nil {
				n.log.Warn("message dropped", "peer", m.From.Short(), "err", err)
			}
		case caughtUp := <-n.catchUp:
			n.handleReady(ctx, events)
			close(caughtUp)
		case err := <-received: // also how a cancelled ctx gets here
			return fmt.Errorf("node: receive: %w", err)
		}
	}
}

// handleReady handles the events that can be had without waiting.
func (n *Node) handleReady(ctx context.Context, events <-chan transport.PeerEvent) {
	for {
		select {
		case ev, ok := <-events:
			if !ok {
				return
			}
			n.handleEvent(ctx, ev)
		default:
			return
		}
	}
}

func (n *Node) shutdown(ctx context.Context) error {
	close(n.done)
	n.mu.Lock()
	for id, s := range n.sessions {
		n.releaseLocked(ctx, id, s)
	}
	n.mu.Unlock()
	n.wg.Wait()

	closed := make(chan error, 1)
	go func() { closed <- n.cfg.Transport.Close() }()
	// Close may wait for its last events to be taken.
	events := n.cfg.Transport.Events()
	for {
		select {
		case _, ok := <-events:
			if !ok {
				events = nil
			}
		case err := <-closed:
			n.disconnectAll()
			if err != nil {
				return fmt.Errorf("node: close transport: %w", err)
			}
			return nil
		}
	}
}

func (n *Node) handleEvent(ctx context.Context, ev transport.PeerEvent) {
	n.mu.Lock()
	defer n.mu.Unlock()
	switch ev.Type {
	case transport.Connected:
		n.conns[ev.Peer] = ev.Conn
		n.peers[ev.Peer] = Peer{ID: ev.Peer, Connected: true, Since: time.Now()}
		n.log.Info("peer connected", "peer", ev.Peer.Short())
	case transport.Disconnected:
		delete(n.conns, ev.Peer)
		n.peers[ev.Peer] = Peer{ID: ev.Peer, Since: time.Now()}
		n.log.Info("peer disconnected", "peer", ev.Peer.Short(), "err", ev.Err)
		n.failPendingLocked(ev.Peer)
		n.dropGuestLocked(ctx, ev.Peer)
	}
	close(n.changed)
	n.changed = make(chan struct{})
}

func (n *Node) disconnectAll() {
	n.mu.Lock()
	defer n.mu.Unlock()
	for id, p := range n.peers {
		if p.Connected {
			n.peers[id] = Peer{ID: id, Since: time.Now()}
		}
	}
}

// receive returns the error that ended it, never nil.
func (n *Node) receive(ctx context.Context, messages chan<- transport.Message) error {
	for {
		m, err := n.cfg.Transport.Recv(ctx)
		if err != nil {
			return err
		}
		select {
		case messages <- m:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
}

// dispatch must not block: it runs on the only loop.
func (n *Node) dispatch(ctx context.Context, from peer.ID, payload []byte) error {
	r := bytes.NewReader(payload)
	f, err := protocol.ReadFrame(r)
	if err != nil {
		return err
	}
	if r.Len() > 0 {
		return fmt.Errorf("%w: %d bytes after the frame", protocol.ErrMalformed, r.Len())
	}

	switch f.Type {
	case protocol.MsgExecute:
		var m protocol.Execute
		if err := m.UnmarshalBinary(f.Payload); err != nil {
			if m.ID != 0 { // else the peer would wait for its time limit
				n.reject(ctx, from, m.ID, err)
			}
			return err
		}
		n.handleExecute(ctx, from, &m)
		return nil
	case protocol.MsgRelease:
		var m protocol.Release
		if err := m.UnmarshalBinary(f.Payload); err != nil {
			return err
		}
		return n.handleRelease(ctx, from, m.Session)
	case protocol.MsgResult:
		var m protocol.Result
		if err := m.UnmarshalBinary(f.Payload); err != nil {
			return err
		}
		return n.settle(from, m.ID, outcome{resp: executor.ResponseFrom(&m)})
	case protocol.MsgError:
		var m protocol.Error
		if err := m.UnmarshalBinary(f.Payload); err != nil {
			return err
		}
		return n.settle(from, m.ID, outcome{err: executor.ErrorFrom(&m)})
	default:
		return fmt.Errorf("unexpected %s message", f.Type)
	}
}

func (n *Node) send(ctx context.Context, to peer.ID, t protocol.MsgType, m encoding.BinaryMarshaler) error {
	payload, err := m.MarshalBinary()
	if err != nil {
		return err
	}
	var buf bytes.Buffer
	if err := protocol.WriteFrame(&buf, protocol.Frame{Type: t, Payload: payload}); err != nil {
		return err
	}
	return n.cfg.Transport.Send(ctx, to, buf.Bytes())
}
