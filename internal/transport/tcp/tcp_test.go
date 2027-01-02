package tcp

import (
	"bytes"
	"context"
	"encoding"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"net"
	"runtime"
	"slices"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/rrambul/shardwave/internal/peer"
	"github.com/rrambul/shardwave/internal/protocol"
	"github.com/rrambul/shardwave/internal/transport"
)

// patience bounds waits for things that must happen. Reaching it is a failure.
const patience = 20 * time.Second

func waitCtx(t *testing.T) context.Context {
	t.Helper()
	ctx, cancel := context.WithTimeout(t.Context(), patience)
	t.Cleanup(cancel)
	return ctx
}

// newPair returns two identities, the one with the lower ID first.
func newPair(t *testing.T) (lower, higher *peer.Identity) {
	t.Helper()
	ids := make([]*peer.Identity, 2)
	for i := range ids {
		id, err := peer.Generate()
		if err != nil {
			t.Fatalf("Generate: %v", err)
		}
		ids[i] = id
	}
	slices.SortFunc(ids, func(a, b *peer.Identity) int {
		return strings.Compare(a.ID().String(), b.ID().String())
	})
	return ids[0], ids[1]
}

// start returns a listening transport and its address.
func start(t *testing.T, id *peer.Identity, opts Options) (transport.Transport, string) {
	t.Helper()
	tr := New(id, opts)
	t.Cleanup(func() { shut(t, tr) })
	if err := tr.Listen(t.Context(), "127.0.0.1:0"); err != nil {
		t.Fatalf("Listen: %v", err)
	}
	return tr, tr.Addr().String()
}

func shut(t *testing.T, tr transport.Transport) {
	t.Helper()
	if err := tr.Close(); err != nil {
		t.Errorf("Close: %v", err)
	}
}

func connect(t *testing.T, tr transport.Transport, addr string, want peer.ID) {
	t.Helper()
	got, err := tr.Connect(waitCtx(t), addr)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	if got != want {
		t.Fatalf("Connect = %s, want %s", got.Short(), want.Short())
	}
}

func wantEvent(t *testing.T, tr transport.Transport, typ transport.EventType, id peer.ID) transport.PeerEvent {
	t.Helper()
	select {
	case e, ok := <-tr.Events():
		if !ok || e.Type != typ || e.Peer != id {
			t.Fatalf("event = %+v (open %v), want type %d from %s", e, ok, typ, id.Short())
		}
		return e
	case <-time.After(patience):
		t.Fatalf("no event, want type %d from %s", typ, id.Short())
	}
	return transport.PeerEvent{}
}

func send(t *testing.T, tr transport.Transport, to peer.ID, payload []byte) {
	t.Helper()
	if err := tr.Send(waitCtx(t), to, payload); err != nil {
		t.Fatalf("Send of %d bytes: %v", len(payload), err)
	}
}

func recv(t *testing.T, tr transport.Transport) (peer.ID, []byte) {
	t.Helper()
	m, err := tr.Recv(waitCtx(t))
	if err != nil {
		t.Fatalf("Recv: %v", err)
	}
	return m.From, m.Payload
}

// linked returns two connected transports whose Connected events are read.
func linked(t *testing.T, opts Options) (a, b transport.Transport, idA, idB peer.ID) {
	t.Helper()
	lower, higher := newPair(t)
	a, _ = start(t, lower, opts)
	b, addr := start(t, higher, opts)
	connect(t, a, addr, higher.ID())
	wantEvent(t, a, transport.Connected, higher.ID())
	wantEvent(t, b, transport.Connected, lower.ID())
	return a, b, lower.ID(), higher.ID()
}

// rawPeer speaks the wire protocol by hand, so that tests can misbehave.
type rawPeer struct {
	id      *peer.Identity
	version uint8
	forge   bool // sign the wrong bytes
}

func rawWrite(nc net.Conn, typ protocol.MsgType, m encoding.BinaryMarshaler) error {
	payload, err := m.MarshalBinary()
	if err != nil {
		return err
	}
	return protocol.WriteFrame(nc, protocol.Frame{Type: typ, Payload: payload})
}

func rawRead(nc net.Conn, m encoding.BinaryUnmarshaler) error {
	f, err := protocol.ReadFrame(nc)
	if err != nil {
		return err
	}
	return m.UnmarshalBinary(f.Payload)
}

// handshake runs the peer's side, including the first ping, which accepts the
// connection when this side has the lower ID.
func (p rawPeer) handshake(nc net.Conn) error {
	hello := protocol.Hello{Version: p.version}
	copy(hello.PublicKey[:], p.id.PublicKey())
	var theirs protocol.Hello
	digest := func() []byte {
		if p.forge {
			return []byte("something else")
		}
		return protocol.HandshakeDigest(&hello, &theirs)
	}
	var ack protocol.HelloAck
	if err := errors.Join(rawWrite(nc, protocol.MsgHello, &hello), rawRead(nc, &theirs)); err != nil {
		return err
	}
	copy(ack.Signature[:], p.id.Sign(digest()))
	return errors.Join(
		rawWrite(nc, protocol.MsgHelloAck, &ack),
		rawRead(nc, &ack),
		rawWrite(nc, protocol.MsgPing, &protocol.Ping{}),
	)
}

func rawDial(t *testing.T, addr string) net.Conn {
	t.Helper()
	var d net.Dialer
	nc, err := d.DialContext(t.Context(), "tcp", addr)
	if err != nil {
		t.Fatalf("dial: %v", err)
	}
	t.Cleanup(func() { abandon(nc) })
	if err := nc.SetDeadline(time.Now().Add(patience)); err != nil {
		t.Fatalf("SetDeadline: %v", err)
	}
	return nc
}

// rawListen serves each connection with handle and waits for it at cleanup.
func rawListen(t *testing.T, handle func(net.Conn)) string {
	t.Helper()
	var lc net.ListenConfig
	ln, err := lc.Listen(t.Context(), "tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	var wg sync.WaitGroup
	wg.Go(func() {
		for {
			nc, err := ln.Accept()
			if err != nil {
				return
			}
			wg.Go(func() {
				defer abandon(nc)
				_ = nc.SetDeadline(time.Now().Add(patience)) // a failure shows up in handle
				handle(nc)
			})
		}
	})
	t.Cleanup(func() {
		abandon(ln)
		wg.Wait()
	})
	return ln.Addr().String()
}

func TestRoundTrip(t *testing.T) {
	a, b, idA, idB := linked(t, Options{})
	large := make([]byte, protocol.MaxPayloadSize)
	for i := range large {
		large[i] = byte(i * 7 >> 3)
	}
	tests := []struct {
		name    string
		payload []byte
	}{
		{"empty", nil},
		{"small", []byte("hello")},
		{"largest", large},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			for _, dir := range []struct {
				from, to     transport.Transport
				fromID, toID peer.ID
			}{{a, b, idA, idB}, {b, a, idB, idA}} {
				send(t, dir.from, dir.toID, tt.payload)
				from, got := recv(t, dir.to)
				if from != dir.fromID {
					t.Errorf("Recv from = %s, want %s", from.Short(), dir.fromID.Short())
				}
				if !bytes.Equal(got, tt.payload) {
					t.Errorf("Recv returned %d bytes that differ from the %d sent", len(got), len(tt.payload))
				}
			}
		})
	}
}

func TestSendErrors(t *testing.T) {
	a, b, idA, idB := linked(t, Options{})

	if err := a.Send(t.Context(), idA, nil); !errors.Is(err, transport.ErrNotConnected) {
		t.Errorf("Send to an unknown peer = %v, want ErrNotConnected", err)
	}
	tooLarge := make([]byte, protocol.MaxPayloadSize+1)
	if err := a.Send(t.Context(), idB, tooLarge); !errors.Is(err, protocol.ErrPayloadTooLarge) {
		t.Errorf("Send of an oversized payload = %v, want ErrPayloadTooLarge", err)
	}
	cancelled, cancel := context.WithCancel(t.Context())
	cancel()
	if err := a.Send(cancelled, idB, []byte("no")); !errors.Is(err, context.Canceled) {
		t.Errorf("Send with a cancelled ctx = %v, want Canceled", err)
	}
	if _, err := b.Recv(cancelled); !errors.Is(err, context.Canceled) {
		t.Errorf("Recv with a cancelled ctx = %v, want Canceled", err)
	}

	send(t, a, idB, []byte("still usable"))
	if _, got := recv(t, b); string(got) != "still usable" {
		t.Errorf("Recv = %q, want the message sent after the failures", got)
	}
}

func TestConcurrentSend(t *testing.T) {
	a, b, _, idB := linked(t, Options{PingInterval: time.Millisecond, MissedPings: 10_000})
	const senders, each = 8, 40

	var wg sync.WaitGroup
	for s := range byte(senders) {
		wg.Go(func() {
			for i := range each {
				// Every payload is one repeated byte, so a mixed one shows.
				payload := bytes.Repeat([]byte{s}, 1+(i*7919)%50_000)
				if err := a.Send(t.Context(), idB, payload); err != nil {
					t.Errorf("Send: %v", err)
				}
			}
		})
	}
	next := make([]int, senders)
	for range senders * each {
		_, got := recv(t, b)
		s := int(got[0])
		if want := bytes.Repeat(got[:1], 1+(next[s]*7919)%50_000); !bytes.Equal(got, want) {
			t.Fatalf("sender %d, message %d: %d bytes, mixed or out of order", s, next[s], len(got))
		}
		next[s]++
	}
	wg.Wait()
}

func TestConnectRejects(t *testing.T) {
	self, other := newPair(t)
	tests := []struct {
		name   string
		server func(net.Conn)
		want   error
	}{
		{"wrong version", func(nc net.Conn) {
			_ = rawPeer{id: other, version: protocol.Version + 1}.handshake(nc)
		}, errVersion},
		{"bad signature", func(nc net.Conn) {
			_ = rawPeer{id: other, version: protocol.Version, forge: true}.handshake(nc)
		}, errBadSignature},
		{"our identity", func(nc net.Conn) {
			_ = rawPeer{id: self, version: protocol.Version}.handshake(nc)
		}, errSelf},
		{"reflection", func(nc net.Conn) { _, _ = io.Copy(nc, nc) }, errSelf},
		{"hangs up", func(net.Conn) {}, nil},
		{"huge frame", func(nc net.Conn) {
			_, _ = nc.Write([]byte{0x00, 0xFF, 0xFF, 0xFF, byte(protocol.MsgHello)})
			_, _ = io.Copy(io.Discard, nc)
		}, protocol.ErrPayloadTooLarge},
		{"unknown frame type", func(nc net.Conn) {
			_, _ = nc.Write([]byte{0, 0, 0, 0, 0xEE})
			_, _ = io.Copy(io.Discard, nc)
		}, protocol.ErrUnknownType},
		{"short Hello", func(nc net.Conn) {
			_ = protocol.WriteFrame(nc, protocol.Frame{Type: protocol.MsgHello, Payload: []byte{1}})
			_, _ = io.Copy(io.Discard, nc)
		}, protocol.ErrBadLength},
		{"data before the handshake", func(nc net.Conn) {
			_ = protocol.WriteFrame(nc, protocol.Frame{Type: protocol.MsgData})
			_, _ = io.Copy(io.Discard, nc)
		}, nil},
		{"Hello twice", func(nc net.Conn) {
			hello := protocol.Hello{Version: protocol.Version}
			copy(hello.PublicKey[:], other.PublicKey())
			_ = errors.Join(rawWrite(nc, protocol.MsgHello, &hello), rawWrite(nc, protocol.MsgHello, &hello))
			_, _ = io.Copy(io.Discard, nc)
		}, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tr, _ := start(t, self, Options{})
			_, err := tr.Connect(waitCtx(t), rawListen(t, tt.server))
			if err == nil || (tt.want != nil && !errors.Is(err, tt.want)) {
				t.Errorf("Connect = %v, want %v", err, tt.want)
			}
			shut(t, tr)
			if e, ok := <-tr.Events(); ok {
				t.Errorf("event %+v for a peer that never authenticated", e)
			}
		})
	}
}

// A stranger that both nodes can reach asks b to sign what a wants to see.
func TestSignatureForAnotherPeerIsRejected(t *testing.T) {
	low, high := newPair(t)
	stranger, _ := newPair(t)
	for name, ids := range map[string][2]*peer.Identity{"lower dials": {low, high}, "higher dials": {high, low}} {
		t.Run(name, func(t *testing.T) {
			a, _ := start(t, ids[0], Options{})
			_, addrB := start(t, ids[1], Options{})
			toB := rawDial(t, addrB)
			addr := rawListen(t, func(toA net.Conn) {
				var helloA, helloB protocol.Hello
				var ackB protocol.HelloAck
				err := rawRead(toA, &helloA)
				ours := protocol.Hello{Version: protocol.Version, Nonce: helloA.Nonce}
				copy(ours.PublicKey[:], stranger.PublicKey())
				err = errors.Join(err,
					rawWrite(toB, protocol.MsgHello, &ours), rawRead(toB, &helloB), rawRead(toB, &ackB),
					rawWrite(toA, protocol.MsgHello, &helloB), rawWrite(toA, protocol.MsgHelloAck, &ackB),
					rawWrite(toA, protocol.MsgPing, &protocol.Ping{}))
				if err != nil {
					t.Errorf("relay: %v", err)
				}
				_, _ = io.Copy(io.Discard, toA) // until a hangs up
			})
			if _, err := a.Connect(waitCtx(t), addr); !errors.Is(err, errBadSignature) {
				t.Errorf("Connect = %v, want %v", err, errBadSignature)
			}
		})
	}
}

func TestInboundRejects(t *testing.T) {
	self, other := newPair(t)
	tests := []struct {
		name string
		peer rawPeer
	}{
		{"wrong version", rawPeer{id: other, version: protocol.Version + 1}},
		{"bad signature", rawPeer{id: other, version: protocol.Version, forge: true}},
		{"our identity", rawPeer{id: self, version: protocol.Version}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tr, addr := start(t, self, Options{})
			nc := rawDial(t, addr)
			_ = tt.peer.handshake(nc) // fails or not depending on when tr hangs up
			if _, err := io.Copy(io.Discard, nc); isTimeout(err) {
				t.Error("connection was left open")
			}
			shut(t, tr)
			if e, ok := <-tr.Events(); ok {
				t.Errorf("event %+v for a peer that never authenticated", e)
			}
		})
	}
}

func isTimeout(err error) bool {
	var ne net.Error
	return errors.As(err, &ne) && ne.Timeout()
}

func TestConnectToSelf(t *testing.T) {
	id, _ := newPair(t)
	tr, addr := start(t, id, Options{})
	if _, err := tr.Connect(waitCtx(t), addr); err == nil {
		t.Error("Connect to our own address succeeded")
	}
}

func TestConnectFailures(t *testing.T) {
	id, _ := newPair(t)
	// Accepts and never says a word.
	mute := rawListen(t, func(nc net.Conn) { _, _ = io.Copy(io.Discard, nc) })

	t.Run("nobody listening", func(t *testing.T) {
		var lc net.ListenConfig
		ln, err := lc.Listen(t.Context(), "tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatalf("listen: %v", err)
		}
		abandon(ln)
		tr, _ := start(t, id, Options{})
		if _, err := tr.Connect(waitCtx(t), ln.Addr().String()); err == nil {
			t.Error("Connect to a closed port succeeded")
		}
	})
	t.Run("handshake timeout", func(t *testing.T) {
		tr, _ := start(t, id, Options{HandshakeTimeout: 20 * time.Millisecond})
		if _, err := tr.Connect(waitCtx(t), mute); !errors.Is(err, context.DeadlineExceeded) {
			t.Errorf("Connect = %v, want DeadlineExceeded", err)
		}
	})
	t.Run("ctx cancelled before", func(t *testing.T) {
		tr, _ := start(t, id, Options{})
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		if _, err := tr.Connect(ctx, mute); !errors.Is(err, context.Canceled) {
			t.Errorf("Connect = %v, want Canceled", err)
		}
	})
	t.Run("ctx cancelled during the handshake", func(t *testing.T) {
		tr, _ := start(t, id, Options{})
		ctx, cancel := context.WithCancel(t.Context())
		addr := rawListen(t, func(nc net.Conn) {
			var hello protocol.Hello
			_ = rawRead(nc, &hello)
			cancel()
			_, _ = io.Copy(io.Discard, nc)
		})
		if _, err := tr.Connect(ctx, addr); !errors.Is(err, context.Canceled) {
			t.Errorf("Connect = %v, want Canceled", err)
		}
	})
}

func TestConnectTwice(t *testing.T) {
	for _, dialler := range []string{"lower", "higher"} {
		t.Run(dialler, func(t *testing.T) {
			dials, listens := newPair(t)
			if dialler == "higher" {
				dials, listens = listens, dials
			}
			a, _ := start(t, dials, Options{})
			b, addr := start(t, listens, Options{})
			for range 3 {
				connect(t, a, addr, listens.ID())
			}
			send(t, a, listens.ID(), []byte("one connection"))
			recv(t, b)
			shut(t, a)
			wantHistory(t, a, listens.ID())
			wantEvent(t, b, transport.Connected, dials.ID())
			wantEvent(t, b, transport.Disconnected, dials.ID())
			shut(t, b)
			if e, ok := <-b.Events(); ok {
				t.Errorf("extra event %+v", e)
			}
		})
	}
}

// wantHistory checks that a closed transport saw id come and go exactly once.
func wantHistory(t *testing.T, tr transport.Transport, id peer.ID) {
	t.Helper()
	var got []transport.EventType
	for e := range tr.Events() {
		if e.Peer != id {
			t.Errorf("event for %s, want only %s", e.Peer.Short(), id.Short())
		}
		got = append(got, e.Type)
	}
	if want := []transport.EventType{transport.Connected, transport.Disconnected}; !slices.Equal(got, want) {
		t.Errorf("events = %v, want %v", got, want)
	}
}

func TestSimultaneousDial(t *testing.T) {
	for i := range 60 {
		lower, higher := newPair(t)
		a, addrA := start(t, lower, Options{})
		b, addrB := start(t, higher, Options{})

		var wg sync.WaitGroup
		begin := make(chan struct{})
		dial := func(tr transport.Transport, addr string, want peer.ID) {
			wg.Go(func() {
				<-begin
				if got, err := tr.Connect(waitCtx(t), addr); err != nil || got != want {
					t.Errorf("round %d: Connect = %s, %v, want %s", i, got.Short(), err, want.Short())
				}
			})
		}
		for range 2 { // two dials each way, for more interleavings
			dial(a, addrB, higher.ID())
			dial(b, addrA, lower.ID())
		}
		close(begin)
		wg.Wait()
		if t.Failed() {
			return
		}

		send(t, a, higher.ID(), []byte("a to b"))
		recv(t, b)
		send(t, b, lower.ID(), []byte("b to a"))
		recv(t, a)

		// If the sides had kept different connections, or replaced one, a
		// second pair of events would show up here.
		shut(t, a)
		wantHistory(t, a, higher.ID())
		wantEvent(t, b, transport.Connected, lower.ID())
		wantEvent(t, b, transport.Disconnected, lower.ID())
		shut(t, b)
		if e, ok := <-b.Events(); ok {
			t.Fatalf("round %d: extra event %+v", i, e)
		}
	}
}

func TestSilentPeerIsDead(t *testing.T) {
	const interval, missed = 20 * time.Millisecond, 5
	self, other := newPair(t)
	tr, addr := start(t, self, Options{PingInterval: interval, MissedPings: missed})
	nc := rawDial(t, addr)
	if err := (rawPeer{id: other, version: protocol.Version}).handshake(nc); err != nil {
		t.Fatalf("handshake: %v", err)
	}
	wantEvent(t, tr, transport.Connected, other.ID())
	began := time.Now()
	e := wantEvent(t, tr, transport.Disconnected, other.ID())
	if !isTimeout(e.Err) {
		t.Errorf("Disconnected.Err = %v, want a timeout", e.Err)
	}
	// The upper bound leaves room for a busy machine; the default would take 6s.
	if took := time.Since(began); took < interval || took > 4*time.Second {
		t.Errorf("declared dead after %v, want about %v", took, missed*interval)
	}
	if err := tr.Send(t.Context(), other.ID(), nil); !errors.Is(err, transport.ErrNotConnected) {
		t.Errorf("Send = %v, want ErrNotConnected", err)
	}
}

func TestAnyFrameIsLife(t *testing.T) {
	const timeout = 800 * time.Millisecond
	self, other := newPair(t)
	tr, addr := start(t, self, Options{PingInterval: timeout / 2, MissedPings: 2})
	nc := rawDial(t, addr)
	if err := (rawPeer{id: other, version: protocol.Version}).handshake(nc); err != nil {
		t.Fatalf("handshake: %v", err)
	}
	wantEvent(t, tr, transport.Connected, other.ID())

	// Data only, never a pong, for well over the timeout.
	tick := time.NewTicker(timeout / 40)
	defer tick.Stop()
	for began := time.Now(); time.Since(began) < 3*timeout/2; <-tick.C {
		if err := protocol.WriteFrame(nc, protocol.Frame{Type: protocol.MsgData}); err != nil {
			t.Fatalf("WriteFrame: %v", err)
		}
		recv(t, tr)
	}
	select {
	case e := <-tr.Events():
		t.Errorf("event %+v while the peer was sending", e)
	default:
	}
}

func TestPingIsAnswered(t *testing.T) {
	self, other := newPair(t)
	_, addr := start(t, self, Options{})
	nc := rawDial(t, addr)
	if err := (rawPeer{id: other, version: protocol.Version}).handshake(nc); err != nil {
		t.Fatalf("handshake: %v", err)
	}
	var seqs []uint64
	for len(seqs) < 2 {
		f, err := protocol.ReadFrame(nc)
		if err != nil {
			t.Fatalf("ReadFrame: %v", err)
		}
		if f.Type != protocol.MsgPong {
			continue
		}
		seqs = append(seqs, binary.BigEndian.Uint64(f.Payload))
		if err := rawWrite(nc, protocol.MsgPing, &protocol.Ping{Seq: 42}); err != nil {
			t.Fatalf("write ping: %v", err)
		}
	}
	if want := []uint64{0, 42}; !slices.Equal(seqs, want) {
		t.Errorf("pong seqs = %v, want %v", seqs, want)
	}
}

func TestProtocolViolationDisconnects(t *testing.T) {
	tests := []struct {
		name  string
		bytes []byte
	}{
		{"unexpected type", []byte{0, 0, 0, 0, byte(protocol.MsgHello)}},
		{"unknown type", []byte{0, 0, 0, 0, 0xEE}},
		{"malformed ping", []byte{0, 0, 0, 1, byte(protocol.MsgPing), 9}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			self, other := newPair(t)
			tr, addr := start(t, self, Options{})
			nc := rawDial(t, addr)
			if err := (rawPeer{id: other, version: protocol.Version}).handshake(nc); err != nil {
				t.Fatalf("handshake: %v", err)
			}
			wantEvent(t, tr, transport.Connected, other.ID())
			if _, err := nc.Write(tt.bytes); err != nil {
				t.Fatalf("Write: %v", err)
			}
			if e := wantEvent(t, tr, transport.Disconnected, other.ID()); e.Err == nil {
				t.Error("Disconnected.Err = nil, want the violation")
			}
		})
	}
}

// A peer lost power: its connection looks alive to us, and it dials again.
func TestCrashedPeerRedials(t *testing.T) {
	for _, crashed := range []string{"lower", "higher"} {
		t.Run(crashed, func(t *testing.T) {
			survivor, victim := newPair(t)
			if crashed == "lower" {
				survivor, victim = victim, survivor
			}
			opts := Options{PingInterval: 50 * time.Millisecond, MissedPings: 10}
			tr, addr := start(t, survivor, opts)
			stale := rawDial(t, addr)
			if err := (rawPeer{id: victim, version: protocol.Version}).handshake(stale); err != nil {
				t.Fatalf("handshake: %v", err)
			}
			wantEvent(t, tr, transport.Connected, victim.ID())

			// Refused while the survivor still believes in the old connection.
			reborn, _ := start(t, victim, Options{PingInterval: opts.PingInterval, MissedPings: 100})
			connect(t, reborn, addr, survivor.ID())
			wantEvent(t, reborn, transport.Connected, survivor.ID())
			wantEvent(t, tr, transport.Disconnected, victim.ID())
			wantEvent(t, tr, transport.Connected, victim.ID())
			send(t, tr, victim.ID(), []byte("welcome back"))
			recv(t, reborn)
		})
	}
}

// A connection whose handshake ends late, after the peer has closed it, must
// not replace the one that the peer opened since.
func TestClosedConnectionReplacesNothing(t *testing.T) {
	lower, higher := newPair(t)
	tr, addr := start(t, higher, Options{})
	p := rawPeer{id: lower, version: protocol.Version}
	live, late := rawDial(t, addr), rawDial(t, addr)
	if err := p.handshake(live); err != nil {
		t.Fatalf("handshake: %v", err)
	}
	wantEvent(t, tr, transport.Connected, lower.ID())

	if err := errors.Join(p.handshake(late), late.(*net.TCPConn).CloseWrite()); err != nil {
		t.Fatalf("handshake: %v", err)
	}
	if _, err := io.Copy(io.Discard, late); isTimeout(err) { // until tr has dealt with it
		t.Fatal("the closed connection was kept")
	}
	select {
	case e := <-tr.Events():
		t.Errorf("event %+v, want the live connection to stay", e)
	default:
	}
	if err := protocol.WriteFrame(live, protocol.Frame{Type: protocol.MsgData, Payload: []byte("alive")}); err != nil {
		t.Fatalf("WriteFrame: %v", err)
	}
	recv(t, tr)
}

// Whoever takes a message can take the events before it without waiting, and
// can tell its connection from those before.
func TestEventsComeBeforeMessages(t *testing.T) {
	lower, higher := newPair(t)
	tr, addr := start(t, higher, Options{})
	p := rawPeer{id: lower, version: protocol.Version}
	const rounds = 40
	var last uint64 // number of the connection before
	for i := range rounds {
		nc := rawDial(t, addr) // each replaces the one before
		if err := p.handshake(nc); err != nil {
			t.Fatalf("handshake: %v", err)
		}
		if err := protocol.WriteFrame(nc, protocol.Frame{Type: protocol.MsgData}); err != nil {
			t.Fatalf("WriteFrame: %v", err)
		}
		m, err := tr.Recv(waitCtx(t))
		if err != nil {
			t.Fatalf("Recv: %v", err)
		}
		if got, want := len(tr.Events()), min(i, 1)+1; got != want {
			t.Fatalf("round %d: %d events ready with the message, want %d", i, got, want)
		}
		if i > 0 {
			if e := <-tr.Events(); e.Conn != last {
				t.Errorf("round %d: connection %d ended, want %d", i, e.Conn, last)
			}
		}
		if e := <-tr.Events(); e.Conn != m.Conn || e.Conn == last || e.Conn == 0 {
			t.Errorf("round %d: connection %d began and the message is from %d, want the same new one", i, e.Conn, m.Conn)
		}
		last = m.Conn
	}
}

func TestEventIsReadyWhenConnectReturns(t *testing.T) {
	hub, addr := start(t, lowest(t), Options{})
	for range 100 {
		tr := New(newHigher(t, hub), Options{})
		connect(t, tr, addr, transportID(hub))
		select {
		case <-tr.Events():
		default:
			t.Error("Connect returned before its Connected event was ready")
		}
		shut(t, tr)
		if t.Failed() {
			return
		}
	}
}

func TestConnectWaitsForUnreadEvents(t *testing.T) {
	hub, addr := start(t, lowest(t), Options{})
	full := func() *Transport {
		tr := New(newHigher(t, hub), Options{})
		t.Cleanup(func() { shut(t, tr) })
		for range eventsSize {
			tr.events <- transport.PeerEvent{}
		}
		return tr
	}
	ctx, cancel := context.WithTimeout(t.Context(), 100*time.Millisecond)
	defer cancel()
	if _, err := full().Connect(ctx, addr); !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("Connect with a full event channel = %v, want DeadlineExceeded", err)
	}

	tr := full()
	result := make(chan error, 1)
	go func() {
		_, err := tr.Connect(waitCtx(t), addr)
		result <- err
	}()
	if ok, err := tr.awaitPeer(waitCtx(t), transportID(hub), patience); !ok {
		t.Fatalf("not connected: %v", err)
	}
	shut(t, tr)
	if err := <-result; !errors.Is(err, transport.ErrClosed) {
		t.Errorf("Connect during Close = %v, want ErrClosed", err)
	}
}

func TestCloseIsCleanForThePeer(t *testing.T) {
	for _, traffic := range []bool{false, true} {
		t.Run(fmt.Sprintf("traffic %v", traffic), func(t *testing.T) {
			for range 30 {
				a, b, idA, _ := linked(t, Options{PingInterval: time.Millisecond, MissedPings: 10_000})
				var wg sync.WaitGroup
				if traffic {
					send(t, b, idA, make([]byte, 1000)) // never received
					wg.Go(func() {
						var err error
						for err == nil { // until a is gone
							err = b.Send(t.Context(), idA, make([]byte, 1000))
						}
					})
				}
				shut(t, a)
				if e := wantEvent(t, b, transport.Disconnected, idA); e.Err != nil {
					t.Fatalf("Disconnected.Err = %v, want nil", e.Err)
				}
				wg.Wait()
			}
		})
	}
}

// flood sends numbered 1 MiB messages until the inbox of to is full and a Send
// gives up, or the connection fails. It returns the numbers fully sent.
func flood(t *testing.T, from, to transport.Transport) (sent []uint64, err error) {
	t.Helper()
	inbox := to.(*Transport).inbox
	for n := uint64(0); ; n++ {
		payload := make([]byte, 1<<20)
		binary.BigEndian.PutUint64(payload, n)
		ctx, cancel := context.WithTimeout(t.Context(), 200*time.Millisecond)
		err := from.Send(ctx, transportID(to), payload)
		cancel()
		switch {
		case err == nil:
			sent = append(sent, n)
		case !errors.Is(err, context.DeadlineExceeded) || len(inbox) == cap(inbox):
			return sent, err
		}
	}
}

func TestSlowConsumerIsNotDead(t *testing.T) {
	const timeout = time.Second
	a, b, idA, idB := linked(t, Options{PingInterval: timeout / 10, MissedPings: 10})
	sent, err := flood(t, a, b)
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("Send against a full peer = %v, want DeadlineExceeded", err)
	}

	select {
	case e := <-a.Events():
		t.Fatalf("sender got %+v", e)
	case e := <-b.Events():
		t.Fatalf("receiver got %+v", e)
	case <-time.After(2 * timeout): // proving that nothing happens takes real time
	}

	send(t, b, idA, []byte("other direction"))
	recv(t, a)

	// A Send that gave up may or may not have been delivered, but it must not
	// have cost any other message or the stream's framing.
	var wg sync.WaitGroup
	wg.Go(func() { send(t, a, idB, []byte("last")) })
	defer wg.Wait()
	var got []uint64
	for {
		_, payload := recv(t, b)
		if string(payload) == "last" {
			break
		}
		got = append(got, binary.BigEndian.Uint64(payload))
	}
	if !slices.IsSorted(got) || len(slices.Compact(slices.Clone(got))) != len(got) {
		t.Errorf("received %v, want each number once and in order", got)
	}
	for _, n := range sent {
		if !slices.Contains(got, n) {
			t.Errorf("message %d was sent but not received", n)
		}
	}
}

func TestConsumerStuckBeyondWriteTimeout(t *testing.T) {
	a, b, _, idB := linked(t, Options{WriteTimeout: 50 * time.Millisecond})
	// A write that trickles into the last free buffer space is still progress,
	// so one Send may give up before the connection does.
	err := context.DeadlineExceeded
	for errors.Is(err, context.DeadlineExceeded) {
		_, err = flood(t, a, b)
	}
	if !errors.Is(err, transport.ErrNotConnected) {
		t.Errorf("Send = %v, want ErrNotConnected", err)
	}
	if e := wantEvent(t, a, transport.Disconnected, idB); !isTimeout(e.Err) {
		t.Errorf("Disconnected.Err = %v, want a timeout", e.Err)
	}
}

func TestUnreadEventsAreKept(t *testing.T) {
	const peers = eventsSize/2 + 20 // two events each, more than the channel holds
	hub, addr := start(t, lowest(t), Options{})
	for range peers {
		id := newHigher(t, hub)
		tr := New(id, Options{})
		connect(t, tr, addr, transportID(hub))
		shut(t, tr)
	}
	state := make(map[peer.ID]transport.EventType)
	for range 2 * peers {
		select {
		case e := <-hub.Events():
			if state[e.Peer] != e.Type-1 {
				t.Fatalf("%s: event %d after %d", e.Peer.Short(), e.Type, state[e.Peer])
			}
			state[e.Peer] = e.Type
		case <-time.After(patience):
			t.Fatal("events were lost")
		}
	}
	if len(state) != peers {
		t.Errorf("saw %d peers, want %d", len(state), peers)
	}
}

func TestCloseWithUnreadEvents(t *testing.T) {
	hub, addr := start(t, lowest(t), Options{})
	const peers = eventsSize/2 + 20
	for range peers {
		tr := New(newHigher(t, hub), Options{})
		connect(t, tr, addr, transportID(hub))
		shut(t, tr)
	}
	shut(t, hub)
	n := 0
	for range hub.Events() {
		n++
	}
	if n != eventsSize {
		t.Errorf("%d events readable after Close, want %d", n, eventsSize)
	}
}

func transportID(tr transport.Transport) peer.ID { return tr.(*Transport).id.ID() }

// lowest returns an identity below most others, so that newHigher is quick.
func lowest(t *testing.T) *peer.Identity {
	t.Helper()
	low, _ := newPair(t)
	for range 20 {
		if other, _ := newPair(t); other.ID().String() < low.ID().String() {
			low = other
		}
	}
	return low
}

// newHigher returns an identity above the hub's. The hub then decides, so a
// successful Connect means the hub has registered the peer.
func newHigher(t *testing.T, hub transport.Transport) *peer.Identity {
	t.Helper()
	for {
		if _, id := newPair(t); id.ID().String() > transportID(hub).String() {
			return id
		}
	}
}

func TestIdleStrangersAreBounded(t *testing.T) {
	server, client := newPair(t)
	_, addr := start(t, server, Options{HandshakeTimeout: patience})
	strangers := make([]net.Conn, maxHandshakes)
	for i := range strangers {
		strangers[i] = rawDial(t, addr)
		var hello protocol.Hello
		if err := rawRead(strangers[i], &hello); err != nil { // the server is in this handshake
			t.Fatalf("stranger %d: %v", i, err)
		}
	}
	hasty, _ := start(t, client, Options{HandshakeTimeout: 100 * time.Millisecond})
	if _, err := hasty.Connect(waitCtx(t), addr); !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("Connect with every slot taken = %v, want DeadlineExceeded", err)
	}
	abandon(strangers[0])
	patient, _ := start(t, client, Options{HandshakeTimeout: patience})
	connect(t, patient, addr, server.ID())
}

func TestListenErrors(t *testing.T) {
	id, _ := newPair(t)
	tr := New(id, Options{})
	defer shut(t, tr)
	if got := tr.Addr(); got != nil {
		t.Errorf("Addr before Listen = %v, want nil", got)
	}
	if err := tr.Listen(t.Context(), "not an address"); err == nil {
		t.Error("Listen on a bad address succeeded")
	}
	if err := tr.Listen(t.Context(), "127.0.0.1:0"); err != nil {
		t.Fatalf("Listen: %v", err)
	}
	if err := tr.Listen(t.Context(), "127.0.0.1:0"); err == nil {
		t.Error("second Listen succeeded")
	}
}

func TestClosed(t *testing.T) {
	a, b, _, idB := linked(t, Options{})
	send(t, b, transportID(a), []byte("unread"))
	received := make(chan error, 1)
	go func() {
		for {
			if _, err := a.Recv(context.Background()); err != nil {
				received <- err
				return
			}
		}
	}()
	var wg sync.WaitGroup
	for range 3 {
		wg.Go(func() { shut(t, a) })
	}
	wg.Wait()

	if err := <-received; !errors.Is(err, transport.ErrClosed) {
		t.Errorf("blocked Recv = %v, want ErrClosed", err)
	}
	if e := wantEvent(t, a, transport.Disconnected, idB); e.Err != nil {
		t.Errorf("Disconnected.Err = %v, want nil after our own Close", e.Err)
	}
	if e, ok := <-a.Events(); ok {
		t.Errorf("event %+v, want a closed channel", e)
	}
	if err := a.Send(t.Context(), idB, nil); !errors.Is(err, transport.ErrClosed) {
		t.Errorf("Send = %v, want ErrClosed", err)
	}
	if _, err := a.Recv(t.Context()); !errors.Is(err, transport.ErrClosed) {
		t.Errorf("Recv = %v, want ErrClosed", err)
	}
	if _, err := a.Connect(t.Context(), "127.0.0.1:1"); !errors.Is(err, transport.ErrClosed) {
		t.Errorf("Connect = %v, want ErrClosed", err)
	}
	if err := a.Listen(t.Context(), "127.0.0.1:0"); !errors.Is(err, transport.ErrClosed) {
		t.Errorf("Listen = %v, want ErrClosed", err)
	}
}

func TestCloseUnblocksSend(t *testing.T) {
	a, b, _, idB := linked(t, Options{})
	if _, err := flood(t, a, b); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("flood = %v, want DeadlineExceeded", err)
	}
	blocked := make(chan error, 1)
	go func() { blocked <- a.Send(context.Background(), idB, make([]byte, 1<<20)) }()
	shut(t, a)
	if err := <-blocked; !errors.Is(err, transport.ErrClosed) {
		t.Errorf("Send = %v, want ErrClosed", err)
	}
}

func TestCloseDuringHandshake(t *testing.T) {
	t.Run("inbound", func(t *testing.T) {
		id, _ := newPair(t)
		tr, addr := start(t, id, Options{HandshakeTimeout: time.Hour})
		var hello protocol.Hello
		if err := rawRead(rawDial(t, addr), &hello); err != nil {
			t.Fatalf("read Hello: %v", err)
		}
		shut(t, tr)
		wantNoGoroutines(t)
	})
	t.Run("outbound", func(t *testing.T) {
		id, _ := newPair(t)
		tr, _ := start(t, id, Options{HandshakeTimeout: time.Hour})
		inside := make(chan struct{})
		addr := rawListen(t, func(nc net.Conn) {
			var hello protocol.Hello
			_ = rawRead(nc, &hello)
			close(inside)
			_, _ = io.Copy(io.Discard, nc)
		})
		result := make(chan error, 1)
		go func() {
			_, err := tr.Connect(context.Background(), addr)
			result <- err
		}()
		<-inside
		shut(t, tr)
		if err := <-result; !errors.Is(err, transport.ErrClosed) {
			t.Errorf("Connect = %v, want ErrClosed", err)
		}
		wantNoGoroutines(t)
	})
}

func TestCloseLeaksNoGoroutines(t *testing.T) {
	a, b, idA, idB := linked(t, Options{})
	send(t, a, idB, []byte("x"))
	send(t, b, idA, []byte("never received"))
	shut(t, a)
	shut(t, b)
	wantNoGoroutines(t)
}

// wantNoGoroutines fails if this package's code still runs anywhere but in
// tests. It polls because WaitGroup.Wait returns just before the last
// goroutine is gone.
func wantNoGoroutines(t *testing.T) {
	t.Helper()
	deadline := time.Now().Add(patience)
	for {
		buf := make([]byte, 1<<20)
		stacks := string(buf[:runtime.Stack(buf, true)])
		if !strings.Contains(stacks, "tcp.(*Transport)") && !strings.Contains(stacks, "tcp.(*conn)") {
			return
		}
		if time.Now().After(deadline) {
			t.Fatal(fmt.Sprint("goroutines left after Close:\n", stacks))
		}
		runtime.Gosched()
	}
}

func TestWriteRenewsDeadlinePerChunk(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const timeout = time.Second
		local, remote := net.Pipe()
		c := newConn(local, timeout)
		var wg sync.WaitGroup
		wg.Go(func() {
			defer remote.Close()
			buf := make([]byte, writeChunk)
			for range 4 {
				if _, err := io.ReadFull(remote, buf); err != nil {
					t.Errorf("read chunk: %v", err)
					return
				}
				time.Sleep(timeout / 2)
			}
		})
		start := time.Now()
		err := c.write(make([]byte, 4*writeChunk))
		elapsed := time.Since(start)
		_ = local.Close()
		wg.Wait()
		if err != nil || elapsed <= timeout {
			t.Errorf("write took %v with error %v, want success after more than %v", elapsed, err, timeout)
		}
	})
}

func TestReadRenewsDeadlineWithinFrame(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		payload := []byte("slow but steady")
		frame, err := encode(protocol.Frame{Type: protocol.MsgData, Payload: payload})
		if err != nil {
			t.Fatal(err)
		}
		local, remote := net.Pipe()
		c := newConn(local, 0)
		c.in.timeout = time.Second
		close(c.announced)
		inbox := make(chan transport.Message, 1)
		var wg sync.WaitGroup
		wg.Go(func() {
			defer remote.Close()
			for part := range slices.Chunk(frame, len(frame)/4) {
				if _, err := remote.Write(part); err != nil {
					t.Errorf("write part: %v", err)
					return
				}
				time.Sleep(c.in.timeout / 2)
			}
		})
		err = c.readLoop(inbox)
		_ = local.Close()
		wg.Wait()
		if err != nil {
			t.Fatal(err)
		}
		select {
		case msg := <-inbox:
			if !bytes.Equal(msg.Payload, payload) {
				t.Errorf("payload = %q, want %q", msg.Payload, payload)
			}
		default:
			t.Fatal("missing frame")
		}
	})
}
