package node

import (
	"bytes"
	"context"
	"errors"
	"log/slog"
	"reflect"
	"slices"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/rrambul/shardwave/internal/executor"
	"github.com/rrambul/shardwave/internal/peer"
	"github.com/rrambul/shardwave/internal/protocol"
	"github.com/rrambul/shardwave/internal/transport"
)

type staticPeers []string

func (s staticPeers) Peers(context.Context) ([]string, error) { return s, nil }

type brokenDiscovery struct{}

func (brokenDiscovery) Peers(context.Context) ([]string, error) {
	return nil, errors.New("no network")
}

func decodeAnswer(t *testing.T, payload []byte) (uint64, error) {
	t.Helper()
	f, err := protocol.ReadFrame(bytes.NewReader(payload))
	if err != nil {
		t.Fatal(err)
	}
	if f.Type == protocol.MsgError {
		var m protocol.Error
		if err := m.UnmarshalBinary(f.Payload); err != nil {
			t.Fatal(err)
		}
		return m.ID, executor.ErrorFrom(&m)
	}
	var m protocol.Result
	if err := m.UnmarshalBinary(f.Payload); err != nil {
		t.Fatal(err)
	}
	return m.ID, nil
}

// start runs n and returns a function that stops it and returns Run's error.
func start(t *testing.T, n *Node) (stop func() error) {
	t.Helper()
	ctx, cancel := context.WithCancel(t.Context())
	result := make(chan error, 1)
	go func() { result <- n.Run(ctx) }()
	synctest.Wait()
	stopped := false
	stop = func() error {
		if stopped {
			return nil
		}
		stopped = true
		cancel()
		return <-result
	}
	t.Cleanup(func() {
		if err := stop(); err != nil {
			t.Errorf("Run() = %v", err)
		}
	})
	return stop
}

func connect(t *testing.T, from interface {
	Connect(context.Context, string) (peer.ID, error)
}, addr string,
) {
	t.Helper()
	if _, err := from.Connect(t.Context(), addr); err != nil {
		t.Fatal(err)
	}
	synctest.Wait()
}

// serving starts a node with ID 1 at address "node", and a bare peer with
// ID 2 connected to it.
func serving(t *testing.T, local executor.Executor) (nw *network, n *Node, guest *fakeTransport, stop func() error) {
	t.Helper()
	nw = newNetwork()
	n = New(Config{ID: id(1), Transport: nw.listen(t, 1, "node"), Local: local})
	stop = start(t, n)
	guest = nw.host(2, 16)
	connect(t, guest, "node")
	return nw, n, guest, stop
}

func execute(reqID uint64, session byte, stage string) *protocol.Execute {
	return &protocol.Execute{ID: reqID, Session: [16]byte{session}, Stage: stage, Input: protocol.NewU8([]byte("x"))}
}

func block(ctx context.Context, _ executor.Request) (executor.Response, error) {
	<-ctx.Done()
	return executor.Response{}, ctx.Err()
}

func TestRemote(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		local := &fakeExecutor{}
		nw := newNetwork()
		start(t, New(Config{ID: id(1), Transport: nw.listen(t, 1, "b"), Local: local}))
		a := New(Config{ID: id(2), Transport: nw.host(2, 0)})
		start(t, a)
		connect(t, a, "b")
		b := a.Remote(id(1))

		req := executor.Request{Session: executor.Session{'s'}, Stage: "m/0:1", UseCache: true, Pos: 3, Input: protocol.NewU8([]byte("hi"))}
		var got executor.Request
		local.execute = func(_ context.Context, r executor.Request) (executor.Response, error) {
			got = r
			return executor.Response{Output: protocol.NewU8([]byte("yo")), Compute: time.Second}, nil
		}
		resp, err := b.Execute(t.Context(), req)
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(got, req) {
			t.Errorf("executed %+v, want %+v", got, req)
		}
		if string(resp.Output.Data) != "yo" || resp.Compute != time.Second {
			t.Errorf("Execute() = %+v", resp)
		}

		local.execute = func(context.Context, executor.Request) (executor.Response, error) {
			return executor.Response{}, executor.ErrCacheMiss
		}
		if _, err := b.Execute(t.Context(), req); !errors.Is(err, executor.ErrCacheMiss) {
			t.Errorf("Execute() = %v, want ErrCacheMiss", err)
		}

		if err := b.Release(t.Context(), req.Session); err != nil {
			t.Errorf("Release() = %v", err)
		}
		synctest.Wait()
		if calls := local.calls(); calls[len(calls)-1] != "release s" {
			t.Errorf("calls = %q, want a release at the end", calls)
		}

		// Refused before it is sent.
		if _, err := b.Execute(t.Context(), executor.Request{Pos: -1}); err == nil {
			t.Error("Execute() with a negative position succeeded")
		}
	})
}

func TestRemoteCallEndsEarly(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		nw, n, guest, stop := serving(t, nil)
		remote := n.Remote(guest.id)
		call := func(ctx context.Context) chan error {
			result := make(chan error, 1)
			go func() {
				_, err := remote.Execute(ctx, executor.Request{Input: protocol.NewU8(nil)})
				result <- err
			}()
			synctest.Wait()
			return result
		}

		ctx, cancel := context.WithCancel(t.Context())
		cancelled := call(ctx)
		cancel()
		if err := <-cancelled; !errors.Is(err, context.Canceled) {
			t.Errorf("after cancel: %v, want context.Canceled", err)
		}

		dropped := call(t.Context())
		guest.disconnect(n.cfg.Transport.(*fakeTransport))
		if err := <-dropped; !errors.Is(err, transport.ErrNotConnected) {
			t.Errorf("after disconnect: %v, want ErrNotConnected", err)
		}
		if err := <-call(t.Context()); !errors.Is(err, transport.ErrNotConnected) {
			t.Errorf("while disconnected: %v, want ErrNotConnected", err)
		}
		if err := remote.Release(t.Context(), executor.Session{}); err != nil {
			t.Errorf("Release() while disconnected = %v", err)
		}

		other := nw.host(3, 16)
		connect(t, other, "node")
		remote = n.Remote(other.id)
		stopped := call(t.Context())
		if err := stop(); err != nil {
			t.Errorf("Run() = %v", err)
		}
		if err := <-stopped; !errors.Is(err, transport.ErrClosed) {
			t.Errorf("after shutdown: %v, want ErrClosed", err)
		}
	})
}

func TestReleaseReportsSendError(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		_, n, guest, _ := serving(t, nil)
		broken := errors.New("broken pipe")
		n.cfg.Transport.(*fakeTransport).send = func(context.Context) error { return broken }
		if err := n.Remote(guest.id).Release(t.Context(), executor.Session{}); !errors.Is(err, broken) {
			t.Errorf("Release() = %v, want %v", err, broken)
		}
	})
}

func TestPeerTable(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		nw, n, guest, stop := serving(t, nil)
		connected := time.Now()
		time.Sleep(time.Minute) // fake clock
		connect(t, nw.host(3, 16), "node")
		want := []Peer{{id(2), true, connected}, {id(3), true, time.Now()}}
		if got := n.Peers(); !reflect.DeepEqual(got, want) {
			t.Errorf("Peers() = %v, want %v", got, want)
		}

		guest.disconnect(n.cfg.Transport.(*fakeTransport))
		synctest.Wait()
		want[0] = Peer{id(2), false, time.Now()}
		if got := n.Peers(); !reflect.DeepEqual(got, want) {
			t.Errorf("Peers() after disconnect = %v, want %v", got, want)
		}

		if err := stop(); err != nil {
			t.Errorf("Run() = %v", err)
		}
		for _, p := range n.Peers() {
			if p.Connected {
				t.Errorf("peer %s is connected after Run", p.ID.Short())
			}
		}
	})
}

func TestDiscovery(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		nw, _, _, _ := serving(t, nil)
		var logs bytes.Buffer
		n := New(Config{
			ID: id(4), Transport: nw.host(4, 0), Discovery: []transport.Discovery{staticPeers{"down", "node"}},
			Logger: slog.New(slog.NewTextHandler(&logs, nil)),
		})
		stop := start(t, n)
		if got := n.Peers(); len(got) != 1 || got[0].ID != id(1) || !got[0].Connected {
			t.Errorf("Peers() = %v, want the reachable one", got)
		}
		if err := stop(); err != nil {
			t.Errorf("Run() = %v", err)
		}
		if !strings.Contains(logs.String(), "addr=down") {
			t.Errorf("logs do not mention the unreachable peer:\n%s", &logs)
		}

		// A node that cannot discover anyone still serves.
		start(t, New(Config{ID: id(5), Transport: nw.listen(t, 5, "five"), Discovery: []transport.Discovery{brokenDiscovery{}}}))
		connect(t, nw.host(6, 16), "five")
	})
}

func TestSessionOperationsRunInOrder(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		proceed := make(chan struct{})
		local := &fakeExecutor{}
		local.execute = func(_ context.Context, req executor.Request) (executor.Response, error) {
			if req.Stage == "first" {
				<-proceed
			}
			return executor.Response{Output: req.Input}, nil
		}
		_, n, guest, _ := serving(t, local)

		release := &protocol.Release{Session: [16]byte{'s'}}
		guest.post(t, id(1), protocol.MsgExecute, execute(1, 's', "first"))
		guest.post(t, id(1), protocol.MsgRelease, release)
		guest.post(t, id(1), protocol.MsgRelease, release) // nothing more to do
		guest.post(t, id(1), protocol.MsgExecute, execute(2, 's', "second"))
		guest.post(t, id(1), protocol.MsgRelease, &protocol.Release{Session: [16]byte{'?'}})
		// Another session does not wait.
		guest.post(t, id(1), protocol.MsgExecute, execute(3, 't', "other"))
		if got, err := guest.answer(t); got != 3 || err != nil {
			t.Fatalf("answer = %d, %v, want 3 before the blocked session", got, err)
		}
		close(proceed)
		synctest.Wait()

		want := []string{"end first", "release s", "start second", "end second"}
		if got := local.calls(); !reflect.DeepEqual(got[len(got)-4:], want) {
			t.Errorf("calls = %q, want them to end with %q", got, want)
		}
		n.mu.Lock()
		defer n.mu.Unlock()
		if len(n.sessions) != 2 || len(n.running) != 0 {
			t.Errorf("%d sessions and %d executions remain, want 2 and 0", len(n.sessions), len(n.running))
		}
	})
}

func TestTooManyRequests(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		proceed := make(chan struct{})
		local := &fakeExecutor{execute: func(_ context.Context, req executor.Request) (executor.Response, error) {
			<-proceed
			return executor.Response{Output: req.Input}, nil
		}}
		_, n, guest, _ := serving(t, local)
		for i := range maxRunning {
			guest.post(t, id(1), protocol.MsgExecute, execute(uint64(i), 's', "slow"))
		}
		guest.wantSilence(t)
		guest.post(t, id(1), protocol.MsgExecute, execute(1000, 's', "slow"))
		if got, err := guest.answer(t); got != 1000 || !errors.Is(err, executor.ErrStageDown) {
			t.Errorf("answer = %d, %v, want 1000, ErrStageDown", got, err)
		}

		// Refusals that cannot be sent are bounded too, and the node goes on.
		tr := n.cfg.Transport.(*fakeTransport)
		unblock := make(chan struct{})
		tr.send = func(context.Context) error { <-unblock; return nil }
		for range maxRejecting + 1 {
			guest.post(t, id(1), protocol.MsgExecute, execute(1001, 's', "slow"))
		}
		guest.wantSilence(t)
		close(unblock)
		close(proceed)
		synctest.Wait()
		if got := len(guest.inbox); got != maxRunning+maxRejecting {
			t.Errorf("got %d answers, want %d", got, maxRunning+maxRejecting)
		}
	})
}

func TestTooManySessions(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		_, _, guest, _ := serving(t, &fakeExecutor{})
		for i := range maxSessions + 1 {
			m := execute(uint64(i), 0, "s")
			m.Session = [16]byte{byte(i), byte(i >> 8)}
			guest.post(t, id(1), protocol.MsgExecute, m)
			var want error
			if i == maxSessions {
				want = executor.ErrStageDown // which a caller retries, on another node if it has one
			}
			if _, err := guest.answer(t); !errors.Is(err, want) {
				t.Fatalf("session %d: %v, want %v", i, err, want)
			}
		}
	})
}

func TestDisconnectDropsGuest(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		local := &fakeExecutor{execute: block}
		nw, n, guest, _ := serving(t, local)
		other := nw.host(3, 16)
		connect(t, other, "node")
		guest.post(t, id(1), protocol.MsgExecute, execute(1, 'g', "guest"))
		other.post(t, id(1), protocol.MsgExecute, execute(1, 'o', "other"))
		synctest.Wait()

		guest.disconnect(n.cfg.Transport.(*fakeTransport))
		synctest.Wait()
		calls := local.calls()
		if want := []string{"end guest", "release g"}; !reflect.DeepEqual(calls[2:], want) {
			t.Errorf("calls after disconnect = %q, want %q", calls[2:], want)
		}
	})
}

func TestDisconnectKeepsOtherGuestSession(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		local := &fakeExecutor{}
		nw, n, guest, _ := serving(t, local)
		other := nw.host(3, 16)
		connect(t, other, "node")
		other.post(t, id(1), protocol.MsgExecute, execute(1, 'o', "other"))
		if _, err := other.answer(t); err != nil {
			t.Fatal(err)
		}

		guest.disconnect(n.cfg.Transport.(*fakeTransport))
		synctest.Wait()
		if got := local.calls(); slices.Contains(got, "release o") {
			t.Errorf("released the connected guest's session: %q", got)
		}
	})
}

func TestDisconnectKeepsOtherPendingRequest(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		nw, n, guest, _ := serving(t, nil)
		other := nw.host(3, 16)
		connect(t, other, "node")
		result := make(chan string, 1)
		go func() {
			resp, err := n.Remote(other.id).Execute(t.Context(), executor.Request{Input: protocol.NewU8(nil)})
			if err != nil {
				t.Error(err)
			}
			result <- string(resp.Output.Data)
		}()
		reqID := other.request(t)
		guest.disconnect(n.cfg.Transport.(*fakeTransport))
		synctest.Wait()
		other.post(t, id(1), protocol.MsgResult, &protocol.Result{ID: reqID, Output: protocol.NewU8([]byte("ok"))})
		if got := <-result; got != "ok" {
			t.Errorf("Execute() = %q, want ok", got)
		}
	})
}

// The loop gets to a request only after the peer has lost the connection it
// came on and opened another. The session of such a request would stay open
// for as long as the peer is connected.
func TestRequestFromEndedConnection(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		local := &fakeExecutor{}
		nw := newNetwork()
		tr := nw.host(1, 2)
		if err := tr.Listen(t.Context(), "node"); err != nil {
			t.Fatal(err)
		}
		n := New(Config{ID: id(1), Transport: &reconnectingTransport{fakeTransport: tr, late: true}, Local: local})
		start(t, n)
		guest := nw.host(2, 16)
		connect(t, guest, "node")
		guest.post(t, id(1), protocol.MsgExecute, execute(1, 's', "late"))
		guest.wantSilence(t)
		if got := local.calls(); len(got) != 0 {
			t.Errorf("calls = %q, want none", got)
		}
		if got := n.Peers(); len(got) != 1 || !got[0].Connected {
			t.Errorf("Peers() = %v, want the guest connected", got)
		}
	})
}

// The peer reconnected: its request on the new connection and the end of the
// old one reach the node at the same time.
func TestRequestAfterReconnect(t *testing.T) {
	for range 100 {
		synctest.Test(t, func(t *testing.T) {
			proceed := make(chan struct{})
			local := &fakeExecutor{execute: func(ctx context.Context, req executor.Request) (executor.Response, error) {
				select {
				case <-proceed:
					return executor.Response{Output: req.Input}, nil
				case <-ctx.Done():
					return executor.Response{}, ctx.Err()
				}
			}}
			nw := newNetwork()
			tr := nw.host(1, 2)
			reconnecting := &reconnectingTransport{fakeTransport: tr}
			if err := tr.Listen(t.Context(), "node"); err != nil {
				t.Fatal(err)
			}
			start(t, New(Config{ID: id(1), Transport: reconnecting, Local: local}))
			guest := nw.host(2, 16)
			connect(t, guest, "node")
			guest.post(t, id(1), protocol.MsgExecute, execute(1, 's', "new"))
			guest.wantSilence(t)
			close(proceed)
			if _, err := guest.answer(t); err != nil {
				t.Errorf("request on the new connection: %v", err)
			}
		})
		if t.Failed() {
			return
		}
	}
}

// reconnectingTransport reports a new connection of the sender right before
// each message, which came on the new one unless late is set.
type reconnectingTransport struct {
	*fakeTransport
	late bool
}

func (r *reconnectingTransport) Recv(ctx context.Context) (transport.Message, error) {
	m, err := r.fakeTransport.Recv(ctx)
	if err != nil {
		return m, err
	}
	next := m.Conn + 1
	r.emit(transport.PeerEvent{Type: transport.Disconnected, Peer: m.From, Conn: m.Conn})
	r.emit(transport.PeerEvent{Type: transport.Connected, Peer: m.From, Conn: next})
	if !r.late {
		m.Conn = next
	}
	return m, nil
}

// We reconnected while the node was busy: the end of the old connection must
// not fail a call made after Connect returned.
func TestCallAfterReconnect(t *testing.T) {
	for range 100 {
		synctest.Test(t, func(t *testing.T) {
			nw := newNetwork()
			guest := nw.listen(t, 2, "guest")
			start(t, New(Config{ID: id(2), Transport: guest, Local: &fakeExecutor{}}))
			gate := make(gatedWriter)
			n := New(Config{
				ID:        id(1),
				Transport: &redialingTransport{fakeTransport: nw.host(1, 4)},
				Logger:    slog.New(slog.NewTextHandler(gate, nil)),
			})
			start(t, n)

			connected := make(chan error, 1)
			go func() {
				_, err := n.Connect(t.Context(), "guest")
				connected <- err
			}()
			synctest.Wait() // the loop is stuck on the first event
			gate <- struct{}{}
			synctest.Wait() // now on the end of the old connection
			if len(connected) > 0 {
				t.Error("Connect() returned before the node handled the end of the old connection")
			}
			close(gate)
			if err := <-connected; err != nil {
				t.Fatal(err)
			}
			if _, err := n.Remote(id(2)).Execute(t.Context(), executor.Request{Input: protocol.NewU8(nil)}); err != nil {
				t.Errorf("Execute() after Connect() = %v", err)
			}
		})
		if t.Failed() {
			return
		}
	}
}

// gatedWriter blocks each Write until it can receive, or is closed.
type gatedWriter chan struct{}

func (g gatedWriter) Write(p []byte) (int, error) {
	<-g
	return len(p), nil
}

// redialingTransport has two connections end just before each new one.
type redialingTransport struct{ *fakeTransport }

func (r *redialingTransport) Connect(ctx context.Context, addr string) (peer.ID, error) {
	r.emit(transport.PeerEvent{Type: transport.Disconnected, Peer: id(9)})
	r.emit(transport.PeerEvent{Type: transport.Disconnected, Peer: id(2)})
	return r.fakeTransport.Connect(ctx, addr)
}

func TestConnectEndsWithoutLoop(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		nw := newNetwork()
		if err := nw.host(2, 1).Listen(t.Context(), "guest"); err != nil {
			t.Fatal(err)
		}
		n := New(Config{ID: id(1), Transport: nw.host(1, 1)})
		ctx, cancel := context.WithTimeout(t.Context(), time.Second)
		defer cancel()
		if _, err := n.Connect(ctx, "guest"); !errors.Is(err, context.DeadlineExceeded) {
			t.Errorf("Connect() before Run = %v, want DeadlineExceeded", err)
		}
	})
}

func TestReleaseWaitsForBusyExecutor(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		busy := 10 * releaseTimeout
		released := make(chan error, 2)
		local := &fakeExecutor{release: func(ctx context.Context) error {
			var err error
			select {
			case <-time.After(busy):
			case <-ctx.Done():
				err = ctx.Err()
			}
			released <- err
			return err
		}}
		_, _, guest, stop := serving(t, local)
		for i, session := range []byte("ab") {
			guest.post(t, id(1), protocol.MsgExecute, execute(uint64(i), session, "x"))
			if _, err := guest.answer(t); err != nil {
				t.Fatal(err)
			}
		}

		guest.post(t, id(1), protocol.MsgRelease, &protocol.Release{Session: [16]byte{'a'}})
		if err := <-released; err != nil {
			t.Errorf("release while the executor was busy = %v, want nil", err)
		}

		began := time.Now()
		if err := stop(); err != nil {
			t.Errorf("Run() = %v", err)
		}
		if err := <-released; !errors.Is(err, context.Canceled) {
			t.Errorf("release during a shutdown = %v, want context.Canceled", err)
		}
		if took := time.Since(began); took != releaseTimeout {
			t.Errorf("shutdown took %v, want %v", took, releaseTimeout)
		}
	})
}

func TestSessionBelongsToItsPeer(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		local := &fakeExecutor{}
		nw, _, guest, _ := serving(t, local)
		thief := nw.host(3, 16)
		connect(t, thief, "node")

		guest.post(t, id(1), protocol.MsgExecute, execute(1, 's', "mine"))
		if _, err := guest.answer(t); err != nil {
			t.Fatal(err)
		}
		thief.post(t, id(1), protocol.MsgExecute, execute(2, 's', "theirs"))
		if _, err := thief.answer(t); err == nil {
			t.Error("Execute in the session of another peer succeeded")
		}
		thief.post(t, id(1), protocol.MsgRelease, &protocol.Release{Session: [16]byte{'s'}})
		synctest.Wait()
		if want := []string{"start mine", "end mine"}; !reflect.DeepEqual(local.calls(), want) {
			t.Errorf("calls = %q, want %q", local.calls(), want)
		}
	})
}

func TestAnswerFromAnotherPeerIsIgnored(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		nw, n, guest, _ := serving(t, nil)
		liar := nw.host(3, 16)
		connect(t, liar, "node")
		result := make(chan string, 1)
		go func() {
			resp, err := n.Remote(guest.id).Execute(t.Context(), executor.Request{Input: protocol.NewU8(nil)})
			if err != nil {
				t.Error(err)
			}
			result <- string(resp.Output.Data)
		}()
		reqID := guest.request(t)

		liar.post(t, id(1), protocol.MsgResult, &protocol.Result{ID: reqID, Output: protocol.NewU8([]byte("lie"))})
		liar.post(t, id(1), protocol.MsgError, &protocol.Error{ID: reqID, Message: "lie"})
		synctest.Wait()
		guest.post(t, id(1), protocol.MsgResult, &protocol.Result{ID: reqID, Output: protocol.NewU8([]byte("truth"))})
		if got := <-result; got != "truth" {
			t.Errorf("Execute() = %q, want %q", got, "truth")
		}
	})
}

func TestRequestIDsDifferBetweenProcesses(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var ids [2]uint64
		for i := range ids {
			_, n, guest, _ := serving(t, nil)
			ctx, cancel := context.WithCancel(t.Context())
			done := make(chan struct{})
			go func() {
				defer close(done)
				_, _ = n.Remote(guest.id).Execute(ctx, executor.Request{Input: protocol.NewU8(nil)}) // only the request matters
			}()
			ids[i] = guest.request(t)
			cancel()
			<-done
		}
		if ids[0] == ids[1] {
			t.Errorf("first request ID of two nodes = %d, want different", ids[0])
		}
	})
}

func TestMalformedMessages(t *testing.T) {
	frame := func(typ protocol.MsgType, payload ...byte) []byte {
		var buf bytes.Buffer
		if err := protocol.WriteFrame(&buf, protocol.Frame{Type: typ, Payload: payload}); err != nil {
			t.Fatal(err)
		}
		return buf.Bytes()
	}
	tests := []struct {
		name    string
		payload []byte
	}{
		{"empty", nil},
		{"garbage", []byte("garbage")},
		{"trailing bytes", append(frame(protocol.MsgRelease, make([]byte, 16)...), 0)},
		{"execute", frame(protocol.MsgExecute, 1)},
		{"result", frame(protocol.MsgResult, 1)},
		{"error", frame(protocol.MsgError, 1)},
		{"release", frame(protocol.MsgRelease, 1)},
		{"unexpected type", frame(protocol.MsgPing, make([]byte, 8)...)},
		{"unknown result", frame(protocol.MsgResult, append(make([]byte, 16), byte(protocol.U8), 1, 0, 0, 0, 0)...)},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				_, _, guest, _ := serving(t, &fakeExecutor{})
				if err := guest.Send(t.Context(), id(1), tt.payload); err != nil {
					t.Fatal(err)
				}
				guest.wantSilence(t)
				guest.post(t, id(1), protocol.MsgExecute, execute(5, 's', "ok"))
				if got, err := guest.answer(t); got != 5 || err != nil {
					t.Errorf("answer = %d, %v, want 5, nil", got, err)
				}
			})
		})
	}
}

func TestUnreadableRequestIsAnswered(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		_, _, guest, _ := serving(t, &fakeExecutor{})
		m := execute(7, 's', "ok")
		payload, err := m.MarshalBinary()
		if err != nil {
			t.Fatal(err)
		}
		var buf bytes.Buffer
		if err := protocol.WriteFrame(&buf, protocol.Frame{Type: protocol.MsgExecute, Payload: payload[:len(payload)-1]}); err != nil {
			t.Fatal(err)
		}
		if err := guest.Send(t.Context(), id(1), buf.Bytes()); err != nil {
			t.Fatal(err)
		}
		if got, err := guest.answer(t); got != 7 || err == nil {
			t.Errorf("answer = %d, %v, want 7 refused", got, err)
		}
	})
}

func TestRequestsThatCannotBeServed(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		_, _, guest, _ := serving(t, nil)
		guest.post(t, id(1), protocol.MsgExecute, execute(1, 's', "any"))
		if _, err := guest.answer(t); !errors.Is(err, executor.ErrUnknownStage) {
			t.Errorf("without an executor: %v, want ErrUnknownStage", err)
		}
	})
	synctest.Test(t, func(t *testing.T) {
		_, _, guest, _ := serving(t, &fakeExecutor{
			execute: func(context.Context, executor.Request) (executor.Response, error) {
				return executor.Response{Output: protocol.Tensor{DType: 99}}, nil
			},
		})
		guest.post(t, id(1), protocol.MsgExecute, execute(1, 's', "any"))
		if _, err := guest.answer(t); err == nil {
			t.Error("an output that cannot be encoded was not reported")
		}
	})
}

func TestShutdown(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		local := &fakeExecutor{execute: block}
		local.release = func(ctx context.Context) error {
			if ctx.Err() != nil {
				t.Error("release got a cancelled context")
			}
			return errors.New("worker is gone")
		}
		_, _, guest, stop := serving(t, local)
		guest.post(t, id(1), protocol.MsgExecute, execute(1, 's', "x"))
		synctest.Wait()
		if err := stop(); err != nil {
			t.Errorf("Run() = %v", err)
		}
		if want := []string{"start x", "end x", "release s"}; !reflect.DeepEqual(local.calls(), want) {
			t.Errorf("calls = %q, want %q", local.calls(), want)
		}
		if ev := []transport.EventType{(<-guest.events).Type, (<-guest.events).Type}; !slices.Equal(ev, []transport.EventType{transport.Connected, transport.Disconnected}) {
			t.Errorf("peer saw events %v", ev)
		}
	})
}

func TestRunErrors(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		nw, n, _, _ := serving(t, nil)
		if err := n.Run(t.Context()); err == nil {
			t.Error("second Run() succeeded")
		}
		if _, err := n.Connect(t.Context(), "nowhere"); err == nil {
			t.Error("Connect(nowhere) succeeded")
		}

		// A transport that fails on its own ends Run.
		tr := nw.host(8, 0)
		tr.closeErr = errors.New("close failed")
		broken := &brokenTransport{fakeTransport: tr}
		err := New(Config{Transport: broken}).Run(t.Context())
		if !errors.Is(err, errRecv) || !errors.Is(err, tr.closeErr) {
			t.Errorf("Run() = %v, want both %v and %v", err, errRecv, tr.closeErr)
		}
		if _, err := tr.Recv(t.Context()); !errors.Is(err, transport.ErrClosed) {
			t.Errorf("transport after a failed Run: %v, want ErrClosed", err)
		}
	})
}

var errRecv = errors.New("recv failed")

type brokenTransport struct{ *fakeTransport }

func (*brokenTransport) Recv(context.Context) (transport.Message, error) {
	return transport.Message{}, errRecv
}
