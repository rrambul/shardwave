# ADR-0004 — TLS 1.3 inside the TCP adapter

- **Status:** Proposed, discussed in [#7](https://github.com/rrambul/shardwave/issues/7)
- **Date:** 2026-12-28

## Context

Two nodes prove their identity in `tcp.handshake`. After that the connection is
plain TCP: whoever sits between them can read the prompt and change messages.
That is acceptable on Horizon C's trusted LAN and has to change before Horizon B.
ADR-0002 names transport encryption as a trigger to evaluate `go-libp2p`:

1. **`go-libp2p`** as adapter #2. Noise or TLS 1.3, multiplexing, relays and
   [hole punching](https://libp2p.io/docs/hole-punching/).
2. **TLS 1.3 from [`crypto/tls`](https://pkg.go.dev/crypto/tls)** inside
   adapter #1, with the ed25519 keys that nodes already have.
3. **Stay as we are** until nodes leave the LAN.

## Decision

**Option 2.** `transport/tcp` runs its frames over a mutually authenticated TLS
1.3 connection. The `Transport` port does not change.

- Each node presents a self-signed certificate for its ed25519 key. The peer's
  ID is the SHA-256 of the key in the certificate, so IDs and key files stay.
- There is no certificate authority. The dialler sets
  [`InsecureSkipVerify`](https://pkg.go.dev/crypto/tls#Config), the listener
  [`RequireAnyClientCert`](https://pkg.go.dev/crypto/tls#ClientAuthType). Both
  turn off the check of the chain, not the proof that the peer holds the key
  ([RFC 9846](https://www.rfc-editor.org/rfc/rfc9846), section 4.5.2).
  `VerifyConnection` accepts exactly one certificate, with an ed25519 key that
  is not our own.
- `MinVersion` is TLS 1.3, and session tickets are off.
- `Hello` keeps the protocol version. Its key and nonce go, and so does
  `HelloAck`: TLS proves the same.

## Reasons

1. **We use encryption, we do not implement it.** The trigger in ADR-0002 guards
   against writing our own. This is a standard library package around the same
   `net.Conn`, and it needs no second adapter.
2. **libp2p's advantage is reachability, which we do not need yet.** Its hole
   punching [depends on relays](https://pkg.go.dev/github.com/libp2p/go-libp2p#EnableHolePunching)
   that somebody has to run. Adopting it for encryption alone replaces the
   connection handling we wrote to learn from.
3. **Dependencies.** Our Go module has only `golang.org/x`. A host with only TCP and Noise builds
   329 packages from 81 modules (`go list -deps`, v0.55.0).
4. **Little is lost if libp2p comes later.** It
   [accepts our ed25519 keys](https://pkg.go.dev/github.com/libp2p/go-libp2p/core/crypto#UnmarshalEd25519PrivateKey).
   Its [peer IDs](https://github.com/libp2p/specs/blob/master/peer-ids/peer-ids.md)
   are encoded differently, but ours can be derived from the peer's public key.
5. **Waiting is the serious alternative.** It costs nothing on a trusted LAN. But
   the change is limited to `transport/tcp`, `peer` and `Hello`, and it is easier to
   test before a WAN adds its own failures.
6. **Speed is unlikely to matter.** A throwaway benchmark on the M4 over loopback
   wrote 0.7–3.6 GB/s with TLS and 3.4–9.3 GB/s without; the machine was busy, so
   the runs differ a lot. Gigabit Ethernet carries 0.125 GB/s. The Windows PC is
   not measured.

## Consequences

- **This does not decide whom to trust.** `Connect` returns the ID it found, and
  at most the node warns when another one answers at an address. Somebody in the
  middle can still answer with a key of their own and read the prompt. A node
  also still works for any peer that reaches it. Before the Internet, `--stages`
  and `--peers` need expected IDs and `node` needs a list of allowed peers.
  libp2p has a place for both: it dials an
  [ID with addresses](https://pkg.go.dev/github.com/libp2p/go-libp2p/core/peer#AddrInfo)
  and asks a
  [`ConnectionGater`](https://pkg.go.dev/github.com/libp2p/go-libp2p/core/connmgr#ConnectionGater)
  about each authenticated peer. The list itself would still be ours.
- The wire format breaks: all nodes upgrade together, and an old node fails
  without a clear version error.
- Tests that speak the raw handshake have to speak TLS. What they check stays.
- `peer.Identity` has to produce the certificate, or act as a `crypto.Signer`,
  so that the private key still does not leave the package.
- Closing has to be reworked. `hangUp` interrupts a write with a deadline, and in
  TLS [that corrupts the stream](https://pkg.go.dev/crypto/tls#Conn.SetWriteDeadline):
  in a trial with TLS under the current adapter, `TestCloseIsCleanForThePeer`
  failed. `Close` and `CloseWrite` also send an alert, which can wait 5 seconds
  for a peer that does not read, and today both run under the transport's mutex.
- `crypto/tls` reports a connection cut between two TLS records as a plain
  `io.EOF`. A cut between frames keeps looking like a clean close, as today.
- We still have no NAT traversal, relays or multiplexing.
- The loopback connection to the Python worker stays plain.

## Revisit when

- Peers have to connect across NATs without a forwarded port or a VPN. Then
  `go-libp2p` is evaluated again, for reachability.
- Another trigger of ADR-0002 fires: discovery, multiplexing, or about 20 peers.
- TLS turns out to be a visible part of the time per token in `bench`.
