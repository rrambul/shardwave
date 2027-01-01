# Shardwave — North Star

> Build an open-source, decentralized P2P system that lets AI models too large
> for a single GPU execute collaboratively across multiple independent machines
> through distributed model inference.

This document is the source of truth for *what we are building and why*. It
changes rarely and deliberately. Decisions that were contested or that we
expect to revisit live in [`docs/adr/`](adr/). Measured results live in
[`docs/experiments/`](experiments/).

---

## 1. What Shardwave is

Shardwave pools heterogeneous computing resources across independently
operated devices to run AI inference collaboratively, without a centralized
compute provider.

Concretely: a model is partitioned layer-wise into **stages**; each stage runs
on a different machine; activations flow from one stage to the next over the
network until a token comes out the other end.

## 2. Why this exists

Many open models need more memory than one consumer GPU has, while the machines
that one person or a group of friends owns may have enough together. Shardwave
exists to let those machines run one model, in the open and without a central
provider.

What decides between two options, in this order:

1. **Correct and measured.** A split model gives the result of the unsplit one,
   and a claim about speed or recovery has an experiment behind it.
2. **Survives failure.** Machines disappear in the middle of a text. That is a
   normal case to design for, not an exception.
3. **Small enough to read.** Few parts and few dependencies, so that a new
   contributor can follow a token from one end to the other.

Shardwave is early and experimental. It is free software under the MIT license,
with no company and no plan for profit behind it.

It began as a way to learn distributed systems in Go. The first ADRs name
learning goals as reasons, and stay as they were written.

## 3. Horizons

### Horizon C — Trusted Mesh (now)

Devices we control, on a LAN we control. Validates networking, distributed
execution, and model partitioning without adversarial concerns. We build it
without assuming future peers will be trustworthy, but we do not build trust
machinery yet.

### Horizon B — Decentralized Inference (north star)

Independently operated, geographically distributed nodes contributing GPU
resources over the Internet. Everything in Horizon C should be *layerable*
toward this — identity, protocol versioning, and the transport boundary are
designed with it in mind.

### Not in the initial scope

GPU marketplaces, payments, tokenomics, trustless verification of inference,
and production-grade orchestration. These are real problems and may well
become Shardwave's problems at Horizon B — but none is attempted until the
pipeline works and is measured. Horizon C's design should not foreclose them;
Horizon C's effort should not be spent on them.

## 4. Priorities

- **Primary — Model parallelism.** Partition one model across machines.
  Layer-wise pipeline execution first.
- **Secondary — Request parallelism.** Distribute independent requests for
  throughput. Later; only after the pipeline works and is measured.

## 5. Architecture

The minimum architecture that gets from "two nodes talk" to "cross-machine
model-parallel inference" without overengineering the first step.

### Go is the brain

The Go node owns peer identity, discovery, connections, framing, liveness, the
peer table, and pipeline orchestration (routing activations between stages, and
resuming after one is lost). The user says which stage runs where, in
`--stages`. Python is an execution worker behind a boundary the Go node controls.

### Three ports, one protocol

```
                 ┌─────────────────────────── Go node ───────────────────────────┐
                 │                                                               │
  Discovery ────▶│  transport.Discovery ──▶ node (peer table, lifecycle, relay)  │
   (port)        │                               │                 ▲             │
                 │                               ▼                 │             │
                 │                      transport.Transport    executor.Executor │
                 │                           (port)                (port)        │
                 └───────────────────────────────┼─────────────────┼─────────────┘
                                                 │                 │
                                            transport/tcp      executor/python
                                            (adapter #1)       (adapter #1)
                                                 │                 │
                                             the network      Python worker
                                                               (PyTorch)
```

- **`protocol`** — framing (`[u32 len][u8 type][payload]`), message types,
  versioning, error semantics. Lives in the core. Knows nothing about
  transports. *This package, not the interface, is what keeps us
  implementation-agnostic.*
- **`transport.Transport`** (port) — message-oriented, addressed by logical
  `PeerID`, never by `ip:port`. Exposes connect/send/recv/events/close. Does
  **not** expose streams. Adapter #1: hand-rolled TCP (ADR-0002).
- **`transport.Discovery`** (port) — returns addresses to hand to
  `Transport.Connect`. Adapter #1: static list from flags. Adapter #2: mDNS.
- **`executor.Executor`** (port) — `Execute(ctx, Request) (Response, error)`
  and `Release(ctx, Session) error`. A request names the session, the stage and
  the position in the KV cache, and carries one tensor; a response carries one
  tensor and the compute time. A stage on another node is an `Executor` too, so
  the pipeline does not know where a stage runs. Adapter #0: a Go mock (matmul)
  so the node is testable with no Python. Adapter #1: a Python subprocess over
  loopback TCP (ADR-0003).

### Activation path

```
coordinator ──▶ stage 0 ──▶ coordinator ──▶ stage 1 ──▶ coordinator ──▶ token
```

The node that generates is the **coordinator**, and every hop goes through it
(hub and spoke): it sends a stage its input and gets the output back. A stage
on another node adds `Transport ──▶ node ──▶ Executor` and the way back. Nodes
that serve stages need not know each other, and one place sees every timing and
every byte. The cost is that an activation between two remote stages crosses
the network twice.

Tokenization belongs to the model, so it lives in the Python worker that has
layer 0, as the stages `<stage>/encode`, `<stage>/decode` and `<stage>/eos`.
Every worker also answers `<stage>/device`, so that `bench` can record where a
stage really ran.

At temperature 0 the last stage picks the token itself: `<stage>/next` runs the
same layers on the same KV cache as `<stage>`, and returns the most likely token,
8 bytes, instead of the logits. Above temperature 0, and when `bench` compares
logits, they still travel and `pipeline` in Go picks the token. That is where the
random state lives, and recovery depends on it.

Go relays activations. The control/data-plane split that real systems
converge on is deliberately deferred (ADR-0003). On loopback the overhead stayed
under the 15% line set there; the run over a LAN decides.

### Ports-and-adapters guardrails

This pattern inflates if unattended. Rules:

1. Message types, framing, and versioning live in `protocol`, not in adapters.
   Adapters move `[]byte`.
2. No streams in the transport port. Multiplexing is an adapter-internal
   concern when it arrives, or an ADR-0002 trigger.
3. No contract-test suite for adapters that do not exist. Tests target the
   port using adapter #1; when adapter #2 appears, the same tests run against
   it.
4. One adapter per port until a trigger fires. Zero speculative adapters.

## 6. Stack

| Layer | Choice | Notes |
|---|---|---|
| Core, networking, orchestration | **Go** | Standard library first. No libp2p until an ADR-0002 trigger fires. |
| Model execution | **Python + PyTorch** | Subordinate to the Go node, which talks to it over loopback only. Downloads the weights from Hugging Face itself. |
| Coordination runtime | **None beyond Go** | Elixir/OTP considered and rejected — ADR-0001. |

Tooling: `uv` for Python, a `Makefile` for builds and checks, `GOOS=windows`
cross-compilation for the PC.

## 7. Test bed

Horizon C is to be tested on two real machines, two architectures, one LAN, not
simulated. So far every split model ran on one machine
([#1](https://github.com/rrambul/shardwave/issues/1)).

| Machine | Chip / GPU | Memory | Target | PyTorch backend |
|---|---|---|---|---|
| Mac | Apple M4 | 24 GB unified | `darwin/arm64` | MPS (or CPU) |
| Windows PC | RTX 5070 (Blackwell, `sm_120`) | 12 GB VRAM | `windows/amd64`, **native, not WSL2** | CUDA, versions in `python/pyproject.toml` |

WSL2 is excluded because its virtual NAT breaks inbound LAN connections and
mDNS — the exact things under test. Native Windows is also *more*
heterogeneous, which is a feature.

## 8. Roadmap

Sprints are scoped by the question they answer, not by calendar. Each ends with
something that runs and, from Sprint 004 on, something that is measured.

Sprints 001 to 006 are done on one machine. What they ask of two machines is not:
the handshake over the LAN (001), GPT-2 on the Mac and the PC (003), and the
benchmark and the pulled cable on a real network (004). That is
[#1](https://github.com/rrambul/shardwave/issues/1).

### Sprint 001 — P2P Foundation

Two Go nodes establish an authenticated connection and keep it alive.

**Done means:**

1. `shardwave node --listen :7000 --peers 127.0.0.1:7001` — two processes on
   the Mac.
2. **Identity** — each node generates or loads an ed25519 keypair;
   `PeerID = sha256(pubkey)`.
3. **Handshake** — exchange pubkeys, sign a nonce to prove ownership. Each side
   logs the other's PeerID. Not encryption; a trusted LAN does not need it yet.
4. **Framing** — `[u32 len][u8 type][payload]` in `protocol`. Types: `Hello`,
   `HelloAck`, `Ping`, `Pong`.
5. **Liveness** — ping every 2 s; three missed → `Disconnected` on
   `Transport.Events()`. Kill a node; the other notices within ~6 s.
6. **Peer table** — connected peers by PeerID with connect/disconnect
   transitions.
7. **Graceful shutdown** — Ctrl-C → `context` cancellation → every goroutine
   exits, nothing leaks.
8. **Tests** against the `Transport` port using `transport/tcp` on random
   ports: connect, send/recv round-trip, disconnect event fires.
9. **Cross-machine** — Go node on the Mac, `GOOS=windows` build on the PC,
   same handshake over the LAN. De-risks the Windows side before Sprint 003
   depends on it.

**Non-goals:** encryption, multiplexing, mDNS, reconnection/backoff, libp2p,
anything Python.

### Sprint 002 — The Boundary

The `Executor` port is born. Node A's Python worker computes `y = Wx`; node A
ships `y` to node B; node B's worker computes the next matmul. Also: the Go
mock executor, so Sprints 001–002 are testable with no Python installed.

Tensor payload format: small header (dtype, shape) + raw bytes,
safetensors-style. Never pickle.

### Sprint 003 — Model Parallelism POC

Replace the matmuls with real layers. **GPT-2 124M** in our own PyTorch
code, real weights, `transformer.h[0:6]` on one node and `h[6:12]` on the other.
Runs on CPU in seconds.

Deliberately **without a KV cache**: per-token activations are
`[1, seq_len, 768]` and grow with every generated token. You watch the transfer
grow. The fix is the first task of Sprint 004.

It is also meant to run between the Mac and the PC.

### Sprint 004 — Measure

1. Add a per-stage KV cache. Activations shrink to `[1, 1, 768]`. Measure the
   before/after. This is why KV-cache *placement* is on the hard-problems list.
2. Benchmark single-machine vs two-stage pipeline: correctness (identical
   logits), tokens/s, latency per token, bytes per token, relay overhead as a
   fraction of per-token latency.
3. Pull the network cable mid-generation. Document exactly what state is lost
   and what would be needed to resume. This is where Sprint 005+ fault
   tolerance gets its requirements.

Relay-overhead number feeds the ADR-0003 revisit.

### Sprint 005 — Graduate the model

Move from GPT-2 to a modern small model (SmolLM2 / Qwen2.5-0.5B / Llama-3.2-1B
class — RoPE, GQA). It became SmolLM2-135M
([experiment 003](experiments/003-smollm2-split.md)), in our own PyTorch code for
the Llama architecture.

### Sprint 006 — Recovery

A generation survives the failures that
[experiment 002](experiments/002-losing-a-stage.md) could only report.

**Done means:**

1. **Time limit** — a stage request may take 60 s by default. A worker that
   answers nothing for that long counts as hung.
2. **Supervision** — a Python worker that dies or hangs is started again, with
   a delay that doubles from 1 s to 30 s.
3. **Reconnection** — nodes dial lost peers again, and the coordinator dials
   the address of a lost stage.
4. **Resuming** — the coordinator prefills the prompt and the tokens so far in a
   new session and goes on. The final text is that of an undisturbed run, also
   at a temperature above 0, unless rounding decides between two tokens.
5. **Tests** on real processes that are killed and suspended in mid-generation.

**Non-goals:** choosing another node for a lost stage, replicated caches,
surviving the loss of the coordinator.

### Next — A model that needs two machines

Half precision, uneven splits and spare nodes work. What is missing is in
[#3](https://github.com/rrambul/shardwave/issues/3), beginning with weights that
are split over several files
([#36](https://github.com/rrambul/shardwave/issues/36)). The run over a real
network is [#1](https://github.com/rrambul/shardwave/issues/1).

### Future (unordered, pulled in by need)

finding another node for a lost stage by itself (`--stages` can name several) ·
splitting by the speed of each machine, not only its memory · request
parallelism · CUDA on the PC ([#2](https://github.com/rrambul/shardwave/issues/2)) ·
encryption ([#7](https://github.com/rrambul/shardwave/issues/7), ADR-0004) ·
libp2p adapter when an ADR-0002 trigger fires · untrusted WAN participation
(Horizon B) · dashboard.

## 9. Engineering principles

- Build incrementally and validate assumptions experimentally.
- Prefer minimal implementations over premature infrastructure.
- Keep networking, execution, discovery, and scheduling conceptually separate —
  the directory layout *is* the architecture diagram.
- Start in a trusted environment without assuming future peers are trustworthy.
- Treat WAN latency, activation transfer, KV-cache placement, and partial
  failure as the research, not as implementation details.
- Lock-in is cheap here; abstraction-for-swappability is paid daily. Write
  zero speculative adapters.
- Maintain this document, ADRs, and measured experimental results in the
  repository. An ADR has a **Revisit when** section. An experiment has numbers
  or it is not an experiment.

## 10. Hard problems we are walking toward

Named honestly so nobody is surprised.

| Problem | Why it is hard | When it bites |
|---|---|---|
| Per-token round trips | Pipeline inference needs one network traversal per stage per token. Over WAN this is the physics, not the implementation. | Sprint 004 (LAN), Horizon B (WAN) |
| Activation size and KV-cache placement | Without a cache, activations grow with sequence length. With one, each stage holds state that is lost if the stage dies. | Sprint 003 → 004 |
| Partial failure | A dead stage mid-generation loses its KV cache. Resuming requires replicated state or recomputation. Supervision does not restore tensors. Sprint 006 recomputes; that gets expensive with long texts and large models. | Sprint 004 → 006+ |
| Heterogeneous scheduling | MPS vs CUDA, 24 GB vs 12 GB, different throughput per layer. Even stage splits are wrong. | Sprint 005+ |
| Trust, verification, incentives | How do you know a stranger ran the right layers? Open research. | Horizon B — deferred, not foreclosed |

## 11. Decisions

Recorded as ADRs (contested, or expected to be revisited):

- [ADR-0001 — Go core, not Elixir/OTP](adr/0001-go-core-not-elixir.md)
- [ADR-0002 — Hand-rolled transport behind a port](adr/0002-hand-rolled-transport-behind-port.md)
- [ADR-0003 — Go relays activations; no control/data split yet](adr/0003-go-relays-activations.md)
- [ADR-0004 — TLS 1.3 inside the TCP adapter](adr/0004-tls-inside-the-tcp-adapter.md) (proposed)

Small decisions not worth an ADR:

- Local Go↔Python IPC is loopback TCP, not Unix sockets (Windows portability;
  same framing; nothing measurable lost).
- Windows node runs natively, not under WSL2.
- `internal/` for all Go packages — nobody imports this as a library.
- MIT license.

## 12. Open questions

Carried forward; answered by experiments, not by discussion.

- What is the minimum state that must be checkpointed to resume a pipeline
  after a stage dies — and where does it live? *The tokens so far, and for a
  temperature above 0 the state of the sampler. The coordinator already has
  both; the price is one prefill
  ([experiment 002](experiments/002-losing-a-stage.md), Sprint 006). Still open:
  a coordinator that dies, and models whose prefill is expensive.*
- Where should the KV cache live when a stage can move between machines?
- At what point does request parallelism matter more than deeper pipelines?
- What does the relay cost (ADR-0003) actually look like as a fraction of
  per-token latency on a LAN? *On loopback all overhead together is 7–9%
  for GPT-2, of which the hop between nodes is about 2.4 points
  ([experiment 001](experiments/001-gpt2-cache-and-split.md)). The LAN is not
  measured yet.*
- How does a node notice that its worker hangs? *It answers pings either way, so
  only a time limit on requests can tell: 60 s by default, counted from the
  worker's last answer (Sprint 006). Still open: a limit that suits both one
  token and the prefill of a large model.*
