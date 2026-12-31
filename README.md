# Shardwave

Open-source, decentralized P2P system for running AI models too large for a
single GPU across multiple independent machines, via distributed model
inference. The [project page](https://rrambul.github.io/shardwave/) shows how it
works; its source is in [`site/`](site/).

**Early and experimental.** Shardwave is developed in the open under the
[MIT license](LICENSE), and [contributions are welcome](CONTRIBUTING.md). The
[North Star](docs/NORTH_STAR.md) says what we are building, why, and what comes
next.

**Status:** GPT-2 124M and SmolLM2-135M run split across nodes, with and
without a KV cache, and produce the same greedy text as the unsplit model. This
has been run and [measured](#documents) between processes on one Mac.
SmolLM-1.7B runs split there too, with a KV cache in `bf16`. Still to be
done: the run [across two machines](#across-two-machines), and with it the
numbers for a real network and a pulled cable.

## Quick start

Needs Go 1.27 and [uv](https://docs.astral.sh/uv/). Run everything from the
root of the repository, where the node finds `python/`.

```sh
make sync-python   # PyTorch and the rest of the worker's environment
make demo          # GPT-2 in two halves; the first run downloads the weights
```

Two nodes that find each other, one per terminal. Stop one and watch the other:

```sh
make run-a
make run-b
```

A model whose second half is on another node:

```sh
bin/shardwave node --listen 127.0.0.1:7001 --serve gpt2/6:12
bin/shardwave generate --stages gpt2/0:6@local,gpt2/6:12@127.0.0.1:7001 \
  --prompt "The capital of France is"
```

## Commands

- `shardwave node` joins the mesh and serves the stages in `--serve`, if any.
- `shardwave generate` streams text to stdout and prints timings to stderr.
- `shardwave bench` takes the same `--stages`, measures with and without the KV
  cache, and writes JSON to stdout. `--baseline gpt2/0:12@local` measures a
  second placement and compares the logits with it.
- `shardwave split` works out the ranges for machines with different amounts of
  memory and prints the `--serve` and `--stages` values to copy.

`shardwave <command> -h` lists the flags. A stage is `model/first:end`, a
half-open range of layers. Models: `gpt2` (12 layers), `smollm2` (30),
`smollm-1.7b` (24), and `matmul` (test function, any one layer such as
`matmul/0:1`; only for `node`).

`smollm-1.7b` is the largest: 6.8 GB of downloads in two files, and as much
memory in `f32`. A node fetches only the files that hold its layers, and
[`--dtype bf16`](#half-the-memory) halves the memory.

All nodes need the same version of shardwave. At temperature 0, the default, the
last stage picks the token and returns 8 bytes instead of a score for every token
(201,028 bytes for `gpt2`). A node of another protocol version is refused when it
connects, with an error that says so. `bench` measures the same way; only
its warm-up fetches the scores, to compare them.

### Splitting by memory

Give `split` the number of layers and the memory of each machine, in stage order
and all in the same unit:

```sh
$ bin/shardwave split --model gpt2 --layers 12 --memory local=24,192.168.0.7:7001=12
node at 192.168.0.7:7001: --serve gpt2/8:12
generate or bench: --stages gpt2/0:8@local,gpt2/8:12@192.168.0.7:7001
```

The layers are split in proportion to the memory, and every machine gets at
least one. Two things are not considered: how fast each machine is, and the token
embedding, which the first and the last stage hold on top of their layers.

### Half the memory

`--dtype bf16` on `node`, `generate` and `bench` keeps the weights and the KV
cache of local stages in bfloat16, with 2 bytes per number instead of 4. The
default is `f32`. Each process decides for its own stages, so give the flag to
all of them:

```sh
bin/shardwave node --listen 127.0.0.1:7001 --serve smollm2/15:30 --dtype bf16
bin/shardwave generate --stages smollm2/0:15@local,smollm2/15:30@127.0.0.1:7001 \
  --prompt "The capital of France is" --dtype bf16
```

The weights of `smollm2` take 269 MB instead of 538 MB. Messages between stages
stay 32-bit, so they are as large as before. On one Mac, five prompts of 256
greedy tokens gave the same text split and unsplit. That text is often not the
one of `f32`, and `matmul` has only `f32`.

### Finding nodes on the local network

With `--mdns`, a node announces itself on the local network and connects to the
nodes it finds there, so nobody has to type an address into `--peers`. Start it
like this on each machine:

```sh
bin/shardwave node --mdns --listen 0.0.0.0:7000 --key .shardwave/node.key
```

It is off by default, and it needs a `--listen` address that other machines can
reach. The node asks again every 10 s, so it also finds nodes that start later.
It stops dialling a node that is gone and no longer answers. `--peers` still
works, alone or together with `--mdns`.

This uses multicast DNS over IPv4. The announcement holds the node's ID, address
and port, and anybody on the network can ask for it. The firewall has to let in
UDP port 5353 as well as the port in `--listen`. The node announces itself only
on the network adapters that are on when it starts, so restart it after you add
one or turn one on. `generate` and `bench` do not look for nodes: they take the
addresses in `--stages`.

### When something fails

`generate` keeps going when a stage is lost in mid-text: it runs the prompt and
the tokens so far through all stages again and continues. The final text is the
one an undisturbed run would have given, except in the rare case that two tokens
are so close that rounding decides: the logits after such a prefill differ by
about 1e-4. [Tests](cmd/shardwave/recovery_test.go) kill and suspend real
processes and compare the text. All this is about `f32`: with `--dtype bf16`
rounding is much coarser, and a recovered text often continues differently.

| What happens | What the node or `generate` does |
|---|---|
| A Python worker dies | starts it again, after 1 s at first and at most 30 s |
| A Python worker hangs | kills it after `--stage-timeout` (default 60s) without an answer, then the same |
| A restarted Python worker hangs while loading | kills it after `--restart-timeout` (default 1m) without being ready, then starts it again. Set the flag on `node` or `generate`, whichever runs the worker. The first start has no limit because it may download the weights |
| A node dies or goes silent | `generate` dials the same address until a node answers there, or goes on at the next one if the stage has [several](#a-second-node-for-a-stage); silence is noticed after 6 s |
| A peer in `--peers` is lost | `node` dials it again until it answers |
| A peer found with `--mdns` is lost | the same, but only for as long as it answers on the network |

`generate --retry-for` (default 2m, 0 turns recovery off) is how long it tries,
from the first failure since the last progress. Then it exits with 1 and keeps
the text so far. It must be longer than the time to load the stage again.
`generate --stage-timeout` applies to local workers; an answer from a node may
take twice as long, so that the node can report its own worker first. Raise the
limit on both sides if one request, such as a long prefill, can take longer than
a minute.

Not recovered:

- the loss of `generate` itself, which holds the only copy of the text;
- a stage that comes back at an address that is not in `--stages`: nothing looks
  for a replacement;
- a stage without any node that answers when `generate` starts, or a local worker
  that does not start: both fail at once. If the node answers and only its worker
  is down, `generate` keeps trying as above;
- `bench`, which never retries, because a recovery would spoil the measurement.

Without a KV cache (`--no-cache`, and half of `bench`) a split model sends the
whole sequence at once, and a message holds at most 16 MiB. For `smollm2` that is
7281 tokens, less than its context of 8192. With a cache, a long prompt is sent
in parts that fit.

Peers prove who they are when they connect, and nothing after that is protected:
traffic is **neither encrypted nor authenticated**, and whoever sits between two
nodes can read and change it. A node also runs its stages for any peer that can
reach it. Use it on a network you trust.

Nobody signs what `--mdns` finds either, so any machine on the network can pose
as a node. The node only connects to it, which gives it nothing that a peer that
can reach the port does not have already.

#### A second node for a stage

A stage can have several addresses, joined by `+`. Each node must already serve
the stage, with the same `--dtype`, or the text can change when the stage moves:

```sh
bin/shardwave generate --prompt "The capital of France is" \
  --stages gpt2/0:6@local,gpt2/6:12@192.168.0.7:7001+192.168.0.8:7001
```

- `generate` prefers the first address. When a request there fails in a way that
  is retried, the next try goes to the next address, round and round, until
  `--retry-for` ends. It stays on the address that works and does not go back.
- This also happens when only the worker of the node is down, although the node
  starts it again.
- At the start, one address that answers is enough. `generate` logs a warning for
  each of the others. One that is switched off can delay the start, and each later
  try there, by 5 s.
- A node that turns out not to serve the stage is passed over, with a warning. If
  the other addresses fail too, the error names that node and the stage. If no
  node serves the stage, `generate` stops at once. A second node is not asked
  until it is needed, so check its `--serve` yourself.
- `local` cannot be combined with other addresses, and `bench` refuses several,
  because it never moves a stage.

## Across two machines

Not run yet ([#1](https://github.com/rrambul/shardwave/issues/1)). `MAC` and `PC`
stand for the two LAN addresses.

On the Mac, run `make windows`. Copy `dist/shardwave.exe` and the `python`
directory without its `.venv` into one folder on the PC, such as
`C:\shardwave`. Then, in PowerShell on the PC:

```powershell
# Once, in an administrator window. The network must be set to Private.
New-NetFirewallRule -DisplayName shardwave -Direction Inbound -Action Allow -Protocol TCP -LocalPort 7001 -Profile Private

cd C:\shardwave
.\shardwave.exe node --listen 0.0.0.0:7001 --key .shardwave\pc.key
```

On the Mac. Both sides should log `peer connected` with the other's ID:

```sh
make build
bin/shardwave node --listen 0.0.0.0:7000 --peers PC:7001 --key .shardwave/mac.key
```

Then stop both nodes and split a model. On the PC:

```powershell
winget install astral-sh.uv    # then open a new window
cd C:\shardwave
uv sync --project python
uv run --project python python -c "import torch; print(torch.cuda.get_device_name())"
.\shardwave.exe node --listen 0.0.0.0:7001 --key .shardwave\pc.key --serve gpt2/6:12 --device cuda
```

On the Mac, once the PC logs `listening`:

```sh
bin/shardwave generate --stages gpt2/0:6@local,gpt2/6:12@PC:7001 --prompt "The capital of France is"
bin/shardwave bench --stages gpt2/0:6@local,gpt2/6:12@PC:7001 --baseline gpt2/0:12@local \
  --prompt "The capital of France is" > bench.json
```

## Development

- `make check` — vet, lint, Go tests with `-race`, 90% coverage per package.
- `make check-python` — lint and tests of the worker, 90% coverage.
- `node site/build.mjs` — build the project page into `site/dist` with Node.js 24,
  the version used by the publishing workflow. No extra packages are needed.

The [Go style guide](docs/GO_STYLE.md) covers the rules checked in review.

No test downloads weights: those that run a model make a tiny random one. Go
tests that need the Python environment skip without it and say so.

## Shape

- **Go** — the node: identity, discovery, transport, peer table, orchestration.
- **Python + PyTorch** — the execution worker, behind a boundary the Go node
  controls.
- Two machines, two architectures, one LAN: an Apple M4 Mac and a Windows PC
  with an RTX 5070.

## Documents

- [Contributing](CONTRIBUTING.md) — how to pick an issue, check a change and open
  a pull request.
- [North Star](docs/NORTH_STAR.md) — what we are building, why, the
  architecture, and the roadmap.
- [Architecture Decision Records](docs/adr/) — contested decisions and when to
  revisit them.
- [Experiments](docs/experiments/) — measured results, so far on one Mac over
  loopback:
  - [001](docs/experiments/001-gpt2-cache-and-split.md) — GPT-2: what the KV
    cache saves and what the split costs.
  - [002](docs/experiments/002-losing-a-stage.md) — a stage that dies or hangs in
    mid-generation: how it was noticed, what is lost, what resuming needs.
  - [003](docs/experiments/003-smollm2-split.md) — SmolLM2-135M, the same
    measurements.

## Roadmap at a glance

| Sprint | Outcome |
|---|---|
| 001 | Two Go nodes: authenticated handshake, liveness, graceful shutdown, across the LAN |
| 002 | The Go ↔ Python boundary: a matmul computed on one node continues on the other |
| 003 | GPT-2 split across two machines, layer-wise |
| 004 | KV cache, benchmarks, and what breaks when you pull the cable |
| 005 | Graduate to a modern small model |
| 006 | A generation survives a stage that dies or hangs |

## License

[MIT](LICENSE)
