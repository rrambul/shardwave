# 001 — GPT-2: what the KV cache saves and what the split costs

## Setup

- **Machine:** one Mac (Apple M4, 24 GB, macOS 27.0). Coordinator and serving
  node are two processes on it, connected over loopback. **There is no real
  network in these numbers.**
- **Code:** base commit `9fed70f` plus an uncommitted working tree.
- **Versions:** Go 1.27.5, Python 3.13.18, PyTorch 2.15.0.
- **Model:** GPT-2 124M, F32, on MPS, greedy.
- **Split:** `gpt2/0:6` on the coordinator, `gpt2/6:12` on the other node. The
  baseline is `gpt2/0:12` in one worker of the coordinator.

## Hypothesis

Written before the benchmark ran. Known from earlier smoke runs: the split
model's logits were identical to the baseline's over 32 tokens. Everything else
here is a guess.

1. **Correctness.** Split and unsplit logits stay bit-identical over 256
   tokens, with and without the cache: the same kernels run in the same order,
   and F32 tensors cross the wire unchanged.
2. **Cache.** The activation between the stages is 3072 bytes per token with
   the cache. Without it, it grows by 3072 bytes with every token, to about
   800 kB at token 256. The time per token is flat with the cache and grows
   without it, so the cache is at least twice as fast at 256 tokens.
3. **Split.** With the cache, the split adds 1 to 2 ms per token to the
   baseline: one more loopback round trip to a worker, two frames between nodes,
   and one more wait for the GPU.
4. **Overhead.** With the cache, between 10% and 20% of the time per token, so
   close to the 15% line of ADR-0003. Without the cache the share is lower,
   because compute grows faster than copying.
5. **Logits.** The last stage returns 50257 floats, 201028 bytes, per token: 65
   times the cached activation. With the cache they are most of the traffic.

## Results

Run on 2026-12-23 with `shardwave bench`, which interleaves the repetitions of
all configurations and compares the logits of the warm-up run. Raw data and the
script are in `001-gpt2-cache-and-split/raw/`, not in the repository.

**These are the second set of numbers.** In the first, `bench` sent the tokenizer
requests of the baseline and of the split model to either one's worker at
random. That is fixed and everything was run again. The Mac was also quieter the
second time, and that mattered more: the hop test below, which the bug could not
touch, went from 13.4% overhead to 7.9%. The first set had 13.7–14.6% for two
nodes with the cache, so **the load on the machine moves these numbers more than
most of what we compare.** It was still not idle: a test runner and a virtual
machine used one to two of its ten cores.

### Correctness

| Comparison | Steps | Same tokens | Largest logit difference |
|---|---|---|---|
| Split vs one worker, with cache | 256 | yes | 0 |
| Split vs one worker, without | 256 | yes | 0 |
| The same with prompts of 244, 493 and 868 tokens | 24 each | yes | 0 |

### 256 tokens after a 5-token prompt

Range over three runs of five repetitions each. Times are the median per token
after the prefill.

| | Tokens/s | ms per token | p95 | Compute, ms | Overhead share |
|---|---|---|---|---|---|
| One worker, no cache | 61.4–63.8 | 15.4–15.8 | 22.4–23.7 | 15.0–15.4 | 2.1–2.3% |
| One worker, cache | 132.1–134.0 | 7.4 | 8.7–9.4 | 7.0–7.1 | 3.8–4.1% |
| Two nodes, no cache | 51.5–52.9 | 18.2–19.1 | 24.9–26.9 | 16.8–17.7 | 6.8–7.4% |
| Two nodes, cache | 106.7–115.0 | 8.4–9.6 | 11.0–16.8 | 7.7–8.8 | 7.4–9.2% |

*Overhead* is everything that is not computing: framing, copies, loopback,
scheduling, and the round trip that turns tokens into text. The share is over
total time, so slow outliers count. From the medians alone it is 6.8–7.2% for
two nodes with the cache.

### Bytes per token

| Hop | Cache | No cache, first → last token |
|---|---|---|
| Coordinator → stage 0 (loopback to the worker) | 8 | 48 → 2080 |
| Stage 0 → coordinator (loopback to the worker) | 3072 | 18432 → 798720 |
| Coordinator → stage 1 (between nodes) | 3072 | 18432 → 798720 |
| Stage 1 → coordinator (between nodes), logits | 201028 | 201028 |

Without the cache each token adds 3072 bytes to the activation.

### Time per token against length

One run per prompt, 24 tokens generated, 8 repetitions. Median ms per token. The
prompts are the first 1000, 2000 and 3598 bytes of the committed north star.

| Sequence | Activation without cache | Two nodes: no cache | cache | One worker: no cache | cache |
|---|---|---|---|---|---|
| ~256 | 0.79 MB | 26.5 | 8.8 | 23.9 | 7.9 |
| ~505 | 1.55 MB | 46.5 | 9.0 | 43.6 | 8.0 |
| ~880 | 2.70 MB | 83.2 | 10.3 | 78.4 | 8.9 |

The overhead share of two nodes falls from 6.9% to 5.3% without the cache as the
sequence grows, and stays at 6.7–7.7% with it.

### What the hop between nodes adds

One run, 256 tokens, with the cache. Both rows run the same two stages in two
workers; only the place of the second one differs.

| Second stage | ms per token | Its overhead, ms | Overhead share |
|---|---|---|---|
| Worker of the coordinator | 8.2 | 0.19 | 5.5% |
| Worker of the other node | 9.6 | 0.46 | 7.9% |

## What we learned

| Hypothesis | Verdict |
|---|---|
| 1. Bit-identical logits | Held |
| 2. Flat with cache, at least twice as fast at 256 tokens | Held: 3 times at ~256, 8 times at ~880. Over the whole generation from 5 tokens it is about 2 times |
| 3. The split adds 1 to 2 ms | About right: 0.9 to 2.2 ms |
| 4. 10 to 20% overhead with the cache | **Too high:** 7.4 to 9.2%. The first, busier set was inside the range |
| 4. A lower share without it | Held, by little |
| 5. Logits are most of the traffic | Held: 98% of the bytes between the nodes |

- **Most of what the split costs is not the relay.** Compute itself went up by
  0.6 to 1.7 ms per token: two passes of six layers take longer than one of
  twelve. Our guess is one more GPU submission and wait per token; we did not
  test that. No change to the relay gets this time back.
- **ADR-0003's 15% line is not reached on loopback.** One worker without any
  split is at about 4%, and the hop between nodes adds about 2.4 points. A busy
  machine nearly doubled the share, so compare runs only if they were made under
  the same load.
- **The logits are the thing to shrink, not the activation.** They are 65 times
  its size. Sampling on the last stage would replace 201028 bytes by 8. On a
  1 Gbit/s link those bytes take 1.6 ms (calculated, not measured), more than the
  0.27 ms that the hop between nodes adds here.
- **`bench` cannot tell the relay from the network.** Its overhead includes
  both, which does not matter on loopback and will on a LAN. There the share can
  pass 15% because of the wire alone, which direct worker connections would not
  fix.
- **A bug in `bench`.** The first run gave a prefill of 507 ms without the cache
  and 15 ms with it, for the same work. The workers had been idle while the
  other placement was measured, and the first request after that is slow. `bench`
  now runs one unmeasured token first. 12–14 against 9–10 ms remains
  for the split model, so do not compare prefills across rows. A real user pays this
  cost after every pause; we have not looked into its cause.

**Still to do:** the same run between the Mac and the PC. Nothing here says what
a LAN costs. Since 2026-12-28 the last stage picks the token at temperature 0 and
returns 8 bytes, also in `bench`, so measure one Mac again before comparing.
