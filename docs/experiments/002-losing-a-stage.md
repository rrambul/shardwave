# 002 — Losing a stage in mid-generation

## Setup

- **Machine:** one Mac (Apple M4, 24 GB, macOS 27.0). Coordinator and serving
  node are two processes on it, connected over loopback. **The cable was not
  pulled:** there is none. A node suspended with `kill -STOP` is the nearest
  local stand-in, because it goes silent without closing its connection.
- **Code:** base commit `9fed70f` plus an uncommitted working tree.
- **Model:** GPT-2 124M on MPS, greedy, KV cache on. `gpt2/0:6` on the
  coordinator, `gpt2/6:12` on the other node.
- **Procedure:** `generate --max-tokens 900`; after 400 characters of output,
  send the signal; record when the coordinator logs the loss and when it exits.

| Case | Signal | Runs |
|---|---|---|
| Node dies | `kill -9` to the serving `shardwave` process | 5 |
| Worker dies | `kill -9` to its Python worker, node survives | 5 |
| Node goes silent | `kill -STOP` to the serving `shardwave` process | 5 |
| Worker goes silent | `kill -STOP` to its Python worker, node survives | 2 |

## Hypothesis

Written before these runs. Known from earlier smoke runs: an idle node notices
a killed peer within milliseconds and a suspended one after 4.8 s, and
`generate` keeps the partial text and exits with 1.

1. **Node dies:** reported within 50 ms, because the kernel closes the socket.
2. **Worker dies:** also within 50 ms, but as an error of the stage, not of the
   connection. The node stays up and refuses further requests for the stage.
3. **Node goes silent:** 4 to 6 s. Silence counts from the last message and the
   limit is three intervals of 2 s, which includes a ping sent just before.
4. **Worker goes silent:** never reported. The node still answers pings, and
   nothing limits how long an `Execute` may take.
5. **State:** the lost stage takes only its KV cache with it. The coordinator
   has the prompt and every token, so running those through the pipeline again
   gives the same continuation, for the price of one prefill.

## Results

Run on 2026-12-23. The signal came after 85 generated tokens. Times are from the
signal, as a range over all runs. Raw data and the scripts are in
`002-losing-a-stage/raw/`, not in the repository.

| Case | Generation stops | `generate` exits, status 1 | Error names |
|---|---|---|---|
| Node dies | 5–14 ms | 34–40 ms | stage and peer: `peer is not connected` |
| Worker dies | 16–23 ms | 40–67 ms | stage and peer: `worker exited: ... connection reset by peer` or `EOF` |
| Node goes silent | 6.00 s | 6.03–6.04 s | stage and peer: `peer is not connected`; the line before says `peer silent for 6s` |
| Worker goes silent | **not within 30 s** | never | nothing, on either side |

- Between stopping and exiting, 25 to 45 ms pass while `generate` closes its own
  worker.
- **Partial text** was kept in all 15 failed runs and was a prefix of the text
  of an undisturbed run.
- **Node dies:** its Python worker was gone when `generate` exited, at most
  40 ms after the signal.
- **Worker dies:** the node stays connected and logs `stage is down until the
  node is restarted`. The next `generate` fails with the same error.
- **Node goes silent:** once continued, the node notices the lost connection at
  once and stays up. It logs the disconnect, and in some runs also the answer
  that it could no longer deliver.
- **Worker goes silent:** after 30 s we continued it, and the generation went on
  to its 900 tokens with the correct text. The coordinator and the node logged
  nothing in between.

### What is lost

| State | Where it lives | Lost with the stage? |
|---|---|---|
| KV cache of layers 6–11 | the stage's worker | yes: 36864 bytes per token, 3.3 MB at 89 cached tokens |
| Activation in flight | network and worker | yes, one step |
| KV cache of layers 0–5 | the coordinator's worker | no, but `generate` exits and drops it |
| Prompt and generated tokens | the coordinator | no: 8 bytes per token, 720 bytes for all 90 |

The sizes are calculated from the shapes.

### Resuming by hand

There is no recovery code. We restarted the stage where needed and ran
`generate` with the prompt plus the text so far.

| Check | Same text as undisturbed |
|---|---|
| After each of the 15 failures, 100 more tokens | 15 of 15 |
| Four other prompts, cut after 5, 15, 30 and 45 of 64 tokens | 16 of 16 |

The second check is the stronger one: by the time of the signal, the text of the
first had started to repeat itself. Prefilling the 90 tokens took 118 to 342 ms
in freshly started workers. In warm ones, 868 tokens take 83 ms
([001](001-gpt2-cache-and-split.md)).

## What we learned

| Hypothesis | Verdict |
|---|---|
| 1. Node dies: reported within 50 ms | Held |
| 2. Worker dies: within 50 ms, as a stage error, node stays up | The kind of error held. The generation stopped in time, but the message took up to 66 ms |
| 3. Node goes silent: 4 to 6 s | **Wrong in detail:** always 6.0 s. In mid-generation the last message is only milliseconds old, so the full limit runs. The 4.8 s seen before were between idle nodes |
| 4. Worker goes silent: never reported | Held for the 30 s we waited |
| 5. The tokens are enough to resume | Held for greedy text |

- **What resuming needs:** the token list, a healthy node with the same layers,
  and a new session at position 0 on every stage. A temperature above 0 also
  needs the sampler's random state. All of it but the node is already on the
  coordinator, so for a model of this size nothing has to be checkpointed.
  Losing the coordinator itself loses everything.
- **What is missing**, as requirements for later work: a pipeline that can
  replace a stage, a node that restarts a dead worker, and a way to choose the
  replacement.
- **A live node does not mean a live stage.** Pings are answered by Go, not by
  the worker, and `Execute` has no time limit. This is the one failure here that
  nobody would notice. The fix needs a decision first: what limit suits both a
  long prefill and one token.
- **What a real cable would change.** A suspended process still has a kernel
  that accepts bytes; a pulled cable does not. We expect the same 6 s, because
  the limit counts what is received, and both sides would notice instead of one.
  That is not measured.

**Still to do:** pull a real cable between the Mac and the PC.

## Later: the gaps are closed

Note of 2026-12-23, after [Sprint 006](../NORTH_STAR.md#sprint-006--recovery).
Everything above describes the code before it.

| Gap | Closed by |
|---|---|
| `Execute` has no time limit, so a silent worker is never reported | `--stage-timeout`, 60 s by default (`internal/executor/python`, `internal/pipeline`) |
| A dead worker stays down until the node is restarted | `python.Supervise` |
| A lost node is not dialled again | `node.At`, and `node --peers` |
| There is no recovery code, so resuming is by hand | `Options.RetryFor` in `internal/pipeline`, `generate --retry-for` |

`cmd/shardwave/recovery_test.go` repeats the four cases with tiny models and
compares the whole text with that of an undisturbed run, also at a temperature
above 0. It checks the text, not the times.

**What a prefill does not restore exactly.** On real GPT-2 weights the logits
after a recovery differ from the undisturbed ones by about 1e-4, on MPS and on
the CPU, while two undisturbed runs are identical. At temperature 1, with one
interruption in 100 tokens, that changed the text in 9 of 71 runs, because the
sampler walked through the cumulative probabilities of 50257 tokens. It now uses
the Gumbel-max trick: 0 of 73. A near tie between two tokens can still flip,
in greedy text too.

**How long the text pauses.** Note of 2026-12-28, at commit `674d352`: GPT-2 over
three nodes (`0:4`, `4:8`, `8:12`) and `generate`, all on the Mac with other
programs running. `kill -9` to the worker of `4:8` after 150 bytes of 300 greedy
tokens, 1396 bytes of text in every run. Seconds after the kill:

| Run | Refused at | Worker back | Text goes on | Same text |
|---|---|---|---|---|
| 1 | 0.01, 0.13, 0.34, 0.75, 1.56 | 2.0 | 3.4 | yes |
| 2 | 0.01, 0.11, 0.32, 0.74, 1.55, 3.22 | 3.5 | 6.8 | yes |
| 3 | 0.02, 0.13, 0.34, 0.75, 1.56, 3.20 | 5.0 | 6.8 | yes |

The text goes on 1.4 to 3.3 s after the worker is back, because the coordinator
is waiting for its next retry. An earlier run, timed only by its log, took 7.4 s
to restart the worker and about 12 s in all.

**With a shorter wait.** The same three runs later that day, on the same busy Mac,
after the longest wait between retries went from 5 s to 1 s:

| Run | Refused | Worker back | Text goes on | Same text |
|---|---|---|---|---|
| 1 | 5 times, last at 1.56 | 1.7 | 2.6 | yes |
| 2 | 6 times, last at 2.57 | 2.7 | 3.6 | yes |
| 3 | 8 times, last at 4.59 | 4.7 | 5.7 | yes |

The text now goes on about 1 s after the worker is back. The price is more
retries, and each runs the text again up to the lost stage. With a text of about
900 tokens that added 30 to 50 ms per retry here; it grows with the text and the
model. How long the worker takes to come back did not change.

Still open: finding a replacement that `--stages` does not name, and the real
cable.
