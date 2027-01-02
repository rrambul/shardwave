# Contributing

Shardwave is an open-source project at an early stage, and help is welcome. Read
the [North Star](docs/NORTH_STAR.md) first: it says what the project is for and
what it leaves out.

## Pick an issue

- [Good first issues](https://github.com/rrambul/shardwave/labels/good%20first%20issue)
  need no GPU, second machine or model download.
- Look for an assignee or an open pull request first. If there is none, comment on
  the issue to say that you are taking it.
- Some larger issues ask for a decision before code. Discuss it in the issue.
- For something that has no issue yet, open one before you write much code.

## Set up

| To change | You need |
|---|---|
| The Go code | The Go version in [`go.mod`](go.mod), `make`, and a C compiler such as `gcc` (needed on Linux and Windows by `make check` for the race detector; on Debian and Ubuntu, `sudo apt install build-essential`) |
| The Python worker | [uv](https://docs.astral.sh/uv/), then `make sync-python`. It downloads PyTorch, which is large on Linux and Windows |
| The project page in `site/` | Node.js 24, and no other packages |

Run every command from the root of the repository.

## Check your change

| You changed | Run |
|---|---|
| Go | `make check`, and `make fmt` to correct the format |
| Python | `make check-python` |
| The page | `node site/build.mjs`, then look at it with `python3 -m http.server --directory site/dist` |

- `make check` downloads the right version of the linter by itself.
- Go tests that start the real worker skip without the Python environment. CI runs
  them.
- On Windows without `make`, run `go vet ./...` and `go test ./...`, and for the
  worker `uv run --project python python -m pytest python/tests`. CI runs the
  linter and the coverage check. The worker has not been tried with an NVIDIA GPU
  yet ([#2](https://github.com/rrambul/shardwave/issues/2)).

## Write it

- A change in behaviour comes with a test that fails without it. The page has no
  automated tests, so add screenshots to the pull request instead.
- Go follows [`docs/GO_STYLE.md`](docs/GO_STYLE.md). The page follows
  [`DESIGN.md`](DESIGN.md), and its text is in English and Portuguese.
- Use the standard library first. `golang.org/x` is fine. Any other dependency
  needs a reason in the pull request.
- Keep comments short, and use them for what the code cannot say.

## Open a pull request

- Make one change per pull request, against `main`, and write `Closes #` with the
  number of the issue.
- Say what you ran, and what you could not test.
- Commit titles look like `fix(cmd): bench on clocks too coarse for a short run`.
- On your first pull request, CI waits until a maintainer starts it.
