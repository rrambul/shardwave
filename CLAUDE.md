# Shardwave — notes for Claude

Shardwave is an open-source P2P system for running one large model across
several machines. It is early and experimental, and has outside contributors.
Source of truth is `docs/NORTH_STAR.md`; decisions are in `docs/adr/`; the plan
is the roadmap in the North Star and the open issues.

## How we work

- Follow `CONTRIBUTING.md`.
- Never commit, push, or open a PR without an explicit go-ahead for that
  change.
- Every new file, abstraction, or ADR needs a consumer or a contested
  decision behind it.

## Code

- Follow `docs/GO_STYLE.md`. It distills the Google Go Style Guide, Go Code
  Review Comments, and Effective Go into the rules this repo applies, and
  says which are enforced by the linter and which are checked in review.
- `make check` (vet, golangci-lint, `go test -race`, 90% coverage per
  package) passes before Go code is handed over for review. `CONTRIBUTING.md`
  has the checks for the worker and the page. CI runs them all.
- Comments are lean: a one-line doc comment on every exported identifier, an
  inline comment only for a *why* the code cannot say. Rationale goes in the
  pull request, the ADR, or the commit message.
- Standard library first. `golang.org/x` is acceptable. Anything else needs a
  reason in the pull request or an ADR.
- Never log or print a private key or seed. Log the short peer ID
  (`ID.Short()` in package `peer`).

## Layout

- `cmd/shardwave` is the binary. All other Go code is under `internal/` and is
  not importable from outside this module, on purpose.
- `python/` is the worker, `site/` the project page.
- `internal/protocol` is transport-agnostic. The ports `transport` and `executor`
  are small interfaces, each in a package of its own; adapters live in
  subpackages (ADR-0002, ADR-0003).
