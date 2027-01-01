GO ?= go
BIN := bin/shardwave
COVER_PROFILE := cover.out
COVER_MIN := 90

# Pinned so that everybody runs the same linter as CI.
GOLANGCI_VERSION := v2.15.0
GOLANGCI ?= $(GO) run github.com/golangci/golangci-lint/v2/cmd/golangci-lint@$(GOLANGCI_VERSION)

.PHONY: all check build test cover vet lint fmt tidy windows run-a run-b demo clean
.PHONY: check-python sync-python test-python lint-python

all: check

# What CI runs. Run it before handing code over for review.
check: vet lint test

build:
	$(GO) build -o $(BIN) ./cmd/shardwave

# -race is always on. Fails when a package is below COVER_MIN.
test:
	$(GO) test -race -count=1 -coverprofile=$(COVER_PROFILE) ./...
	scripts/cover.sh $(COVER_PROFILE) $(COVER_MIN)

# Opens the line-by-line report in the browser.
cover: test
	$(GO) tool cover -html=$(COVER_PROFILE)

vet:
	$(GO) vet ./...

# Linters plus formatting check, per .golangci.yml.
lint:
	$(GOLANGCI) run

# Rewrites files: gofmt, gofumpt, goimports.
fmt:
	$(GOLANGCI) fmt

tidy:
	$(GO) mod tidy

windows:
	GOOS=windows GOARCH=amd64 $(GO) build -o dist/shardwave.exe ./cmd/shardwave

# Two nodes on localhost. Keys land in .shardwave/ (gitignored).
run-a: build
	$(BIN) node --listen 127.0.0.1:7000 --peers 127.0.0.1:7001 --key .shardwave/a.key

run-b: build
	$(BIN) node --listen 127.0.0.1:7001 --peers 127.0.0.1:7000 --key .shardwave/b.key

# GPT-2 split over two workers in one process. The first run downloads PyTorch and the weights.
DEMO_STAGES ?= gpt2/0:6@local,gpt2/6:12@local
DEMO_PROMPT ?= The capital of France is
demo: build
	$(BIN) generate --stages "$(DEMO_STAGES)" --prompt "$(DEMO_PROMPT)"

# The Python worker. Needs uv: https://docs.astral.sh/uv/
check-python: lint-python test-python

sync-python:
	uv sync --project python

# Fails below the minimum coverage in python/pyproject.toml.
COVERAGE := uv run --project python coverage
test-python: export COVERAGE_RCFILE := python/pyproject.toml
test-python:
	$(COVERAGE) erase
	$(COVERAGE) run -m pytest -q python/tests
	$(COVERAGE) combine -q
	$(COVERAGE) report

lint-python:
	uv run --project python ruff check python
	uv run --project python ruff format --check python

clean:
	rm -rf bin dist
