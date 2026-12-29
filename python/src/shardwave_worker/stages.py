"""What a worker can execute: the layers of a model, its tokenizer, or a matmul."""

import time
from collections import OrderedDict
from collections.abc import Callable
from functools import lru_cache

import numpy as np
import torch
from tokenizers import CompiledTokenizer

from . import gpt2, llama
from .attention import KV
from .protocol import ErrorCode, Execute, RequestError

MAX_SESSIONS = 64
MAX_MATMUL_DIM = 1024

# Runs a request and returns its output and the nanoseconds spent computing it.
Stage = Callable[[Execute], tuple[np.ndarray, int]]


def require(a: np.ndarray, dtype: type, shape: tuple[int | None, ...]) -> None:
    """Refuses an input of another dtype or shape. None matches any size."""
    if a.dtype != dtype:
        raise RequestError(f"input is {a.dtype}, want {np.dtype(dtype)}")
    fits = len(shape) == a.ndim and all(
        w is None or w == d for w, d in zip(shape, a.shape, strict=True)
    )
    if not fits:
        want = ", ".join("any" if w is None else str(w) for w in shape)
        raise RequestError(f"input has shape {list(a.shape)}, want [{want}]")


def require_tokens(ids: np.ndarray, vocab: int) -> None:
    """Refuses anything but I64 [1, n] token ids inside the vocabulary."""
    require(ids, np.int64, (1, None))
    if ids.size and (ids.min() < 0 or ids.max() >= vocab):
        raise RequestError(f"token ids must be in [0, {vocab})")


class LayerStage:
    """Runs a range of layers and owns the KV caches of its sessions.

    Activations and logits are F32 outside the stage, whatever type the model has.
    """

    def __init__(
        self,
        model: gpt2.Model | llama.Model,
        device: torch.device,
        max_sessions: int = MAX_SESSIONS,
    ):
        self.model = model
        self.device = device
        self.dtype = next(model.parameters()).dtype
        self.max_sessions = max_sessions
        self.sessions: OrderedDict[bytes, list[KV]] = OrderedDict()

    def __call__(self, req: Execute) -> tuple[np.ndarray, int]:
        cfg = self.model.cfg
        if self.model.first == 0:
            require_tokens(req.input, cfg.vocab)
        else:
            require(req.input, np.float32, (1, None, cfg.hidden))
        tokens = req.input.shape[1]
        if tokens == 0:
            raise RequestError("input holds no tokens")
        if req.pos + tokens > cfg.context:
            raise RequestError(
                f"{req.pos + tokens} tokens exceed the context length of {cfg.context}"
            )
        past = self._past(req)

        start = time.perf_counter_ns()
        with torch.inference_mode():
            x = torch.from_numpy(req.input).to(self.device)
            if self.model.first > 0:
                x = x.to(self.dtype)
            out, cache = self.model(x, req.pos, past)
            # The copy waits for the device, so a failed pass raises before the
            # cache is stored and the session stays at its old position.
            output = out.float().cpu().numpy()
        nanos = time.perf_counter_ns() - start

        if req.use_cache:
            self._store(req.session, cache)
        return output, nanos

    def next(self, req: Execute) -> tuple[np.ndarray, int]:
        """Runs the layers and returns the most likely token instead of all logits.

        The rules are those of sampler.next in Go: the lowest id wins a tie, and
        NaN or an infinite maximum is an error.
        """
        if self.model.last != self.model.cfg.layers:
            raise RequestError(
                f"the stage ends at layer {self.model.last} of {self.model.cfg.layers},"
                " only the last one can pick a token"
            )
        logits, nanos = self(req)
        start = time.perf_counter_ns()
        # argmax returns the first maximum, and takes NaN for one.
        token = logits[0].argmax()
        if not np.isfinite(logits[0, token]):
            raise RequestError(f"cannot pick a token, the largest logit is {logits[0, token]}")
        return np.array([token], np.int64), nanos + time.perf_counter_ns() - start

    def release(self, session: bytes) -> None:
        """Frees the cache of a session, if it has one."""
        self.sessions.pop(session, None)

    def _past(self, req: Execute) -> list[KV] | None:
        if not req.use_cache:
            if req.pos != 0:
                raise RequestError(f"position is {req.pos} without a cache, want 0")
            return None
        if req.pos == 0:
            return None
        past = self.sessions.get(req.session)
        cached = past[0].tokens if past else 0
        if cached != req.pos:
            raise RequestError(
                f"position is {req.pos}, the session has {cached} cached tokens",
                ErrorCode.CACHE_MISS,
            )
        return past

    def _store(self, session: bytes, cache: list[KV]) -> None:
        self.sessions[session] = cache
        self.sessions.move_to_end(session)
        if len(self.sessions) > self.max_sessions:
            self.sessions.popitem(last=False)


class Text:
    """The tokenizer stages of a model."""

    def __init__(self, tokenizer: CompiledTokenizer, vocab: int, eos: list[int]):
        self.tokenizer = tokenizer
        self.vocab = vocab
        self.eos_ids = np.array(eos, np.int64)

    def encode(self, req: Execute) -> tuple[np.ndarray, int]:
        """Turns UTF-8 text into token ids."""
        require(req.input, np.uint8, (None,))
        start = time.perf_counter_ns()
        try:
            text = req.input.tobytes().decode()
        except UnicodeDecodeError as e:
            raise RequestError(f"text is not UTF-8: {e.reason} at byte {e.start}") from None
        ids = np.array([self.tokenizer.encode(text).ids], np.int64)
        return ids, time.perf_counter_ns() - start

    def decode(self, req: Execute) -> tuple[np.ndarray, int]:
        """Turns token ids into UTF-8 text."""
        require_tokens(req.input, self.vocab)
        start = time.perf_counter_ns()
        text = self.tokenizer.decode(req.input[0].tolist())
        return np.frombuffer(text.encode(), np.uint8), time.perf_counter_ns() - start

    def eos(self, req: Execute) -> tuple[np.ndarray, int]:
        """Returns the ids that end a text."""
        require(req.input, np.uint8, (0,))
        return self.eos_ids, 0


class Matmul:
    """Computes x @ W, where W depends only on the layer and the width of x."""

    def __init__(self, layer: int, device: torch.device):
        self.layer = layer
        self.device = device
        self.weights = lru_cache(maxsize=1)(self._weights)

    def _weights(self, d: int) -> torch.Tensor:
        # Multiples of 1/4, so small integer inputs give exact results everywhere.
        w = (torch.arange(d * d).view(d, d) + self.layer % 7) % 7
        return ((w - 3).float() / 4).to(self.device)

    def __call__(self, req: Execute) -> tuple[np.ndarray, int]:
        require(req.input, np.float32, (None, None))
        d = req.input.shape[1]
        if not 1 <= d <= MAX_MATMUL_DIM:
            raise RequestError(f"input has width {d}, want 1 to {MAX_MATMUL_DIM}")
        w = self.weights(d)
        start = time.perf_counter_ns()
        with torch.inference_mode():
            output = (torch.from_numpy(req.input).to(self.device) @ w).cpu().numpy()
        return output, time.perf_counter_ns() - start
