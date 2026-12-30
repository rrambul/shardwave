"""GPT-2, split by layers."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .attention import KV, attend


@dataclass(frozen=True)
class Config:
    """GPT-2 hyperparameters."""

    vocab: int
    context: int
    hidden: int
    layers: int
    heads: int
    eps: float

    @classmethod
    def from_json(cls, c: dict) -> "Config":
        """Reads the Hugging Face config.json."""
        return cls(
            vocab=c["vocab_size"],
            context=c["n_positions"],
            hidden=c["n_embd"],
            layers=c["n_layer"],
            heads=c["n_head"],
            eps=c["layer_norm_epsilon"],
        )


class Attention(nn.Module):
    """Multi-head causal self-attention."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.heads = cfg.heads
        self.c_attn = nn.Linear(cfg.hidden, 3 * cfg.hidden)
        self.c_proj = nn.Linear(cfg.hidden, cfg.hidden)

    def forward(self, x: Tensor, past: KV | None) -> tuple[Tensor, KV]:
        qkv = self.c_attn(x).chunk(3, dim=-1)
        q, k, v = (t.unflatten(-1, (self.heads, -1)).transpose(1, 2) for t in qkv)
        out, kv = attend(q, k, v, past)
        return self.c_proj(out), kv


class MLP(nn.Module):
    """Position-wise feed-forward network."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.c_fc = nn.Linear(cfg.hidden, 4 * cfg.hidden)
        self.c_proj = nn.Linear(4 * cfg.hidden, cfg.hidden)

    def forward(self, x: Tensor) -> Tensor:
        return self.c_proj(F.gelu(self.c_fc(x), approximate="tanh"))


class Block(nn.Module):
    """One pre-norm transformer layer."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.hidden, eps=cfg.eps)
        self.attn = Attention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.hidden, eps=cfg.eps)
        self.mlp = MLP(cfg)

    def forward(self, x: Tensor, past: KV | None) -> tuple[Tensor, KV]:
        attn, kv = self.attn(self.ln_1(x), past)
        x = x + attn
        return x + self.mlp(self.ln_2(x)), kv


class Model(nn.Module):
    """Layers [first, last) of GPT-2, plus the embedding or the head at the ends.

    Parameters keep their names from the weights file, so the state dict of a
    stage lists exactly the tensors it has to load.
    """

    Config = Config
    # OpenAI's checkpoint stores these as [in, out]; nn.Linear wants [out, in].
    transposed = ("c_attn.weight", "c_proj.weight", "c_fc.weight")
    ignored = (".attn.bias",)  # the causal mask, which the checkpoint has too

    def __init__(self, cfg: Config, first: int, last: int):
        super().__init__()
        self.cfg, self.first, self.last = cfg, first, last
        if first == 0 or last == cfg.layers:
            self.wte = nn.Embedding(cfg.vocab, cfg.hidden)
        if first == 0:
            self.wpe = nn.Embedding(cfg.context, cfg.hidden)
        self.h = nn.ModuleDict({str(i): Block(cfg) for i in range(first, last)})
        if last == cfg.layers:
            self.ln_f = nn.LayerNorm(cfg.hidden, eps=cfg.eps)

    @staticmethod
    def stored_name(name: str) -> str:
        """Returns the name that a parameter has in the weights file."""
        return name

    def forward(self, x: Tensor, pos: int, past: list[KV] | None) -> tuple[Tensor, list[KV]]:
        """Runs tokens or activations that start at position pos."""
        if self.first == 0:
            x = self.wte(x) + self.wpe(torch.arange(pos, pos + x.shape[1], device=x.device))
        cache = []
        for i, block in enumerate(self.h.values()):
            x, kv = block(x, past[i] if past else None)
            cache.append(kv)
        if self.last == self.cfg.layers:
            # The head is tied to the token embedding.
            x = F.linear(self.ln_f(x[:, -1]), self.wte.weight)
        return x, cache
