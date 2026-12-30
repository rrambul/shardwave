"""The Llama architecture, as used by SmolLM2, split by layers."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .attention import KV, attend


@dataclass(frozen=True)
class Config:
    """Llama hyperparameters."""

    vocab: int
    context: int
    hidden: int
    layers: int
    heads: int
    kv_heads: int
    mlp: int
    eps: float
    theta: float
    tied: bool

    @classmethod
    def from_json(cls, c: dict) -> "Config":
        """Reads the Hugging Face config.json."""
        if c.get("rope_scaling"):
            raise ValueError(f"rope_scaling is not supported: {c['rope_scaling']}")
        if c.get("hidden_act", "silu") != "silu":
            raise ValueError(f"hidden_act is not supported: {c['hidden_act']}")
        return cls(
            vocab=c["vocab_size"],
            context=c["max_position_embeddings"],
            hidden=c["hidden_size"],
            layers=c["num_hidden_layers"],
            heads=c["num_attention_heads"],
            kv_heads=c["num_key_value_heads"],
            mlp=c["intermediate_size"],
            eps=c["rms_norm_eps"],
            theta=c["rope_theta"],
            tied=c.get("tie_word_embeddings", False),
        )


def rope_angles(cfg: Config, pos: int, tokens: int, device: torch.device) -> tuple[Tensor, Tensor]:
    """Returns the cosines and sines for tokens starting at pos, each [tokens, head size / 2]."""
    dim = cfg.hidden // cfg.heads
    freqs = 1.0 / cfg.theta ** (torch.arange(0, dim, 2, device=device).float() / dim)
    angles = torch.outer(torch.arange(pos, pos + tokens, device=device).float(), freqs)
    return angles.cos(), angles.sin()


def rotate(x: Tensor, rope: tuple[Tensor, Tensor]) -> Tensor:
    """Applies RoPE: turns each pair (x[i], x[i + half]) by an angle that grows with position."""
    cos, sin = rope
    a, b = x.chunk(2, dim=-1)
    # The angles are F32, so the result is rounded only once, back to the type of x.
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1).to(x.dtype)


class Attention(nn.Module):
    """Grouped-query causal self-attention with rotary positions."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.head_dim = cfg.hidden // cfg.heads
        self.q_proj = nn.Linear(cfg.hidden, cfg.heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden, cfg.kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden, cfg.kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.heads * self.head_dim, cfg.hidden, bias=False)

    def forward(self, x: Tensor, rope: tuple[Tensor, Tensor], past: KV | None) -> tuple[Tensor, KV]:
        q, k, v = (
            proj(x).unflatten(-1, (-1, self.head_dim)).transpose(1, 2)
            for proj in (self.q_proj, self.k_proj, self.v_proj)
        )
        out, kv = attend(rotate(q, rope), rotate(k, rope), v, past)
        return self.o_proj(out), kv


class MLP(nn.Module):
    """SwiGLU feed-forward network."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden, cfg.mlp, bias=False)
        self.up_proj = nn.Linear(cfg.hidden, cfg.mlp, bias=False)
        self.down_proj = nn.Linear(cfg.mlp, cfg.hidden, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    """One pre-norm transformer layer."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(cfg.hidden, eps=cfg.eps)
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = nn.RMSNorm(cfg.hidden, eps=cfg.eps)
        self.mlp = MLP(cfg)

    def forward(self, x: Tensor, rope: tuple[Tensor, Tensor], past: KV | None) -> tuple[Tensor, KV]:
        attn, kv = self.self_attn(self.input_layernorm(x), rope, past)
        x = x + attn
        return x + self.mlp(self.post_attention_layernorm(x)), kv


class Model(nn.Module):
    """Layers [first, last) of a Llama model, plus the embedding or the head at the ends.

    The state dict of a stage lists exactly the tensors it has to load.
    """

    Config = Config
    transposed = ()
    ignored = ()

    def __init__(self, cfg: Config, first: int, last: int):
        super().__init__()
        self.cfg, self.first, self.last = cfg, first, last
        if first == 0 or (last == cfg.layers and cfg.tied):
            self.embed_tokens = nn.Embedding(cfg.vocab, cfg.hidden)
        self.layers = nn.ModuleDict({str(i): Block(cfg) for i in range(first, last)})
        if last == cfg.layers:
            self.norm = nn.RMSNorm(cfg.hidden, eps=cfg.eps)
            if not cfg.tied:
                self.lm_head = nn.Linear(cfg.hidden, cfg.vocab, bias=False)

    @staticmethod
    def stored_name(name: str) -> str:
        """Returns the name that a parameter has in the weights file."""
        return name if name == "lm_head.weight" else f"model.{name}"

    def forward(self, x: Tensor, pos: int, past: list[KV] | None) -> tuple[Tensor, list[KV]]:
        """Runs tokens or activations that start at position pos."""
        rope = rope_angles(self.cfg, pos, x.shape[1], x.device)
        if self.first == 0:
            x = self.embed_tokens(x)
        cache = []
        for i, block in enumerate(self.layers.values()):
            x, kv = block(x, rope, past[i] if past else None)
            cache.append(kv)
        if self.last == self.cfg.layers:
            head = self.embed_tokens if self.cfg.tied else self.lm_head
            x = F.linear(self.norm(x[:, -1]), head.weight)
        return x, cache
