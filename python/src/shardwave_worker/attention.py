"""Causal self-attention with a KV cache, shared by the models."""

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

# How many more tokens a cache has room for each time it grows.
ROOM = 256


class KV(NamedTuple):
    """The cached keys and values of one layer, each [batch, heads, room, head size].

    Only the first tokens are in use. The next pass writes behind them in place,
    so only the newest KV of a session may be extended.
    """

    k: Tensor
    v: Tensor
    tokens: int


def extend(cached: Tensor, used: int, new: Tensor) -> Tensor:
    """Writes new behind the used tokens, and moves to a larger tensor if they do not fit."""
    end = used + new.shape[2]
    if end > cached.shape[2]:
        batch, heads, _, size = cached.shape
        grown = cached.new_empty(batch, heads, end + ROOM, size)
        grown[:, :, :used] = cached[:, :, :used]
        cached = grown
    cached[:, :, used:end] = new
    return cached


def attend(q: Tensor, k: Tensor, v: Tensor, past: KV | None) -> tuple[Tensor, KV]:
    """Attends from q to the cached tokens followed by the new ones.

    Returns the output as [batch, tokens, hidden] and the extended cache.
    """
    batch, heads, new, size = q.shape
    cached = 0
    if past is not None:
        cached = past.tokens
        k, v = extend(past.k, cached, k), extend(past.v, cached, v)
    end = cached + new
    kv = KV(k, v, end)

    # Grouped-query attention: several query heads share one key/value head. They
    # become more rows of one head, which saves copying the cache for each of them.
    groups = heads // k.shape[1]
    q = q.reshape(batch, k.shape[1], groups * new, size)

    # New token i sees every cached token and the new ones up to itself. For a
    # single new token that is everything, so it needs no mask.
    mask = None
    if new > 1:
        mask = torch.ones(new, end, dtype=torch.bool, device=q.device).tril(cached)
        mask = mask.repeat(groups, 1)
    out = F.scaled_dot_product_attention(q, k[:, :, :end], v[:, :, :end], attn_mask=mask)
    return out.reshape(batch, heads, new, size).transpose(1, 2).flatten(2), kv
