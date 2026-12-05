"""Plain softmax attention standing in for FlashAttention-3 in the far-key tests: one causal kernel with the flash
contract the merge relies on, a backward that takes the output and normalizer of the softmax whose gradients it
returns, and the dense attention over every key (relative bias and sink included) that the split must equal."""

from __future__ import annotations

import torch

from halo.models.attention.inkling2_far_attention import FarKernel


def _expand_kv(x: torch.Tensor, heads: int) -> torch.Tensor:
    """``[batch, length, kv_heads, width]`` to ``[batch, heads, length, width]``."""
    return x.repeat_interleave(heads // x.shape[2], dim=2).transpose(1, 2)


def _scores(query: torch.Tensor, key: torch.Tensor, scale: float) -> torch.Tensor:
    length = query.shape[1]
    scores = torch.einsum("bqhd,bhkd->bhqk", query, _expand_kv(key, query.shape[2])) * scale
    return scores.masked_fill(torch.ones(length, length, dtype=torch.bool).triu(1), float("-inf"))


def reference_forward(query, key, value, scale):
    scores = _scores(query, key, scale).to(torch.promote_types(query.dtype, torch.float32))
    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.exp(scores - lse.unsqueeze(-1)).to(query.dtype)
    return torch.einsum("bhqk,bhkd->bqhd", probs, _expand_kv(value, query.shape[2])), lse


def reference_backward(grad_out, query, key, value, out, lse, scale):
    """What a flash backward computes: ``P = exp(S - lse)`` and ``D = rowsum(dO * O)`` from the arguments it is handed."""
    heads, kv_heads = query.shape[2], key.shape[2]
    compute = torch.promote_types(query.dtype, torch.float32)
    probs = torch.exp(_scores(query, key, scale).to(compute) - lse.unsqueeze(-1))
    row_dot = (grad_out.to(compute) * out.to(compute)).sum(-1).transpose(1, 2)
    d_probs = torch.einsum("bqhd,bhkd->bhqk", grad_out.to(compute), _expand_kv(value, heads).to(compute))
    d_scores = probs * (d_probs - row_dot.unsqueeze(-1)) * scale
    dq = torch.einsum("bhqk,bhkd->bqhd", d_scores, _expand_kv(key, heads).to(compute))
    dk = torch.einsum("bhqk,bqhd->bkhd", d_scores, query.to(compute))
    dv = torch.einsum("bhqk,bqhd->bkhd", probs, grad_out.to(compute))
    group = heads // kv_heads

    def fold(x):
        return x.unflatten(2, (kv_heads, group)).sum(3)

    return dq.to(query.dtype), fold(dk).to(key.dtype), fold(dv).to(value.dtype)


REFERENCE_KERNEL = FarKernel(
    "softmax_reference", lambda dtype, head_dim: dtype in (torch.float32, torch.float64), reference_forward, reference_backward
)  # fmt: skip


def dense_attention(query, key, value, bias, sinks, scale):
    """Inkling 2's attention over every key at once, the way upstream's eager path builds it: ``query`` ``[batch, heads,
    length, width]``, ``bias`` the dense ``[batch, heads, length, length]`` relative logits (zero where the relative
    distance leaves ``rel_extent``), ``sinks`` ``[batch, heads, length, 1]``. Returns ``[batch, length, heads, width]``."""
    heads, length = query.shape[1], query.shape[2]
    keys = key.repeat_interleave(heads // key.shape[1], dim=1)
    values = value.repeat_interleave(heads // value.shape[1], dim=1)
    scores = torch.matmul(query, keys.transpose(2, 3)) * scale + bias
    scores = scores.masked_fill(torch.ones(length, length, dtype=torch.bool).triu(1), float("-inf"))
    probs = torch.softmax(
        torch.cat([scores, sinks], dim=-1).to(torch.promote_types(query.dtype, torch.float32)), dim=-1
    )[..., :-1].to(query.dtype)
    return torch.matmul(probs, values).transpose(1, 2)
