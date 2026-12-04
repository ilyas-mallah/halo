#!/usr/bin/env python
"""The chunked exact backward for Gemma 4's wide-head global layers: forward and backward parity against a math
reference at head width 512, and the shape gate that keeps every other shape on its stock path."""

import pytest
import torch

from halo.models.attention import sdpa_flex_sliding
from halo.models.attention.sdpa_flex_sliding import (
    _chunked_global_serves,
    _ChunkedGlobalAttention,
)
from tests.common.attention_stubs import causal_attention
from tests.common.fake_cuda import CudaLike
from tests.common.numerics import fro_rel_err

HEAD_DIM = 512
# (heads, kv_heads, seq) shapes at the row's width; including a sequence that crosses the default chunk boundary.
SHAPES = (
    (16, 2, 128),
    (16, 2, 200),
    (16, 2, 384),
    (8, 4, 200),
    (4, 2, 129),
)
TOLERANCE = 2e-2


def _reference(query, key, value, scaling):
    group = query.shape[1] // key.shape[1]
    seq, dim = query.shape[-2], query.shape[-1]
    kk = key.repeat_interleave(group, 1).reshape(-1, seq, dim)
    vv = value.repeat_interleave(group, 1).reshape(-1, seq, dim)
    scores = torch.bmm(query.reshape(-1, seq, dim).float(), kk.float().transpose(1, 2))
    if scaling != 1.0:
        scores.mul_(scaling)
    positions = torch.arange(seq)
    scores = scores.masked_fill(positions[None, :] > positions[:, None], float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    out = torch.bmm(weights.to(query.dtype), vv)
    return out.view(query.shape[0], query.shape[1], seq, dim).transpose(1, 2)


def test_forward_and_backward_match_the_math_reference():
    for heads, kv_heads, seq in SHAPES:
        for scaling in (1.0, HEAD_DIM**-0.5):
            batch = seq % 2 + 1  # 1 or 2, a second axis that varies across the loop
            q = torch.randn(batch, heads, seq, HEAD_DIM, dtype=torch.bfloat16, requires_grad=True)
            k = torch.randn(batch, kv_heads, seq, HEAD_DIM, dtype=torch.bfloat16, requires_grad=True)
            v = torch.randn(batch, kv_heads, seq, HEAD_DIM, dtype=torch.bfloat16, requires_grad=True)
            out = _ChunkedGlobalAttention.apply(q, k, v, scaling)
            grad = torch.randn_like(out)
            out.backward(grad)
            q2, k2, v2 = (t.detach().clone().requires_grad_() for t in (q, k, v))
            ref = _reference(q2, k2, v2, scaling)
            ref.backward(grad)
            label = f"b{batch} H{heads} KV{kv_heads} S{seq} scale={scaling:.4f}"
            assert fro_rel_err(out, ref) < TOLERANCE, f"{label}: forward differs from math attention"
            for got, want, name in ((q.grad, q2.grad, "query"), (k.grad, k2.grad, "key"), (v.grad, v2.grad, "value")):
                assert fro_rel_err(got, want) < TOLERANCE, f"{label}: {name} gradient differs from math attention"


@pytest.mark.parametrize("seq", [2048, 8192])
def test_the_shape_gate_accepts_the_gemma_global_shape(monkeypatch, seq):
    monkeypatch.delenv("HALO_CHUNKED_GLOBAL_BWD", raising=False)
    module = causal_attention(16, 2, HEAD_DIM)
    query = torch.empty(1, 16, seq, HEAD_DIM, dtype=torch.bfloat16).as_subclass(CudaLike)
    key = torch.empty(1, 2, seq, HEAD_DIM, dtype=torch.bfloat16).as_subclass(CudaLike)
    value = torch.empty(1, 2, seq, HEAD_DIM, dtype=torch.bfloat16).as_subclass(CudaLike)
    assert _chunked_global_serves(query, key, value, None, None, None, module)


def test_the_shape_gate_refuses_unsupported_shapes_by_default(monkeypatch):
    monkeypatch.delenv("HALO_CHUNKED_GLOBAL_BWD", raising=False)

    def serves(query, key, value, attention_mask=None, is_causal=None, sliding_window=None):
        return _chunked_global_serves(
            query, key, value, attention_mask, sliding_window, is_causal, causal_attention(16, 2, HEAD_DIM)
        )

    query = torch.randn(1, 16, 128, HEAD_DIM, dtype=torch.bfloat16).as_subclass(CudaLike)
    key = torch.randn(1, 2, 128, HEAD_DIM, dtype=torch.bfloat16).as_subclass(CudaLike)
    value = torch.randn(1, 2, 128, HEAD_DIM, dtype=torch.bfloat16).as_subclass(CudaLike)
    assert serves(query, key, value)
    mask = torch.ones(1, 1, 128, 128, dtype=torch.bool).tril().as_subclass(CudaLike)
    assert not serves(query, key, value, attention_mask=mask), "a masked row is not proven"
    narrow = torch.randn(1, 16, 128, 256, dtype=torch.bfloat16).as_subclass(CudaLike)
    assert not serves(narrow, key, value), "head width below the proven 512 stays on stock"
    assert not serves(query, key, value, sliding_window=1024), "a windowed layer stays on stock"
    assert not serves(query, key, value, is_causal=False), "a non-causal row stays on stock"
    assert not serves(query[:, :, :-1], key, value), "query and key lengths must match"
    flat = torch.randn(1, 16, 128, HEAD_DIM, dtype=torch.float32).as_subclass(CudaLike)
    assert not serves(flat, key, value), "fp32 stays on stock"
    cpu = torch.randn(1, 16, 128, HEAD_DIM, dtype=torch.bfloat16)
    assert not serves(cpu, key, value), "a non-CUDA tensor stays on stock"
    odd = torch.randn(1, 15, 128, HEAD_DIM, dtype=torch.bfloat16).as_subclass(CudaLike)
    assert not serves(odd, key, value), "query heads must split evenly into KV groups"


@pytest.mark.parametrize("flag, enabled", [(None, True), ("0", False), ("false", False), ("misspelling", True)])
def test_the_dispatcher_defaults_to_chunked_backward(monkeypatch, flag, enabled):
    if flag is None:
        monkeypatch.delenv("HALO_CHUNKED_GLOBAL_BWD", raising=False)
    else:
        monkeypatch.setenv("HALO_CHUNKED_GLOBAL_BWD", flag)
    module = causal_attention(16, 2, HEAD_DIM)
    query = torch.empty(1, 16, 384, HEAD_DIM, dtype=torch.bfloat16).as_subclass(CudaLike)
    key = torch.empty(1, 2, 384, HEAD_DIM, dtype=torch.bfloat16).as_subclass(CudaLike)
    chunked = torch.empty(1, 384, 16, HEAD_DIM)
    stock = torch.empty_like(chunked)
    monkeypatch.setattr(_ChunkedGlobalAttention, "apply", staticmethod(lambda *args: chunked))
    monkeypatch.setattr(sdpa_flex_sliding, "_matmul_global_attention", lambda *args: stock)

    out, _ = sdpa_flex_sliding.flex_sliding_attention(module, query, key, key, None, scaling=1.0)

    assert out is (chunked if enabled else stock)


def test_the_stock_path_is_unchanged_for_non_cuda_rows():
    module = causal_attention(16, 2, HEAD_DIM)
    query = torch.randn(1, 16, 64, HEAD_DIM, dtype=torch.bfloat16)
    key = torch.randn(1, 2, 64, HEAD_DIM, dtype=torch.bfloat16)
    value = torch.randn(1, 2, 64, HEAD_DIM, dtype=torch.bfloat16)
    out, _ = sdpa_flex_sliding.flex_sliding_attention(module, query, key, value, None, scaling=1.0)
    assert fro_rel_err(out, _reference(query, key, value, 1.0)) < TOLERANCE


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
