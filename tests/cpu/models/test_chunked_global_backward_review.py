"""Dispatch, gradient and workspace regressions for chunked global attention."""

from contextlib import nullcontext

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint
from transformers.masking_utils import sdpa_mask

from halo.kernels import fp32_matmul
from halo.models.attention import sdpa_flex_sliding as attention
from tests.common.attention_stubs import causal_attention
from tests.common.fake_cuda import CudaLike

WIDTH = 512
DEFAULT_ROWS = 256
apply = attention._ChunkedGlobalAttention.apply


def inputs(batch, heads, kv_heads, seq, dtype, device="cpu"):
    return tuple(
        torch.randn(batch, seq, count, WIDTH, dtype=dtype, device=device).transpose(1, 2).requires_grad_()
        for count in (heads, kv_heads, kv_heads)
    )


def reference(q, k, v, scale):
    groups = q.shape[1] // k.shape[1]
    k = k.repeat_interleave(groups, dim=1)
    v = v.repeat_interleave(groups, dim=1)
    seq = q.shape[-2]
    masked = torch.ones(seq, seq, device=q.device, dtype=torch.bool).triu(1)
    scores = (q @ k.transpose(-2, -1) * scale).masked_fill(masked, -torch.inf)
    return (scores.softmax(dim=-1) @ v).transpose(1, 2)


def relative_error(got, expected):
    expected = expected.detach().double()
    delta = got.detach().double() - expected
    return (delta.norm() / expected.norm().clamp_min(1e-30)).item()


@pytest.mark.parametrize(
    "batch,heads,kv_heads,seq",
    [(2, 1, 1, 33), (3, 3, 1, 127), (2, 6, 3, 131), (2, 12, 4, 257), (2, 16, 2, 259), (2, 8, 8, 385)],
)
@pytest.mark.parametrize("scale", [1.0, WIDTH**-0.5])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_float64(batch, heads, kv_heads, seq, dtype, scale):
    torch.manual_seed(710)
    qkv = inputs(batch, heads, kv_heads, seq, dtype)
    assert all(not x.is_contiguous() for x in qkv if x.shape[1] > 1)
    out = apply(*qkv, scale)
    upstream = torch.randn_like(out)
    grads = torch.autograd.grad(out, qkv, upstream)
    ref_inputs = [tensor.detach().double().requires_grad_() for tensor in qkv]
    ref_out = reference(*ref_inputs, scale)
    ref_grads = torch.autograd.grad(ref_out, ref_inputs, upstream.double())
    errors = [relative_error(a, b) for a, b in zip((out, *grads), (ref_out, *ref_grads), strict=True)]
    assert max(errors) < 0.02


def test_saturated_gradient():
    q, k, v = [torch.zeros(1, 1, 2, WIDTH, dtype=torch.bfloat16) for _ in range(3)]
    q[0, 0, 1, 0] = 1
    k[0, 0, 0, 0] = 18
    v[0, 0, 0, 0] = 1
    out = apply(q.requires_grad_(), k, v, 1.0)
    got = torch.autograd.grad(out[0, 1, 0, 0], q)[0][0, 0, 1, 0]
    ref_q = q.detach().double().requires_grad_()
    ref = reference(ref_q, k.double(), v.double(), 1.0)
    expected = torch.autograd.grad(ref[0, 1, 0, 0], ref_q)[0][0, 0, 1, 0]
    assert float(got) == pytest.approx(float(expected), rel=0.02, abs=0.0)


@pytest.mark.parametrize(
    "mode",
    [
        "dropout",
        "softcap",
        "output_attentions",
        "position_bias",
        "s_aux",
        "kv_batch_broadcast",
        "value_heads_broadcast",
        "mixed_dtype",
    ],
)
def test_dispatch_refuses_unsupported_call(monkeypatch, mode):
    monkeypatch.setenv("HALO_CHUNKED_GLOBAL_BWD", "1")
    module = causal_attention(4, 2, WIDTH)
    q, k, v = [x.detach().as_subclass(CudaLike) for x in inputs(2, 4, 2, 9, torch.bfloat16)]
    if mode == "kv_batch_broadcast":
        k, v = k[:1], v[:1]
    if mode == "value_heads_broadcast":
        v = v[:, :1]
    if mode == "mixed_dtype":
        k = k.float()
    options = {
        "dropout": {"dropout": 0.5},
        "softcap": {"softcap": 5.0},
        "output_attentions": {"output_attentions": True},
        "position_bias": {"position_bias": torch.zeros(9, 9)},
        "s_aux": {"s_aux": torch.zeros(4)},
    }.get(mode, {})
    stock = object()
    monkeypatch.setattr(
        attention.ALL_ATTENTION_FUNCTIONS, "_local_mapping", {"sdpa": lambda *args, **kwargs: (stock, None)}
    )
    monkeypatch.setattr(attention, "_matmul_global_attention", lambda *args: stock)
    monkeypatch.setattr(attention._ChunkedGlobalAttention, "apply", staticmethod(lambda *args: object()))
    result, _ = attention.flex_sliding_attention(module, q, k, v, None, **options)
    assert result is stock, f"{mode} went through chunked attention"


def test_gate_checks_layout_device_and_effective_dtype(monkeypatch):
    monkeypatch.setenv("HALO_CHUNKED_GLOBAL_BWD", "1")
    module = causal_attention(4, 2, WIDTH)
    q, k, v = [x.detach().as_subclass(CudaLike) for x in inputs(2, 4, 2, 9, torch.bfloat16)]

    def serves(q, k, v):
        return attention._chunked_global_serves(q, k, v, None, None, None, module)

    assert not serves(q[0], k, v)
    assert not serves(q, k, v[:, :, :-1])
    assert not serves(q, k[:, :0], v[:, :0])
    assert not serves(q, k, v.to(device="meta"))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert serves(q.float(), k, v.half())
        assert not serves(q.double(), k, v)
        assert not serves(q.int(), k, v)


@pytest.mark.parametrize("override,prefixes", [(None, [256, 259]), ("128", [128, 256, 259])])
def test_scores_use_causal_key_prefixes(monkeypatch, override, prefixes):
    monkeypatch.delenv("HALO_CHUNKED_GLOBAL_BWD_ROWS", raising=False)
    if override is not None:
        monkeypatch.setenv("HALO_CHUNKED_GLOBAL_BWD_ROWS", override)
    score_shapes = []
    original = attention._chunked_scores

    def record(*args):
        scores = original(*args)
        score_shapes.append(tuple(scores.shape))
        return scores

    monkeypatch.setattr(attention, "_chunked_scores", record)
    q, k, v = inputs(2, 6, 2, 259, torch.bfloat16)
    out = apply(q, k, v, WIDTH**-0.5)
    previous = [0, *prefixes[:-1]]
    expected = [(4, (stop - start) * 3, stop) for start, stop in zip(previous, prefixes, strict=True)]
    assert score_shapes == expected
    monkeypatch.setenv("HALO_CHUNKED_GLOBAL_BWD_ROWS", "64")
    out.sum().backward()
    assert score_shapes == expected * 2


def test_default_dispatch_without_module_causal_attribute(monkeypatch):
    monkeypatch.delenv("HALO_CHUNKED_GLOBAL_BWD", raising=False)
    module = torch.nn.Module()
    q, k, v = inputs(1, 2, 2, 9, torch.bfloat16)
    out, _ = attention.flex_sliding_attention(module, q, k, v, None, scaling=1.0)
    torch.testing.assert_close(out.double(), reference(q.double(), k.double(), v.double(), 1.0), atol=0.015, rtol=0.01)


def test_ragged_padding_keeps_mask_and_refuses_chunked(monkeypatch):
    monkeypatch.setenv("HALO_CHUNKED_GLOBAL_BWD", "1")
    module = causal_attention(4, 2, WIDTH)
    q, k, v = [x.detach().as_subclass(CudaLike) for x in inputs(2, 4, 2, 9, torch.bfloat16)]
    padding = torch.ones(2, 9, dtype=torch.bool)
    dense = sdpa_mask(batch_size=2, q_length=9, kv_length=9, attention_mask=padding)
    assert dense is None
    assert attention._chunked_global_serves(q, k, v, dense, None, None, module)
    padding[1, 6:] = False
    dense = sdpa_mask(batch_size=2, q_length=9, kv_length=9, attention_mask=padding)
    assert dense is not None
    assert not attention._chunked_global_serves(q, k, v, dense, None, None, module)


def test_save_layout_and_stats():
    q, k, v = inputs(2, 8, 2, 137, torch.bfloat16)
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t.detach()) or t, lambda t: t):
        apply(q, k, v, 1.0)
    assert [tuple(t.shape) for t in saved] == [(4, 137, 4, WIDTH)] + [(4, 137, WIDTH)] * 2 + [(4, 137, 4)] * 2
    assert [t.dtype for t in saved[3:]] == [torch.float32] * 2
    keys = k.detach().repeat_interleave(4, dim=1).reshape(16, 137, WIDTH)
    mask = torch.ones(137, 137, dtype=torch.bool).triu(1)
    score = (q.detach().reshape(16, 137, WIDTH).double() @ keys.double().transpose(1, 2)).masked_fill(mask, -torch.inf)
    lse = saved[3].double() + saved[4].double().log()
    torch.testing.assert_close(lse.transpose(1, 2).reshape(16, 137), score.logsumexp(-1), rtol=3e-6, atol=3e-5)


@pytest.mark.parametrize("reentrant", [False, True])
def test_checkpoint(reentrant):
    torch.manual_seed(710)
    data = inputs(2, 6, 2, 139, torch.bfloat16)
    grad = torch.randn(2, 139, 6, WIDTH, dtype=torch.bfloat16)
    direct = apply(*data, 1.0)
    direct.backward(grad)
    baseline = [t.grad.clone() for t in data]
    for t in data:
        t.grad = None
    calls = []
    outer_saved = []

    def op(*args):
        calls.append(torch.is_grad_enabled())
        return apply(*args, 1.0)

    with torch.autograd.graph.saved_tensors_hooks(lambda t: outer_saved.append(t.numel()) or t, lambda t: t):
        result = checkpoint(op, *data, use_reentrant=reentrant)
    torch.testing.assert_close(direct, result, atol=0, rtol=0)
    assert [n for n in outer_saved if n] == [t.numel() for t in data]
    result.backward(grad)
    assert calls == ([False, True] if reentrant else [True, True])
    for got, want in zip(data, baseline, strict=True):
        torch.testing.assert_close(got.grad, want, atol=0, rtol=0)


def test_autocast():
    torch.manual_seed(710)
    data = inputs(2, 4, 2, 131, torch.float16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = apply(*data, WIDTH**-0.5)
    assert out.dtype == torch.bfloat16
    grad = torch.randn_like(out)
    with torch.autocast("cpu", dtype=torch.float16):
        got = torch.autograd.grad(out, data, grad)
    clean = [t.detach().to(torch.bfloat16).requires_grad_() for t in data]
    want = torch.autograd.grad(apply(*clean, WIDTH**-0.5), clean, grad)
    for a, b in zip(got, want, strict=True):
        torch.testing.assert_close(a, b.to(a.dtype), atol=0, rtol=0)


@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
@pytest.mark.parametrize("backward_method", ["grad", "backward"])
def test_compile_matches_eager(monkeypatch, backend, backward_method):
    torch.manual_seed(710)
    module = causal_attention(2, 1, WIDTH)
    data = inputs(1, 2, 1, 131, torch.bfloat16)
    monkeypatch.setenv("HALO_CHUNKED_GLOBAL_BWD", "1")
    cuda_like = [t.detach().as_subclass(CudaLike) for t in data]
    assert attention._chunked_global_serves(*cuda_like, None, None, None, module)

    def stock(q, k, v):
        return attention.flex_sliding_attention(module, q, k, v, None, scaling=1.0)[0]

    output = stock(*data)
    grad = torch.randn_like(output)
    want = torch.autograd.grad(output, data, grad)

    def unexpected_flag_read():
        pytest.fail("compiled attention evaluated the eager chunked path")

    monkeypatch.setattr(attention, "chunked_global_backward_enabled", unexpected_flag_read)

    def forward(q, k, v):
        assert not attention._chunked_global_serves(q, k, v, None, None, None, module)
        return stock(q, k, v)

    compiled = torch.compile(forward, backend=backend, fullgraph=True)
    actual = compiled(*data)
    if backward_method == "backward":
        actual.backward(grad)
        got = [t.grad for t in data]
    else:
        got = torch.autograd.grad(actual, data, grad)
    torch.testing.assert_close(actual, output, atol=0, rtol=0)
    for a, b in zip(got, want, strict=True):
        assert a.count_nonzero().item()
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_cuda_accumulation_supports_meta(monkeypatch):
    monkeypatch.setattr(fp32_matmul, "gemm_dtype", lambda tensor: tensor.dtype)
    monkeypatch.setattr(attention, "to_autocast_dtype", lambda *tensors: tensors)
    monkeypatch.setattr(torch, "autocast", lambda *args, **kwargs: nullcontext())
    data = inputs(1, 4, 2, 131, torch.bfloat16, device="meta")
    out = apply(*data, 1.0)
    grads = torch.autograd.grad(out, data, torch.empty_like(out))
    assert [(t.shape, t.dtype) for t in grads] == [(t.shape, t.dtype) for t in data]


def test_fp16_score_gradient_survives_accumulation():
    dtype = torch.float16
    seq = 259
    query = torch.zeros(1, 1, seq, WIDTH, dtype=dtype)
    key = torch.zeros_like(query).requires_grad_()
    value = torch.zeros_like(query)
    query[..., 0] = 1
    value[..., 0, 0] = 1
    upstream = torch.zeros(1, seq, 1, WIDTH, dtype=dtype)
    upstream[:, 128:, :, 0] = 2**-20

    out = apply(query, key, value, 1.0)
    got = torch.autograd.grad(out, key, upstream)[0][0, 0, 0, 0]
    with sdpa_kernel(SDPBackend.MATH):
        stock = torch.nn.functional.scaled_dot_product_attention(query, key, value, is_causal=True, scale=1.0)
    stock_grad = torch.autograd.grad(stock, key, upstream.transpose(1, 2))[0][0, 0, 0, 0]
    key64 = key.detach().double().requires_grad_()
    expected = reference(query.double(), key64, value.double(), 1.0)
    grad64 = torch.autograd.grad(expected, key64, upstream.double())[0][0, 0, 0, 0]
    scalar = grad64.to(dtype)
    torch.testing.assert_close(stock_grad, scalar, atol=0, rtol=0)
    torch.testing.assert_close(got, scalar, atol=0, rtol=0)


def test_row_override_preserves_workspace_bound(monkeypatch):
    monkeypatch.setenv("HALO_CHUNKED_GLOBAL_BWD_ROWS", "32768")
    original = attention._chunked_scores
    widths = []

    def record(*args):
        widths.append(args[4] - args[3])
        return original(*args)

    monkeypatch.setattr(attention, "_chunked_scores", record)
    q, k, v = inputs(1, 2, 1, 513, torch.bfloat16)
    out = apply(q, k, v, 1.0)
    out.sum().backward()
    assert max(widths) <= DEFAULT_ROWS, f"score chunks used {widths}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
