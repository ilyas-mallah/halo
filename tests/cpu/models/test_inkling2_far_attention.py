"""Far-key attention of Inkling 2's full layers: the merge of the near keys' FlexAttention output, the far keys' flash
output and the sink against the dense attention over every key, outputs and every gradient, with a plain softmax kernel
standing in for FlashAttention-3; the conditions under which a layer splits; and the way the FlashAttention-3 adapter
calls the interface and leaves a device without it."""

from __future__ import annotations

import logging
import sys
import types

import pytest
import torch

from halo.models.attention import inkling2_far_attention as far
from halo.models.attention import inkling2_relative_flex as kernel
from halo.models.attention.inkling2_far_attention import merge_near_far
from tests.common.far_attention_reference import REFERENCE_KERNEL, dense_attention
from tests.cpu.models.test_inkling2_relative_flex import kernel_on_cpu

WIDTH = 8


def _planes(batch, heads, kv_heads, length, extent, seed=0, dtype=torch.float64):
    gen = torch.Generator().manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, generator=gen, dtype=dtype).requires_grad_()

    query, key, value = randn(batch, heads, length, WIDTH), randn(batch, kv_heads, length, WIDTH), None
    value = randn(batch, kv_heads, length, WIDTH)
    return query, key, value, randn(batch, heads, length, extent), randn(batch, heads, length, 1)


def _dense_bias(compact: torch.Tensor) -> torch.Tensor:
    """Upstream's ``gather`` over relative distances: the entry at each query's distance, zero outside the extent."""
    length, extent = compact.shape[2], compact.shape[3]
    index = torch.arange(length)
    distance = index[:, None] - index[None, :]
    picked = compact.gather(-1, distance.clamp(0, extent - 1).expand(*compact.shape[:2], -1, -1))
    return picked.masked_fill((distance < 0) | (distance >= extent), 0.0)


def _near_part(query, key, value, compact, scale, extent):
    """The FlexAttention call of a split layer, written out: scores of the keys closer than ``extent`` and the output and
    normalizer over them, no sink."""
    heads, length = query.shape[1], query.shape[2]
    keys = key.repeat_interleave(heads // key.shape[1], dim=1)
    values = value.repeat_interleave(heads // value.shape[1], dim=1)
    index = torch.arange(length)
    distance = index[:, None] - index[None, :]
    scores = torch.matmul(query, keys.transpose(2, 3)) * scale + _dense_bias(compact)
    scores = scores.masked_fill((distance < 0) | (distance >= extent), float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)
    return torch.matmul(torch.exp(scores - lse.unsqueeze(-1)), values), lse


CASES = {
    "one tile past the extent": (1, 4, 2, 48, 16),
    "batch of two, odd length": (2, 6, 2, 37, 16),
    "one far query": (1, 2, 1, 17, 16),
    "far keys outnumber near ones": (2, 4, 4, 64, 8),
    "extent one": (1, 2, 2, 12, 1),
}


@pytest.mark.parametrize("case", list(CASES))
def test_the_merge_is_the_dense_attention_and_its_gradients(case):
    batch, heads, kv_heads, length, extent = CASES[case]
    scale = WIDTH**-0.5
    planes = _planes(batch, heads, kv_heads, length, extent)
    query, key, value, compact, sinks = planes
    grad_out = torch.randn(
        batch, length, heads, WIDTH, generator=torch.Generator().manual_seed(5), dtype=torch.float64
    )

    expected = dense_attention(query, key, value, _dense_bias(compact), sinks, scale)
    expected_grads = torch.autograd.grad(expected, planes, grad_out)

    near_out, near_lse = _near_part(query, key, value, compact, scale, extent)
    actual = merge_near_far(near_out, near_lse, query, key, value, sinks, scale, extent, REFERENCE_KERNEL)
    actual_grads = torch.autograd.grad(actual, planes, grad_out)

    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
    for name, got, want in zip(("query", "key", "value", "bias", "sinks"), actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-9, atol=1e-9, msg=lambda m, name=name: f"{name}: {m}")


def test_the_far_part_reads_no_output_of_its_own_in_the_backward():
    """The backward hands the kernel the merged output and normalizer: a kernel that checks them sees no far-only ones."""
    batch, heads, kv_heads, length, extent = 1, 4, 2, 40, 16
    scale = WIDTH**-0.5
    planes = _planes(batch, heads, kv_heads, length, extent)
    query, key, value, compact, sinks = planes
    seen = {}

    def backward(grad_out, q, k, v, out, lse, scale):
        seen["out"], seen["lse"] = out, lse
        return REFERENCE_KERNEL.backward(grad_out, q, k, v, out, lse, scale)

    spy = far.FarKernel("spy", REFERENCE_KERNEL.supports, REFERENCE_KERNEL.forward, backward)
    near_out, near_lse = _near_part(query, key, value, compact, scale, extent)
    merged = merge_near_far(near_out, near_lse, query, key, value, sinks, scale, extent, spy)
    merged.sum().backward()
    assert seen["out"].shape == (batch, length - extent, heads, WIDTH)
    torch.testing.assert_close(seen["out"], merged[:, extent:].detach())
    # The merged normalizer counts the near keys and the sink as well, so it is above the far part's own.
    _, far_lse = REFERENCE_KERNEL.forward(
        query.transpose(1, 2)[:, extent:], key.transpose(1, 2)[:, :-extent], value.transpose(1, 2)[:, :-extent], scale
    )
    assert (seen["lse"] > far_lse).all()


def test_a_query_with_no_far_key_attends_to_its_near_keys_and_the_sink_alone():
    batch, heads, kv_heads, length, extent = 1, 2, 1, 30, 16
    scale = WIDTH**-0.5
    query, key, value, compact, sinks = _planes(batch, heads, kv_heads, length, extent)
    near_out, near_lse = _near_part(query, key, value, compact, scale, extent)
    merged = merge_near_far(near_out, near_lse, query, key, value, sinks, scale, extent, REFERENCE_KERNEL)
    share = torch.sigmoid(near_lse - sinks.squeeze(-1))
    expected = (near_out * share.unsqueeze(-1)).transpose(1, 2)
    torch.testing.assert_close(merged[:, :extent], expected[:, :extent], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("which", ["query", "key", "value", "bias", "sinks"])
def test_a_frozen_input_gets_no_gradient_and_the_others_keep_theirs(which):
    batch, heads, kv_heads, length, extent = 1, 4, 2, 40, 16
    scale = WIDTH**-0.5
    planes = _planes(batch, heads, kv_heads, length, extent)
    names = ("query", "key", "value", "bias", "sinks")
    frozen = planes[names.index(which)].detach()
    live = tuple(p if n != which else frozen for p, n in zip(planes, names, strict=True))
    query, key, value, compact, sinks = live
    near_out, near_lse = _near_part(query, key, value, compact, scale, extent)
    merged = merge_near_far(near_out, near_lse, query, key, value, sinks, scale, extent, REFERENCE_KERNEL)
    grads = torch.autograd.grad(merged.square().sum(), [p for p in live if p.requires_grad])
    assert len(grads) == 4 and all(g.abs().sum() > 0 for g in grads)


# ---- through the attention call: the block mask, the split condition and the merge as the model reaches them --------


@pytest.fixture
def reference_on_cpu(monkeypatch):
    far.resolve_far_kernel.cache_clear()
    monkeypatch.setattr(kernel, "_far_kernel_of", lambda query: REFERENCE_KERNEL)
    monkeypatch.setattr(far, "MIN_LENGTH_IN_EXTENTS", 1)
    yield
    far._say_once.cache_clear()


def _attend(planes, positions, mask=None, window=None, scale=WIDTH**-0.5):
    query, key, value, compact, sinks = planes
    return kernel.inkling2_relative_flex_attention(
        torch.nn.Module(),
        query,
        key,
        value,
        mask,
        scale,
        sliding_window=window,
        position_bias=compact.transpose(1, 2).contiguous().transpose(1, 2),
        sinks=sinks,
        position_ids=positions,
    )[0]


@pytest.mark.parametrize(("batch", "length"), [(1, 150), (2, 131), (1, 17)])
def test_a_full_layer_splits_and_equals_the_unsplit_call(reference_on_cpu, batch, length):
    extent = 16
    planes = _planes(batch, 4, 2, length, extent, dtype=torch.float32)
    positions = torch.arange(length).unsqueeze(0)
    grad_out = torch.randn(batch, length, 4, WIDTH, generator=torch.Generator().manual_seed(3))
    with kernel_on_cpu(backend="eager"):
        split = _attend(planes, positions)
        split_grads = torch.autograd.grad(split, planes, grad_out)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(kernel, "_far_kernel_of", lambda query: None)
            whole = _attend(planes, positions)
            whole_grads = torch.autograd.grad(whole, planes, grad_out)
    torch.testing.assert_close(split, whole, rtol=2e-5, atol=2e-5)
    for got, want in zip(split_grads, whole_grads, strict=True):
        torch.testing.assert_close(got, want, rtol=5e-5, atol=5e-5)


def _splits(planes, positions, **kwargs) -> bool:
    query = planes[0]
    return far.far_split_plan(
        query,
        planes[3].shape[-1],
        sliding_window=kwargs.get("window"),
        padded=kwargs.get("mask") is not None,
        position_ids=positions,
        kernel=REFERENCE_KERNEL,
    )


def test_the_split_conditions(monkeypatch):
    far._say_once.cache_clear()
    planes = _planes(1, 4, 2, 40, 16, dtype=torch.float32)
    positions = torch.arange(40).unsqueeze(0)
    assert not _splits(planes, positions), "three extents of length are needed by default"
    monkeypatch.setattr(far, "MIN_LENGTH_IN_EXTENTS", 1)
    assert _splits(planes, positions)
    assert not _splits(planes, positions, window=16), "a sliding layer has no far keys"
    assert not _splits(planes, positions, mask=torch.ones(1, 40, dtype=torch.long)), "padding"
    packed = torch.cat([torch.arange(25), torch.arange(15)]).unsqueeze(0)
    assert not _splits(planes, packed), "packed documents"
    short = _planes(1, 4, 2, 16, 16, dtype=torch.float32)
    assert not _splits(short, torch.arange(16).unsqueeze(0)), "a row no longer than the extent has no far key"
    half_only = far.FarKernel("half", lambda dtype, width: dtype == torch.bfloat16, None, None)
    assert not far.far_split_plan(
        planes[0],
        16,
        sliding_window=None,
        padded=False,
        position_ids=positions,
        kernel=half_only,
    ), "a precision the kernel does not take"


def test_one_unfused_name_turns_the_split_off(monkeypatch):
    planes = _planes(1, 4, 2, 64, 16, dtype=torch.float32)
    monkeypatch.setattr(far, "MIN_LENGTH_IN_EXTENTS", 1)
    monkeypatch.setattr(far, "is_kernel_fused", lambda name: name != "far_attention")
    assert not _splits(planes, torch.arange(64).unsqueeze(0))


def test_a_skipped_layer_says_why_once(monkeypatch, caplog):
    far._say_once.cache_clear()
    monkeypatch.setattr(far, "MIN_LENGTH_IN_EXTENTS", 1)
    planes = _planes(1, 4, 2, 64, 16, dtype=torch.float32)
    packed = torch.cat([torch.arange(40), torch.arange(24)]).unsqueeze(0)
    with caplog.at_level(logging.INFO, logger=far.logger.name):
        for _ in range(3):
            _splits(planes, packed)
    assert [r.getMessage() for r in caplog.records].count(
        "Far-key attention skipped a full layer: the row packs several documents. It runs its whole triangle on "
        "FlexAttention."
    ) == 1


# ---- the FlashAttention-3 adapter and the devices without it ---------------------------------------------------------


def _fake_interface(calls: list) -> types.ModuleType:
    """``flash_attn_interface`` at the pinned source: the low-level ops with the parameter names the adapter passes."""
    module = types.ModuleType("flash_attn_interface")

    def _flash_attn_forward(q, k, v, *, softmax_scale=None, causal=False):
        calls.append(("forward", softmax_scale, causal))
        out, lse = REFERENCE_KERNEL.forward(q.float(), k.float(), v.float(), softmax_scale)
        return out.to(q.dtype), lse, torch.empty(0), torch.empty(0)

    def _flash_attn_backward(dout, q, k, v, out, lse, *, dq, dk, dv, softmax_scale, is_causal, deterministic):
        calls.append(("backward", softmax_scale, is_causal, deterministic))
        for dest, src in zip(
            (dq, dk, dv),
            REFERENCE_KERNEL.backward(dout.float(), q.float(), k.float(), v.float(), out.float(), lse, softmax_scale),
            strict=True,
        ):
            dest.copy_(src)

    module._flash_attn_forward, module._flash_attn_backward = _flash_attn_forward, _flash_attn_backward
    return module


def test_the_adapter_calls_the_interface_by_name_and_returns_its_gradients(monkeypatch):
    calls: list = []
    monkeypatch.setitem(sys.modules, "flash_attn_interface", _fake_interface(calls))
    fa3 = far._flash_attn_3_kernel()
    assert fa3 is not None and fa3.supports(torch.bfloat16, 128) and not fa3.supports(torch.float32, 128)
    assert not fa3.supports(torch.bfloat16, 100) and not fa3.supports(torch.bfloat16, 264)
    q, k, v = (torch.randn(1, 12, h, 8) for h in (4, 2, 2))
    out, lse = fa3.forward(q, k, v, 0.5)
    dq, dk, dv = fa3.backward(torch.ones_like(out), q, k, v, out, lse, 0.5)
    assert (dq.shape, dk.shape, dv.shape) == (q.shape, k.shape, v.shape)
    assert calls == [("forward", 0.5, True), ("backward", 0.5, True, False)]


def test_a_hopper_without_the_interface_says_so_and_keeps_flex(monkeypatch, caplog):
    far.resolve_far_kernel.cache_clear()
    monkeypatch.setitem(sys.modules, "flash_attn_interface", None)  # an import of it raises ImportError
    with caplog.at_level(logging.WARNING, logger=far.logger.name):
        assert far.resolve_far_kernel(9) is None
    assert "Far-key attention is off on this Hopper device" in caplog.text
    far.resolve_far_kernel.cache_clear()


def test_another_architecture_has_no_far_kernel_and_says_so(caplog):
    far.resolve_far_kernel.cache_clear()
    with caplog.at_level(logging.INFO, logger=far.logger.name):
        assert far.resolve_far_kernel(10) is None
    assert "off on SM100" in caplog.text
    far.resolve_far_kernel.cache_clear()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
