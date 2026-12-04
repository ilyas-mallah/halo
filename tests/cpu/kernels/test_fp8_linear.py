import weakref

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from halo.kernels.lowp import fp8_linear


def _state(x):
    return fp8_linear.FP8State(activation=fp8_linear._DelayedScale.like(x), gradient=fp8_linear._DelayedScale.like(x))


def _scaled_mm(a, b, scale_a, scale_b, *, out_dtype, use_fast_accum):
    """What ``torch._scaled_mm`` accepts: a row major first operand and a column major second one, nothing else.

    cuBLASLt refuses any other pair with "Only multiplication of row-major and column-major matrices is supported",
    so the second operand is checked for the transposed view's strides and not for contiguity.
    """
    assert a.dtype == b.dtype == torch.float8_e4m3fn
    assert a.is_contiguous(), f"the first operand must be row major, got strides {a.stride()}"
    assert b.stride() == (1, b.shape[0]), f"the second operand must be column major, got strides {b.stride()}"
    assert scale_a.ndim == 0 and scale_b.ndim == 0
    assert out_dtype == torch.bfloat16 and use_fast_accum
    _scaled_mm.calls.append((a.shape[0], b.shape[1], a.shape[1]))
    return ((a.float() * scale_a) @ (b.float() * scale_b)).to(out_dtype)


def test_the_three_gemms_take_the_operand_orientations_the_sweep_timed(monkeypatch):
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    _scaled_mm.calls = []
    rng = torch.Generator().manual_seed(7)
    x = torch.randn(2, 32, 64, generator=rng, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(48, 64, generator=rng, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(2, 32, 48, generator=rng, dtype=torch.bfloat16)
    state = _state(x.reshape(-1, 64))
    y = fp8_linear._FP8LinearFunction.apply(x, w, state, True)
    dx, dw = torch.autograd.grad(y, (x, w), g)
    assert _scaled_mm.calls == [(64, 48, 64), (64, 64, 48), (48, 64, 64)]
    ref = F.linear(x, w)
    ref_dx, ref_dw = torch.autograd.grad(ref, (x, w), g)
    for actual, expected in zip((y, dx, dw), (ref, ref_dx, ref_dw), strict=True):
        assert actual.dtype == expected.dtype == torch.bfloat16
        error = (actual.float() - expected.float()).norm() / expected.float().norm()
        assert error < 0.1


def test_backward_in_bf16_leaves_the_gradients_exact(monkeypatch):
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    _scaled_mm.calls = []
    rng = torch.Generator().manual_seed(11)
    x = torch.randn(64, 32, generator=rng, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(48, 32, generator=rng, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(64, 48, generator=rng, dtype=torch.bfloat16)
    y = fp8_linear._FP8LinearFunction.apply(x, w, _state(x), False)
    dx, dw = torch.autograd.grad(y, (x, w), g)
    ref_dx, ref_dw = torch.autograd.grad(F.linear(x, w), (x, w), g)
    assert len(_scaled_mm.calls) == 1
    torch.testing.assert_close(dx, ref_dx, rtol=0, atol=0)
    torch.testing.assert_close(dw, ref_dw, rtol=0, atol=0)


def test_the_activation_scale_is_the_abs_max_of_the_previous_call(monkeypatch):
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    _scaled_mm.calls = []
    scales = []
    real = fp8_linear._scaled

    def record(a, b, scale_a, scale_b):
        scales.append(float(scale_a))
        return real(a, b, scale_a, scale_b)

    monkeypatch.setattr(fp8_linear, "_scaled", record)
    w = torch.full((32, 32), 0.5, dtype=torch.bfloat16)
    state = _state(torch.zeros(32, 32, dtype=torch.bfloat16))
    first = torch.full((32, 32), 2.0, dtype=torch.bfloat16)
    second = torch.full((32, 32), 4.0, dtype=torch.bfloat16)
    fp8_linear._FP8LinearFunction.apply(first, w, state, False)
    fp8_linear._FP8LinearFunction.apply(second, w, state, False)
    torch.testing.assert_close(torch.tensor(scales[0]), torch.tensor(2.0 / 448))
    torch.testing.assert_close(torch.tensor(scales[1]), torch.tensor(2.0 / 448))
    torch.testing.assert_close(state.activation.amax, torch.tensor(4.0))


def test_a_weight_quantizes_once_per_optimizer_step(monkeypatch):
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    monkeypatch.setattr(fp8_linear, "_holds", lambda tokens: True)
    _scaled_mm.calls = []
    cast_calls = []
    real = fp8_linear.cast

    def counting(x, amax, **kwargs):
        cast_calls.append(x)
        return real(x, amax, **kwargs)

    monkeypatch.setattr(fp8_linear, "cast", counting)
    w = torch.randn(32, 32, dtype=torch.bfloat16)
    state = _state(torch.zeros(32, 32, dtype=torch.bfloat16))
    x = torch.randn(32, 32, dtype=torch.bfloat16)
    fp8_linear._FP8LinearFunction.apply(x, w, state, False)
    fp8_linear._FP8LinearFunction.apply(x, w, state, False)
    assert [tensor is w for tensor in cast_calls].count(True) == 1
    with torch.no_grad():
        w.add_(1.0)
    fp8_linear._FP8LinearFunction.apply(x, w, state, False)
    assert [tensor is w for tensor in cast_calls].count(True) == 2


def test_a_rejected_scaled_matmul_falls_back_to_bf16(monkeypatch):
    def rejected(*args, **kwargs):
        raise RuntimeError("CUBLAS_STATUS_NOT_SUPPORTED")

    monkeypatch.setattr(torch, "_scaled_mm", rejected)
    rng = torch.Generator().manual_seed(3)
    x = torch.randn(16, 32, generator=rng, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(48, 32, generator=rng, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(16, 48, generator=rng, dtype=torch.bfloat16)
    y = fp8_linear._FP8LinearFunction.apply(x, w, _state(x), True)
    dx, dw = torch.autograd.grad(y, (x, w), g)
    ref_dx, ref_dw = torch.autograd.grad(F.linear(x, w), (x, w), g)
    torch.testing.assert_close(y, F.linear(x, w), rtol=0, atol=0)
    torch.testing.assert_close(dx, ref_dx, rtol=0, atol=0)
    torch.testing.assert_close(dw, ref_dw, rtol=0, atol=0)


def test_a_real_fault_propagates(monkeypatch):
    def fault(*args, **kwargs):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(torch, "_scaled_mm", fault)
    x = torch.ones(16, 32, dtype=torch.bfloat16)
    w = torch.ones(48, 32, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="out of memory"):
        fp8_linear._FP8LinearFunction.apply(x, w, _state(x), False)


@pytest.mark.parametrize(
    ("rows", "contraction", "cols", "expected"),
    [
        (4096, 2560, 9728, True),
        (16384, 9728, 2560, True),
        (1024, 4096, 2560, True),
        (4096, 2560, 1024, False),
        (4096, 1024, 2560, False),
        (512, 2560, 9728, False),
    ],
)
def test_the_shape_gate_is_the_sweep_verdict(monkeypatch, rows, contraction, cols, expected):
    monkeypatch.setattr(fp8_linear, "fused_casts", lambda tensor: True)
    x = torch.empty(1, dtype=torch.bfloat16)
    assert fp8_linear.eligible(rows, contraction, cols, x) is expected


def test_the_token_floor_is_a_fit_through_the_measured_pipeline_speedups():
    """Not a bare 4096: the three batches the sweep timed, 1.15x at 1024, 1.40x at 4096 and 1.58x at 16384, cross one by
    the margin at 776 tokens, which is where a cast chain proportional to the tokens stops paying for the GEMM's saving."""
    assert 700 < fp8_linear._crossover() < 800
    assert fp8_linear.MIN_TOKENS == 777
    assert all(rows >= fp8_linear.MIN_TOKENS for rows, _ in fp8_linear.MEASURED_PIPELINE)
    assert fp8_linear.MEASURED_PIPELINE[0][1] > 1 + fp8_linear.COST_MARGIN


def test_a_device_without_the_scaled_matmul_is_declined():
    x = torch.ones(4096, 2560, dtype=torch.bfloat16)
    assert not fp8_linear.eligible(4096, 2560, 9728, x)


def test_cpu_forward_preserves_parameter_and_uses_bf16():
    linear = nn.Linear(32, 64, bias=False, dtype=torch.bfloat16)
    weight = linear.weight
    x = torch.ones(4096, 32, dtype=torch.bfloat16)
    expected = linear(x)
    fp8_linear.FP8Linear.convert_(linear, fp8_backward=True)
    assert dict(linear.named_parameters()) == {"weight": weight}
    assert linear.weight is weight
    assert "_fp8_state" not in linear.__dict__
    torch.testing.assert_close(linear(x), expected, rtol=0, atol=0)


def test_a_step_that_declines_the_budget_holds_nothing(monkeypatch):
    """The other arm of the memory budget: the same arithmetic, no cached weight copies, and the activation cast again
    in backward from the BF16 input instead of a held transposed copy."""
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    _scaled_mm.calls = []
    casts = []
    real = fp8_linear.cast

    def counting(x, amax, **kwargs):
        casts.append(x.shape)
        return real(x, amax, **kwargs)

    monkeypatch.setattr(fp8_linear, "cast", counting)
    x = torch.randn(8, 16, 32, dtype=torch.bfloat16)
    w = torch.randn(32, 32, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(8, 16, 32, dtype=torch.bfloat16)
    state = fp8_linear.FP8State(activation=fp8_linear._DelayedScale.like(x), gradient=fp8_linear._DelayedScale.like(x))
    assert state.holds(w, 128) is False
    y = fp8_linear._FP8LinearFunction.apply(x, w, state, True)
    torch.autograd.grad(y, (w,), g)
    # the weight, the input, then the input again for its transposed copy in backward and the gradient; nothing cached
    assert len(state.weight_cache) == 0
    assert casts == [(32, 32), (128, 32), (128, 32), (128, 32)]


def test_holding_and_declining_a_step_compute_the_same_numbers(monkeypatch):
    """The budget trades memory for a cast, never the arithmetic: both arms must match bit for bit."""
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    _scaled_mm.calls = []
    rng = torch.Generator().manual_seed(5)
    x = torch.randn(4, 128, 64, generator=rng, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(96, 64, generator=rng, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(4, 128, 96, generator=rng, dtype=torch.bfloat16)
    results = []
    for hold in (True, False):
        monkeypatch.setattr(fp8_linear, "_holds", lambda tokens, hold=hold: hold)
        xc = x.detach().clone().requires_grad_(True)
        wc = w.detach().clone().requires_grad_(True)
        state = fp8_linear.FP8State(
            activation=fp8_linear._DelayedScale.like(xc.reshape(-1, 64)),
            gradient=fp8_linear._DelayedScale.like(xc.reshape(-1, 64)),
        )
        y = fp8_linear._FP8LinearFunction.apply(xc, wc, state, True)
        dx, dw = torch.autograd.grad(y, (xc, wc), g)
        results.append((y, dx, dw))
    for actual, expected in zip(results[0], results[1], strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_the_estimate_prices_the_held_weight_copies_and_no_activation(monkeypatch):
    """Two FP8 copies of every eligible weight, and the same whatever the micro batch: the transposed activation copy is
    cast in backward rather than held, so no activation enters the estimate."""
    monkeypatch.setattr(fp8_linear, "_CONVERTED", weakref.WeakSet())
    wide = nn.Linear(2048, 4096, bias=False, dtype=torch.bfloat16)
    narrow = nn.Linear(2048, 1024, bias=False, dtype=torch.bfloat16)
    for linear in (wide, narrow):
        fp8_linear.FP8Linear.convert_(linear, fp8_backward=True)
    assert fp8_linear._step_estimate(8) == 2 * 2048 * 4096
    assert fp8_linear._step_estimate(65536) == 2 * 2048 * 4096


def test_the_budget_is_free_bytes_over_the_estimate_growth_and_headroom(monkeypatch):
    monkeypatch.setattr(fp8_linear, "_step_estimate", lambda tokens: 1000)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 500)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 400)
    gib = 2**30
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (fp8_linear.HEADROOM_BYTES + 1100, 140 * gib))
    assert fp8_linear._holds(4096) is True
    # a run with no peak above what is allocated now has no growth to measure, so its first step declines
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 400)
    assert fp8_linear._holds(4096) is False
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 500)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (fp8_linear.HEADROOM_BYTES + 1099, 140 * gib))
    assert fp8_linear._holds(4096) is False
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (fp8_linear.HEADROOM_BYTES + 1100 + 100, 140 * gib))
    assert fp8_linear._holds(4096) is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
