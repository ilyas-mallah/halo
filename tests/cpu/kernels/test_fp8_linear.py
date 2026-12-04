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
    [(4096, 2560, 9728, True), (4096, 2560, 1024, False), (1024, 4096, 2560, False), (4096, 1024, 2560, False)],
)
def test_the_shape_gate_is_the_sweep_verdict(monkeypatch, rows, contraction, cols, expected):
    monkeypatch.setattr(fp8_linear, "fused_casts", lambda tensor: True)
    x = torch.empty(1, dtype=torch.bfloat16)
    assert fp8_linear.eligible(rows, contraction, cols, x) is expected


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
