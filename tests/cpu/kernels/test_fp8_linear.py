import pytest
import torch
import torch.nn.functional as F
from torch import nn

from halo.kernels.lowp import fp8_linear


def test_fp8_scales_follow_rows_with_zero_and_small_values():
    x = torch.tensor([[0.0, 0.0], [-4.0, 2.0], [1e-10, -2e-10]], dtype=torch.bfloat16)
    q, scale = fp8_linear.quantize_fp8_rows(x)
    assert q.dtype == torch.float8_e4m3fn
    assert scale.dtype == torch.float32 and scale.shape == (3, 1)
    assert scale[0].item() > 0
    torch.testing.assert_close(scale[1:], x[1:].float().abs().amax(dim=1, keepdim=True) / 448)
    torch.testing.assert_close(q.float() * scale, x.float())


@pytest.mark.parametrize("fp8_backward", [False, True])
def test_fp8_linear_gemm_layouts_and_backward(monkeypatch, fp8_backward):
    gemms = []

    def scaled_mm(a, b, sa, sb, *, out_dtype, use_fast_accum):
        assert a.is_contiguous() and b.t().is_contiguous()
        assert a.dtype == b.dtype == torch.float8_e4m3fn
        assert sa.shape == (a.shape[0], 1) and sb.shape == (1, b.shape[1])
        assert out_dtype == torch.bfloat16 and not use_fast_accum
        gemms.append((a.shape[0], b.shape[1], a.shape[1]))
        return ((a.float() * sa) @ (b.float() * sb)).to(out_dtype)

    monkeypatch.setattr(torch, "_scaled_mm", scaled_mm)
    rng = torch.Generator().manual_seed(42)
    x = torch.randn(2, 16, 48, generator=rng, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(64, 48, generator=rng, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(2, 16, 64, generator=rng, dtype=torch.bfloat16)
    y = fp8_linear._FP8LinearFunction.apply(x, w, fp8_backward)
    assert isinstance(y, torch.Tensor)
    dx, dw = torch.autograd.grad(y, (x, w), g)
    ref = F.linear(x, w)
    ref_grads = torch.autograd.grad(ref, (x, w), g)
    assert gemms == ([(32, 64, 48), (32, 48, 64), (64, 48, 32)] if fp8_backward else [(32, 64, 48)])
    for actual, expected in zip((y, dx, dw), (ref, *ref_grads), strict=True):
        assert actual.dtype == expected.dtype == torch.bfloat16
        error = (actual.float() - expected.float()).norm() / expected.float().norm()
        assert error < 0.05
    if not fp8_backward:
        for actual, expected in zip((dx, dw), ref_grads, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("failure", ["unaligned", "unsupported", "out of memory"])
def test_bf16_fallback_only_for_unsupported_gemms(monkeypatch, failure):
    calls = []

    def scaled_mm(*args, **kwargs):
        calls.append(True)
        raise RuntimeError("CUBLAS_STATUS_NOT_SUPPORTED" if failure == "unsupported" else "CUDA out of memory")

    monkeypatch.setattr(torch, "_scaled_mm", scaled_mm)
    k = 17 if failure == "unaligned" else 32
    a = torch.ones(32, k, dtype=torch.bfloat16)
    b = torch.ones(48, k, dtype=torch.bfloat16)
    if failure == "out of memory":
        with pytest.raises(RuntimeError, match="out of memory"):
            fp8_linear._fp8_mm(a, b)
    else:
        torch.testing.assert_close(fp8_linear._fp8_mm(a, b), a @ b.t(), rtol=0, atol=0)
    assert bool(calls) == (failure != "unaligned")


def test_cpu_forward_preserves_parameter_and_uses_bf16():
    linear = nn.Linear(32, 64, bias=False, dtype=torch.bfloat16)
    weight = linear.weight
    x = torch.ones(32, 32, dtype=torch.bfloat16)
    expected = linear(x)
    fp8_linear.FP8Linear.convert_(linear, fp8_backward=True)
    assert dict(linear.named_parameters()) == {"weight": weight}
    assert linear.weight is weight
    torch.testing.assert_close(linear(x), expected, rtol=0, atol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
