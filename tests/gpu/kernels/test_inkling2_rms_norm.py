"""Inkling 2's fused RMS norm (weighted ``Inkling2RMSNorm`` and unweighted ``Inkling2UnweightedRMSNorm``) against the
eager fp32 chain transformers ships: forward and gradients, fp32 and bf16, and at the row's 2304-wide, 4096-token
shape. The fused form computes the same ``(x * rsqrt(mean(x^2) + eps) * weight)`` and its analytic backward, so the
difference is the mean's reduction order and the bf16 casts, bounded well below what a wrong formula would give."""

import torch

from halo.kernels.rms_norm import fused_rms_norm, fused_rms_norm_unweighted
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err, max_abs_rel_err

# bf16: the reduction order moves a value past a rounding boundary in at most a few columns.
_BF16_FWD = 5e-3
_BF16_GRAD = 2e-2
# fp32: the only difference is the mean's reduction order.
_FP32 = 1e-6
# The row's width and a long sequence, as the reference benchmark runs them.
_HIDDEN = 2304
_SEQ = 4096
_EPS = 1e-5


def _eager_weighted(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    input_dtype = x.dtype
    h = x.to(torch.float32)
    variance = h.pow(2).mean(-1, keepdim=True)
    h = h * torch.rsqrt(variance + eps)
    return (weight * h).to(input_dtype)


def _eager_unweighted(x: torch.Tensor, eps: float) -> torch.Tensor:
    input_dtype = x.dtype
    h = x.float()
    h = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + eps)
    return h.to(input_dtype)


def _x(shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator(device=device).manual_seed(0), device=device, dtype=dtype)


def _weight(hidden: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return (
        torch.randn(hidden, generator=torch.Generator(device=device).manual_seed(1), device=device, dtype=dtype) * 0.2
    )


def _bounds(dtype: torch.dtype) -> tuple[float, float]:
    return (_FP32, _FP32) if dtype == torch.float32 else (_BF16_FWD, _BF16_GRAD)


def _weighted(device: torch.device, dtype: torch.dtype, shape: tuple[int, ...]) -> None:
    fwd_tol, grad_tol = _bounds(dtype)
    x = _x(shape, dtype, device).requires_grad_(True)
    weight = _weight(shape[-1], dtype, device).requires_grad_(True)
    actual = fused_rms_norm(x, weight, _EPS)
    actual.pow(2).sum().backward()

    rx = x.detach().clone().requires_grad_(True)
    rw = weight.detach().clone().requires_grad_(True)
    reference = _eager_weighted(rx, rw, _EPS)
    reference.pow(2).sum().backward()

    assert fro_rel_err(actual, reference) <= fwd_tol
    assert fro_rel_err(x.grad, rx.grad) <= grad_tol
    assert fro_rel_err(weight.grad, rw.grad) <= grad_tol


def _unweighted(device: torch.device, dtype: torch.dtype, shape: tuple[int, ...]) -> None:
    fwd_tol, grad_tol = _bounds(dtype)
    x = _x(shape, dtype, device).requires_grad_(True)
    actual = fused_rms_norm_unweighted(x, _EPS)
    # A random upstream gradient, not `pow(2).sum()`: the unweighted norm's squared norm is (almost exactly) one, so
    # that loss's dx is ~2 * eps * x, whose relative error is rounding noise. A fixed-seed gradient makes dx order one.
    grad_output = torch.randn(
        shape, generator=torch.Generator(device=device).manual_seed(2), device=device, dtype=dtype
    )
    actual.backward(grad_output)

    rx = x.detach().clone().requires_grad_(True)
    reference = _eager_unweighted(rx, _EPS)
    reference.backward(grad_output.detach().clone())

    assert fro_rel_err(actual, reference) <= fwd_tol
    assert max_abs_rel_err(x.grad, rx.grad) <= grad_tol
    assert fro_rel_err(x.grad, rx.grad) <= grad_tol


@gpu_test_main(exact_world_size=1, prefix="inkling2_rms_norm")
def run(ctx):
    device = ctx.device
    checks: dict[str, bool] = {}
    for dtype, label in ((torch.float32, "fp32"), (torch.bfloat16, "bf16")):
        record_check(checks, f"weighted_{label}_3x5x17", lambda d=dtype: _weighted(device, d, (3, 5, 17)))
        for rows, hidden in ((7, 48), (_SEQ, _HIDDEN)):
            record_check(
                checks, f"weighted_{label}_{rows}x{hidden}", lambda d=dtype, s=(rows, hidden): _weighted(device, d, s)
            )
            record_check(
                checks,
                f"unweighted_{label}_{rows}x{hidden}",
                lambda d=dtype, s=(rows, hidden): _unweighted(device, d, s),
            )
    return {"checks": checks}


if __name__ == "__main__":
    run()
