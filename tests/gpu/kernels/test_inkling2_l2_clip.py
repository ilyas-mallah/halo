"""Inkling 2's fused L2 clip (``Inkling2L2Clip`` and ``Inkling2ScaledL2Clip``) against the eager fp32 chain transformers
ships: forward and gradients, fp32 and bf16, at the 4096-token shapes of the reference run (48 query heads x 128 and
x 16 for the relative bias, 8 key heads x 128), with clipped, unclipped and all-zero rows and a random upstream
gradient. The fused form computes the same ``h * clamp(threshold / (norm + 1e-6), max=1)`` and its analytic backward,
so the difference is the norm's reduction order and the bf16 casts, bounded well below what a wrong formula would give."""

import torch

from halo.kernels.l2_clip import fused_l2_clip, fused_scaled_l2_clip
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err

# bf16: the reduction order moves a value past a rounding boundary in at most a few columns.
_BF16_FWD = 5e-3
_BF16_GRAD = 2e-2
# fp32: the only difference is the norm's reduction order.
_FP32 = 1e-6
_SEQ = 4096
# The release's thresholds: the query and key norms, and the relative-bias norm.
_QK_THRESHOLD = 22.627416997969522
_REL_THRESHOLD = 8.0


def _eager_unscaled(x: torch.Tensor, threshold: float) -> torch.Tensor:
    input_dtype = x.dtype
    h = x.float()
    norm = torch.linalg.vector_norm(h, dim=-1, keepdim=True)
    return (h * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(input_dtype)


def _eager_scaled(x: torch.Tensor, scale: torch.Tensor, threshold: float) -> torch.Tensor:
    input_dtype = x.dtype
    h = x.float() * scale.float()
    norm = torch.linalg.vector_norm(h, dim=-1, keepdim=True)
    return (h * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(input_dtype)


def _inputs(shape: tuple[int, ...], dtype: torch.dtype, device: torch.device, seed: int) -> torch.Tensor:
    x = torch.randn(shape, generator=torch.Generator(device=device).manual_seed(seed), device=device, dtype=dtype)
    # Head 0 of every token is always clipped and head 1 never is; the first vector of each is all zero.
    x[..., 0, :] *= 8.0
    x[..., 1, :] *= 0.02
    x[..., 0, 0] = 0
    x[..., 1, 0] = 0
    return x


def _grad(shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator(device=device).manual_seed(3), device=device, dtype=dtype)


def _bounds(dtype: torch.dtype) -> tuple[float, float]:
    return (_FP32, _FP32) if dtype == torch.float32 else (_BF16_FWD, _BF16_GRAD)


def _thresholds(dim: int) -> tuple[float, float]:
    """The unscaled key-norm threshold and the scaled threshold at this width."""
    return _QK_THRESHOLD, _REL_THRESHOLD if dim == 16 else _QK_THRESHOLD


def _unscaled(device: torch.device, dtype: torch.dtype, shape: tuple[int, ...]) -> None:
    _, grad_tol = _bounds(dtype)
    threshold = _QK_THRESHOLD
    x = _inputs(shape, dtype, device, 0).requires_grad_(True)
    grad = _grad(shape, dtype, device)
    out = fused_l2_clip(x, threshold)
    out.backward(grad)

    rx = x.detach().clone().requires_grad_(True)
    reference = _eager_unscaled(rx, threshold)
    reference.backward(grad.detach().clone())

    assert fro_rel_err(out.detach(), reference.detach()) <= _bounds(dtype)[0]
    assert fro_rel_err(x.grad, rx.grad) <= grad_tol


def _scaled(device: torch.device, dtype: torch.dtype, shape: tuple[int, int, int]) -> None:
    fwd_tol, grad_tol = _bounds(dtype)
    _, threshold = _thresholds(shape[-1])
    x = _inputs(shape, dtype, device, 1).requires_grad_(True)
    scale = (
        torch.randn(shape[-2:], generator=torch.Generator(device=device).manual_seed(2), device=device, dtype=dtype)
        + 1.0
    ).requires_grad_(True)
    grad = _grad(shape, dtype, device)
    out = fused_scaled_l2_clip(x, scale, threshold)
    out.backward(grad)

    rx = x.detach().clone().requires_grad_(True)
    rs = scale.detach().clone().requires_grad_(True)
    reference = _eager_scaled(rx, rs, threshold)
    reference.backward(grad.detach().clone())

    assert fro_rel_err(out.detach(), reference.detach()) <= fwd_tol
    assert fro_rel_err(x.grad, rx.grad) <= grad_tol
    assert fro_rel_err(scale.grad, rs.grad) <= grad_tol


@gpu_test_main(exact_world_size=1, prefix="inkling2_l2_clip")
def run(ctx):
    device = ctx.device
    checks: dict[str, bool] = {}
    for dtype, label in ((torch.float32, "fp32"), (torch.bfloat16, "bf16")):
        for tokens, heads, dim in ((7, 4, 32), (_SEQ, 48, 128), (_SEQ, 48, 16), (_SEQ, 8, 128)):
            shape = (tokens, heads, dim)
            record_check(
                checks, f"unscaled_{label}_{tokens}x{heads}x{dim}", lambda d=dtype, s=shape: _unscaled(device, d, s)
            )
            record_check(
                checks, f"scaled_{label}_{tokens}x{heads}x{dim}", lambda d=dtype, s=shape: _scaled(device, d, s)
            )
    return {"checks": checks}


if __name__ == "__main__":
    run()
