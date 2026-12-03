"""Fused RMS norm for Inkling 2's eager float32 chains: one Triton kernel pair does the cast to fp32, the squared
mean, the reciprocal root and the weight scale of ``Inkling2RMSNorm`` and its looped copies, with the weight optional
for ``Inkling2UnweightedRMSNorm``. Each row is one program with a masked tail, so a run is repeatable and one compile
per input and weight dtype serves every row count. The backward is our own, as upstream's runs as an eager chain of a
cast, a square, a mean, a reciprocal root, two multiplies and another cast per call.

The forward matches the eager form ``(x * rsqrt(mean(x^2) + eps) * weight)`` computed in fp32 and stored in ``x``'s
dtype, with ``weight`` read at its own dtype (bf16 under the 1gpu run, up-cast to fp32 exactly) and None for the
unweighted form. The analytic gradient is ``dx = rstd * grad * weight - x * rstd^3 * mean(grad * weight * x)`` and
``dweight = sum_rows(grad * x * rstd)``; the kernels keep ``grad``, ``x`` and ``weight`` at their stored dtypes and do
the arithmetic in fp32, which is how upstream's autograd rounds them too.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# One program's columns, a power of two as ``tl.arange`` takes.
_MAX_BLOCK = 512
# Rows whose fp32 products the norm weight's gradient holds at once.
_WEIGHT_GRAD_ROWS = 4096


def _block(hidden: int) -> int:
    return min(_MAX_BLOCK, triton.next_power_of_2(hidden))


def _require_row(hidden: int) -> None:
    if hidden < 1:
        raise ValueError(f"a row of {hidden} features cannot be normalized")


@triton.jit
def _rms_norm_fwd_kernel(
    x_ptr, weight_ptr, out_ptr, rstd_ptr, hidden, eps, HAS_WEIGHT: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    base = row * hidden
    squares = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + base + cols, mask=cols < hidden, other=0.0).to(tl.float32)
        squares += x * x
    rstd = tl.rsqrt(tl.sum(squares, axis=0) / hidden + eps)
    tl.store(rstd_ptr + row, rstd)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        if HAS_WEIGHT:
            weight = tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
            y = (x * rstd) * weight
        else:
            y = x * rstd
        tl.store(out_ptr + base + cols, y.to(out_ptr.dtype.element_ty), mask=in_col)


@triton.jit
def _rms_norm_bwd_kernel(
    grad_ptr, x_ptr, weight_ptr, rstd_ptr, dx_ptr, hidden, HAS_WEIGHT: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    base = row * hidden
    rstd = tl.load(rstd_ptr + row)
    dot = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        if HAS_WEIGHT:
            weight = tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
            dot += grad * weight * x
        else:
            dot += grad * x
    coefficient = rstd * rstd * rstd * tl.sum(dot, axis=0) / hidden
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        if HAS_WEIGHT:
            weight = tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
            dx = grad * weight * rstd - x * coefficient
        else:
            dx = grad * rstd - x * coefficient
        tl.store(dx_ptr + base + cols, dx.to(dx_ptr.dtype.element_ty), mask=in_col)


def _weight_gradient(grad_out: torch.Tensor, x: torch.Tensor, rstd: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``sum_rows(grad * x * rstd)`` accumulated in chunks, so the peak fp32 transients stay bounded at any row count."""
    rows = x.shape[0]
    dweight = torch.zeros_like(weight, dtype=torch.float32)
    for start in range(0, rows, _WEIGHT_GRAD_ROWS):
        stop = min(start + _WEIGHT_GRAD_ROWS, rows)
        scale = rstd[start:stop].view(-1, 1)
        dweight += (grad_out[start:stop].float() * (x[start:stop].float() * scale)).sum(0)
    return dweight.to(weight.dtype)


class _FusedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        _require_row(weight.numel())
        x, weight = x.contiguous(), weight.contiguous()
        if x.shape[-1] != weight.numel():
            raise ValueError(f"x's {x.shape[-1]} features do not match the norm weight's {weight.numel()}")
        hidden = weight.numel()
        out = torch.empty_like(x)
        rstd = torch.empty(x.numel() // hidden, device=x.device, dtype=torch.float32)
        _rms_norm_fwd_kernel[(rstd.numel(),)](
            x, weight, out, rstd, hidden, eps, HAS_WEIGHT=True, BLOCK=_block(hidden)
        )
        ctx.save_for_backward(x, weight, rstd)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x, weight, rstd = ctx.saved_tensors
        hidden = weight.numel()
        grad_out = grad_out.contiguous()
        dx = torch.empty_like(x)
        _rms_norm_bwd_kernel[(rstd.numel(),)](
            grad_out, x, weight, rstd, dx, hidden, HAS_WEIGHT=True, BLOCK=_block(hidden)
        )
        dweight = _weight_gradient(grad_out, x, rstd, weight) if ctx.needs_input_grad[1] else None
        return dx, dweight, None


class _FusedUnweightedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, eps: float) -> torch.Tensor:
        hidden = x.shape[-1]
        _require_row(hidden)
        x = x.contiguous()
        out = torch.empty_like(x)
        rows = x.numel() // hidden
        rstd = torch.empty(rows, device=x.device, dtype=torch.float32)
        _rms_norm_fwd_kernel[(rows,)](x, x, out, rstd, hidden, eps, HAS_WEIGHT=False, BLOCK=_block(hidden))
        ctx.save_for_backward(x, rstd)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x, rstd = ctx.saved_tensors
        hidden = x.shape[-1]
        grad_out = grad_out.contiguous()
        dx = torch.empty_like(x)
        _rms_norm_bwd_kernel[(rstd.numel(),)](
            grad_out, x, x, rstd, dx, hidden, HAS_WEIGHT=False, BLOCK=_block(hidden)
        )
        return dx, None


def supports_fused_rms_norm(x: torch.Tensor) -> bool:
    """The fused kernels run on CUDA only; CPU (tests, the reference arm's fallback) keeps the eager chain."""
    return x.is_cuda


def fused_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """``(x * rsqrt(mean(x^2) + eps) * weight)`` in fp32, stored in ``x``'s dtype, one launch per row."""
    return _FusedRMSNorm.apply(x, weight, eps)


def fused_rms_norm_unweighted(x: torch.Tensor, eps: float) -> torch.Tensor:
    """``x * rsqrt(mean(x^2) + eps)`` in fp32, stored in ``x``'s dtype, one launch per row."""
    return _FusedUnweightedRMSNorm.apply(x, eps)


def warm_fused_rms_norm_kernels(device: torch.device, dtype: torch.dtype, weight_dtype: torch.dtype, hidden: int, eps: float) -> None:
    """Compile the weighted and unweighted norm kernels, forward and backward, at one row's width and dtypes."""
    options = {"device": device, "requires_grad": True}
    x = torch.zeros(2, hidden, dtype=dtype, **options)
    weight = torch.zeros(hidden, dtype=weight_dtype, **options)
    torch.autograd.grad(fused_rms_norm(x, weight, eps).sum(), (x, weight))
    torch.autograd.grad(fused_rms_norm_unweighted(x, eps).sum(), x)
