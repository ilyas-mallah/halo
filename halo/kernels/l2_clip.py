"""Fused L2 clip for Inkling 2's ``Inkling2L2Clip`` and ``Inkling2ScaledL2Clip``: their eager fp32 chains (cast,
optional scale, norm, division, clamp, multiplies, cast) as one Triton kernel pair with our own analytic backward.
Each head vector is one program with a masked tail; a run is repeatable and one compile per dtype serves every row count.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels._rowwise import Rowwise, RowwiseSpec

# Rows whose fp32 products the scale's gradient holds at once.
_SCALE_GRAD_ROWS = 4096


def _require_dim(dim: int) -> None:
    if dim < 1:
        raise ValueError(f"a row of {dim} features cannot be clipped")


def _check_scale(x: torch.Tensor, scale: torch.Tensor) -> None:
    if x.numel() % scale.numel() or x.shape[-len(scale.shape) :] != scale.shape:
        raise ValueError(f"x's trailing shape {tuple(x.shape)} does not tile the scale's {tuple(scale.shape)}")


@triton.jit
def _l2_clip_fwd_kernel(
    x_ptr, scale_ptr, out_ptr, norm_ptr, dim, heads, threshold, HAS_SCALE: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    base = row * dim
    head = row % heads
    squares = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, dim, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < dim
        h = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        if HAS_SCALE:
            scale = tl.load(scale_ptr + head * dim + cols, mask=in_col, other=0.0).to(tl.float32)
            h = h * scale
        squares += h * h
    norm = tl.sqrt(tl.sum(squares, axis=0))
    tl.store(norm_ptr + row, norm)
    factor = tl.minimum(threshold / (norm + 1e-6), 1.0)
    for start in range(0, dim, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < dim
        h = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        if HAS_SCALE:
            scale = tl.load(scale_ptr + head * dim + cols, mask=in_col, other=0.0).to(tl.float32)
            h = h * scale
        tl.store(out_ptr + base + cols, (h * factor).to(out_ptr.dtype.element_ty), mask=in_col)


@triton.jit
def _l2_clip_bwd_kernel(
    grad_ptr,
    x_ptr,
    scale_ptr,
    norm_ptr,
    h_grad_ptr,
    dim,
    heads,
    threshold,
    HAS_SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    base = row * dim
    head = row % heads
    norm = tl.load(norm_ptr + row)
    ratio = threshold / (norm + 1e-6)
    dot = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, dim, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < dim
        grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        h = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        if HAS_SCALE:
            scale = tl.load(scale_ptr + head * dim + cols, mask=in_col, other=0.0).to(tl.float32)
            h = h * scale
        dot += grad * h
    # Zero where the row is unclipped or its norm is zero: upstream's autograd of the norm gives no gradient there.
    share = tl.where((ratio <= 1.0) & (norm > 0.0), ratio / (norm * (norm + 1e-6)), 0.0)
    coefficient = share * tl.sum(dot, axis=0)
    for start in range(0, dim, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < dim
        grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        h = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        if HAS_SCALE:
            scale = tl.load(scale_ptr + head * dim + cols, mask=in_col, other=0.0).to(tl.float32)
            h = h * scale
        h_grad = grad * tl.where(ratio <= 1.0, ratio, 1.0) - h * coefficient
        tl.store(h_grad_ptr + base + cols, h_grad.to(h_grad_ptr.dtype.element_ty), mask=in_col)


def _scale_gradient(h_grad: torch.Tensor, x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """``sum_rows(h_grad * x)``, the chain rule through ``h = x * scale``, in fp32 chunks so the transients stay bounded."""
    rows = x.numel() // scale.numel()
    flat_grad, flat_x = h_grad.reshape(rows, *scale.shape), x.reshape(rows, *scale.shape)
    dscale = torch.zeros_like(scale, dtype=torch.float32)
    for start in range(0, rows, _SCALE_GRAD_ROWS):
        stop = min(start + _SCALE_GRAD_ROWS, rows)
        dscale += (flat_grad[start:stop] * flat_x[start:stop].float()).sum(0)
    return dscale.to(scale.dtype)


def _scaled_clip_grads(grad_out, x, scale, norm, h_grad, needs_scale):
    dx = (h_grad * scale.float()).to(x.dtype)
    return dx, _scale_gradient(h_grad, x, scale) if needs_scale else None


_CLIP = RowwiseSpec(_l2_clip_fwd_kernel, _l2_clip_bwd_kernel, reduction=(False,))
# Keep dh in fp32 for both gradients through x.float() * scale.float().
_SCALED_CLIP = RowwiseSpec(
    _l2_clip_fwd_kernel, _l2_clip_bwd_kernel, reduction=(True,), grad_dtype=torch.float32, finish=_scaled_clip_grads
)


def supports_fused_l2_clip(x: torch.Tensor) -> bool:
    """The fused kernels run on CUDA only; CPU (tests, the reference arm's fallback) keeps the eager chain."""
    return x.is_cuda


def fused_l2_clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    """``x.float() * clamp(threshold / (norm + 1e-6), max=1)`` in fp32, stored in ``x``'s dtype, one launch per row.

    With ``h`` the fp32 input, ``n`` its norm and ``g = threshold / (n + 1e-6)``, the backward is
    ``dx = g * grad - h * g * dot(grad, h) / (n * (n + 1e-6))`` on a clipped row (``g <= 1``) and ``grad`` on the rest;
    a zero-norm row gets no norm term, as in upstream's autograd. Tensors keep their stored dtypes.
    """
    _require_dim(x.shape[-1])
    return Rowwise.apply(_CLIP, (1, threshold), None, x)


def fused_scaled_l2_clip(x: torch.Tensor, scale: torch.Tensor, threshold: float) -> torch.Tensor:
    """``(x * scale).float() * clamp(threshold / (norm + 1e-6), max=1)`` in fp32, stored in ``x``'s dtype; ``scale``
    broadcasts over the leading dims. With ``dh`` the backward above on ``h = x * scale``, the input's gradient is
    ``dh * scale`` and the scale's ``sum_rows(dh * x)`` in fp32 chunks, each cast to its stored dtype."""
    dim = scale.shape[-1]
    _require_dim(dim)
    _check_scale(x, scale)
    return Rowwise.apply(_SCALED_CLIP, (scale.numel() // dim, threshold), None, x, scale)


def warm_fused_l2_clip_kernels(
    device: torch.device, x_dtype: torch.dtype, scale_dtype: torch.dtype, dim: int, threshold: float
) -> None:
    """Compile the scaled and unscaled clip kernels, forward and backward, at one row's width and dtypes."""
    options = {"device": device, "requires_grad": True}
    x = torch.zeros(2, 3, dim, dtype=x_dtype, **options)
    scale = torch.zeros(3, dim, dtype=scale_dtype, **options)
    torch.autograd.grad(fused_scaled_l2_clip(x, scale, threshold).sum(), (x, scale))
    torch.autograd.grad(fused_l2_clip(x, threshold).sum(), x)
