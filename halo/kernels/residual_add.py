"""Fused residual adds for Inkling 2's decoder layers: the eager fp32 sums ``block_residual.float() +
post_attention_convolution_output.float()`` and ``(residual + post_mlp_convolution_output).to(dtype)`` (two casts and
an add, then an add and a cast) as one Triton kernel pair with our own analytic backward. The same ``a + b`` body
serves both sites; only the output dtype differs, so the CPU interpreter and the CUDA binary run one program per
row-column block with a masked tail."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# One program's columns, a power of two as ``tl.arange`` takes.
_MAX_BLOCK = 512


def _block(width: int) -> int:
    return min(_MAX_BLOCK, triton.next_power_of_2(width))


def _require_shape(a: torch.Tensor, b: torch.Tensor) -> None:
    if a.shape != b.shape:
        raise ValueError(f"the residual's {tuple(a.shape)} does not match {tuple(b.shape)}")


@triton.jit
def _residual_add_fwd_kernel(a_ptr, b_ptr, out_ptr, width, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < width
    base = row * width
    a = tl.load(a_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + base + cols, (a + b).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _residual_add_bwd_kernel(dout_ptr, da_ptr, db_ptr, width, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < width
    base = row * width
    dout = tl.load(dout_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(da_ptr + base + cols, dout.to(da_ptr.dtype.element_ty), mask=mask)
    tl.store(db_ptr + base + cols, dout.to(db_ptr.dtype.element_ty), mask=mask)


def _grid(rows: int, width: int) -> tuple[tuple[int, int], int]:
    return (rows, triton.cdiv(width, _block(width))), _block(width)


class _FusedResidualAdd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        _require_shape(a, b)
        a, b = a.contiguous(), b.contiguous()
        width = a.shape[-1]
        rows = a.numel() // width
        out = torch.empty(a.shape, dtype=out_dtype, device=a.device)
        grid, block = _grid(rows, width)
        _residual_add_fwd_kernel[grid](a, b, out, width, BLOCK=block)
        ctx.a_dtype, ctx.b_dtype = a.dtype, b.dtype
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        width = grad_out.shape[-1]
        rows = grad_out.numel() // width
        grad_out = grad_out.contiguous()
        da = torch.empty(grad_out.shape, dtype=ctx.a_dtype, device=grad_out.device)
        db = torch.empty(grad_out.shape, dtype=ctx.b_dtype, device=grad_out.device)
        grid, block = _grid(rows, width)
        _residual_add_bwd_kernel[grid](grad_out, da, db, width, BLOCK=block)
        return da, db, None


def supports_fused_residual_add(x: torch.Tensor) -> bool:
    """The fused kernel runs on CUDA only; CPU (tests, the reference arm's fallback) keeps the eager add."""
    return x.is_cuda


def fused_residual_add(block_residual: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
    """``block_residual.float() + hidden_states.float()`` in fp32, one launch per row-column tile. Both inputs and
    the output round through fp32 exactly as upstream's two casts and add do."""
    return _FusedResidualAdd.apply(block_residual, hidden_states, torch.float32)


def fused_residual_downcast(residual: torch.Tensor, hidden_states: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """``(residual + hidden_states).to(dtype)`` in fp32, one launch per row-column tile."""
    return _FusedResidualAdd.apply(residual, hidden_states, dtype)


def warm_fused_residual_add_kernels(device: torch.device, dtype: torch.dtype, width: int) -> None:
    """Compile the forward and backward kernels at one row width and dtype."""
    options = {"device": device, "requires_grad": True}
    block_residual = torch.zeros(2, width, dtype=dtype, **options)
    hidden_states = torch.zeros(2, width, dtype=dtype, **options)
    torch.autograd.grad(fused_residual_add(block_residual, hidden_states).sum(), (block_residual, hidden_states))
    residual = torch.zeros_like(block_residual, dtype=torch.float32, requires_grad=True)
    torch.autograd.grad(fused_residual_downcast(residual, hidden_states, dtype).sum(), (residual, hidden_states))
