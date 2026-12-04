"""Fused residual adds for Inkling 2's decoder layers: the eager fp32 sums ``block_residual.float() +
post_attention_convolution_output.float()`` and ``(residual + post_mlp_convolution_output).to(dtype)`` (two casts and
an add, then an add and a cast) as one Triton kernel pair with our own analytic backward. The same ``a + b`` body
serves both sites; only the output dtype differs, so the CPU interpreter and the CUDA binary run one program per
row-column block with a masked tail."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels._rowwise import Rowwise, RowwiseSpec, validate_same_shape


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


_RESIDUAL_ADD = RowwiseSpec(_residual_add_fwd_kernel, _residual_add_bwd_kernel, save_inputs=False)


def supports_fused_residual_add(x: torch.Tensor) -> bool:
    """The fused kernel runs on CUDA only; CPU (tests, the reference arm's fallback) keeps the eager add."""
    return x.is_cuda


def fused_residual_add(block_residual: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
    """``block_residual.float() + hidden_states.float()`` in fp32, one launch per row-column tile. Both inputs and
    the output round through fp32 exactly as upstream's two casts and add do."""
    return fused_residual_downcast(block_residual, hidden_states, torch.float32)


def fused_residual_downcast(residual: torch.Tensor, hidden_states: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """``(residual + hidden_states).to(dtype)`` in fp32, one launch per row-column tile."""
    validate_same_shape(residual, hidden_states)
    return Rowwise.apply(_RESIDUAL_ADD, (), dtype, residual, hidden_states)


def warm_fused_residual_add_kernels(device: torch.device, dtype: torch.dtype, width: int) -> None:
    """Compile the forward and backward kernels at one row width and dtype."""
    options = {"device": device, "requires_grad": True}
    block_residual = torch.zeros(2, width, dtype=dtype, **options)
    hidden_states = torch.zeros(2, width, dtype=dtype, **options)
    torch.autograd.grad(fused_residual_add(block_residual, hidden_states).sum(), (block_residual, hidden_states))
    residual = torch.zeros_like(block_residual, dtype=torch.float32, requires_grad=True)
    torch.autograd.grad(fused_residual_downcast(residual, hidden_states, dtype).sum(), (residual, hidden_states))
