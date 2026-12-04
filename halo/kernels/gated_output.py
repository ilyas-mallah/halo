"""Fused gated output projection for Inkling 2's ``Inkling2GatedOutputProjection``: the eager fp32 chain
``(attn_output.float() * sigmoid(gate_proj(hidden).float())).to(attn_output.dtype)`` (a cast, a sigmoid, a cast, a
multiply and a cast) as one Triton kernel pair with our own analytic backward. One program per row-column block with
a masked tail, so the CPU interpreter and the CUDA binary run one body."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# One program's columns, a power of two as ``tl.arange`` takes.
_MAX_BLOCK = 512


def _block(width: int) -> int:
    return min(_MAX_BLOCK, triton.next_power_of_2(width))


def _require_shape(attn_output: torch.Tensor, gate: torch.Tensor) -> None:
    if attn_output.shape != gate.shape:
        raise ValueError(
            f"the gated output's {tuple(attn_output.shape)} does not match its gate projection's {tuple(gate.shape)}"
        )


@triton.jit
def _gated_output_fwd_kernel(attn_ptr, gate_ptr, out_ptr, width, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < width
    base = row * width
    attn = tl.load(attn_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    out = attn * tl.sigmoid(gate)
    tl.store(out_ptr + base + cols, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _gated_output_bwd_kernel(
    dout_ptr, attn_ptr, gate_ptr, dattn_ptr, dgate_ptr, width, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < width
    base = row * width
    dout = tl.load(dout_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    attn = tl.load(attn_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    sigmoid = tl.sigmoid(gate)
    tl.store(dattn_ptr + base + cols, (dout * sigmoid).to(dattn_ptr.dtype.element_ty), mask=mask)
    tl.store(
        dgate_ptr + base + cols,
        (dout * attn * sigmoid * (1.0 - sigmoid)).to(dgate_ptr.dtype.element_ty),
        mask=mask,
    )


def _grid(rows: int, width: int) -> tuple[tuple[int, int], int]:
    return (rows, triton.cdiv(width, _block(width))), _block(width)


class _FusedGatedOutput(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        _require_shape(attn_output, gate)
        attn_output, gate = attn_output.contiguous(), gate.contiguous()
        width = attn_output.shape[-1]
        rows = attn_output.numel() // width
        out = torch.empty_like(attn_output)
        grid, block = _grid(rows, width)
        _gated_output_fwd_kernel[grid](attn_output, gate, out, width, BLOCK=block)
        ctx.save_for_backward(attn_output, gate)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        attn_output, gate = ctx.saved_tensors
        width = attn_output.shape[-1]
        rows = attn_output.numel() // width
        grad_out = grad_out.contiguous()
        dattn, dgate = torch.empty_like(attn_output), torch.empty_like(gate)
        grid, block = _grid(rows, width)
        _gated_output_bwd_kernel[grid](grad_out, attn_output, gate, dattn, dgate, width, BLOCK=block)
        return dattn, dgate


def supports_fused_gated_output(x: torch.Tensor) -> bool:
    """The fused kernel runs on CUDA only; CPU (tests, the reference arm's fallback) keeps the eager mix."""
    return x.is_cuda


def fused_gated_output(attn_output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """``(attn_output.float() * sigmoid(gate.float())).to(attn_output.dtype)`` in fp32, one launch per row-column
    tile. The analytic backward is the chain rule through the sigmoid and the multiply."""
    return _FusedGatedOutput.apply(attn_output, gate)


def warm_fused_gated_output_kernels(device: torch.device, dtype: torch.dtype, width: int) -> None:
    """Compile the forward and backward kernels at one row width and dtype."""
    options = {"device": device, "requires_grad": True}
    attn_output = torch.zeros(2, width, dtype=dtype, **options)
    gate = torch.zeros(2, width, dtype=dtype, **options)
    torch.autograd.grad(fused_gated_output(attn_output, gate).sum(), (attn_output, gate))
