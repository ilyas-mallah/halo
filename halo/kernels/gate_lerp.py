"""Fused gate lerp for Inkling-2-Mini's ``Inkling2LoopMessageGate``: the eager fp32 mix ``(1 - forget) * hidden +
gain * message`` (a subtract, two multiplies, an add) as one Triton kernel pair with our own analytic backward. One
program per row and column block with a masked tail, so the CPU interpreter and the CUDA binary run one body."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# One program's columns, a power of two as ``tl.arange`` takes.
_MAX_BLOCK = 512


def _block(width: int) -> int:
    return min(_MAX_BLOCK, triton.next_power_of_2(width))


def _require_shape(forget: torch.Tensor, gain: torch.Tensor, hidden: torch.Tensor, message: torch.Tensor) -> None:
    for name, tensor in (
        ("forget_gate", forget),
        ("message_gate", gain),
        ("hidden_states", hidden),
        ("message", message),
    ):
        if tensor.shape != forget.shape:
            raise ValueError(f"{name}'s {tuple(tensor.shape)} does not match forget_gate's {tuple(forget.shape)}")


@triton.jit
def _gate_lerp_fwd_kernel(forget_ptr, gain_ptr, hidden_ptr, message_ptr, out_ptr, width, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < width
    base = row * width
    forget = tl.load(forget_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    gain = tl.load(gain_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    hidden = tl.load(hidden_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    message = tl.load(message_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    out = (1.0 - forget) * hidden + gain * message
    tl.store(out_ptr + base + cols, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _gate_lerp_bwd_kernel(
    dout_ptr,
    forget_ptr,
    gain_ptr,
    hidden_ptr,
    message_ptr,
    dforget_ptr,
    dgain_ptr,
    dhidden_ptr,
    dmessage_ptr,
    width,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < width
    base = row * width
    dout = tl.load(dout_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    forget = tl.load(forget_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    gain = tl.load(gain_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    hidden = tl.load(hidden_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    message = tl.load(message_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(dforget_ptr + base + cols, (-hidden * dout).to(dforget_ptr.dtype.element_ty), mask=mask)
    tl.store(dgain_ptr + base + cols, (message * dout).to(dgain_ptr.dtype.element_ty), mask=mask)
    tl.store(dhidden_ptr + base + cols, ((1.0 - forget) * dout).to(dhidden_ptr.dtype.element_ty), mask=mask)
    tl.store(dmessage_ptr + base + cols, (gain * dout).to(dmessage_ptr.dtype.element_ty), mask=mask)


def _grid(rows: int, width: int) -> tuple[tuple[int, int], int]:
    return (rows, triton.cdiv(width, _block(width))), _block(width)


class _FusedGateLerp(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, forget: torch.Tensor, gain: torch.Tensor, hidden: torch.Tensor, message: torch.Tensor
    ) -> torch.Tensor:
        _require_shape(forget, gain, hidden, message)
        forget, gain, hidden, message = (
            forget.contiguous(),
            gain.contiguous(),
            hidden.contiguous(),
            message.contiguous(),
        )
        width = forget.shape[-1]
        rows = forget.numel() // width
        out = torch.empty_like(hidden)
        grid, block = _grid(rows, width)
        _gate_lerp_fwd_kernel[grid](forget, gain, hidden, message, out, width, BLOCK=block)
        ctx.save_for_backward(forget, gain, hidden, message)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        forget, gain, hidden, message = ctx.saved_tensors
        width = forget.shape[-1]
        rows = forget.numel() // width
        grad_out = grad_out.contiguous()
        dforget, dgain = torch.empty_like(forget), torch.empty_like(gain)
        dhidden, dmessage = torch.empty_like(hidden), torch.empty_like(message)
        grid, block = _grid(rows, width)
        _gate_lerp_bwd_kernel[grid](
            grad_out, forget, gain, hidden, message, dforget, dgain, dhidden, dmessage, width, BLOCK=block
        )
        return dforget, dgain, dhidden, dmessage


def supports_fused_gate_lerp(x: torch.Tensor) -> bool:
    """The fused kernel runs on CUDA only; CPU (tests, the reference arm's fallback) keeps the eager mix."""
    return x.is_cuda


def fused_gate_lerp(
    forget: torch.Tensor, gain: torch.Tensor, hidden: torch.Tensor, message: torch.Tensor
) -> torch.Tensor:
    """``(1 - forget) * hidden + gain * message`` in fp32, stored in ``hidden``'s dtype, one launch per row-column
    tile. The analytic backward is the chain rule through the mix's four inputs."""
    return _FusedGateLerp.apply(forget, gain, hidden, message)


def warm_fused_gate_lerp_kernels(device: torch.device, dtype: torch.dtype, width: int) -> None:
    """Compile the forward and backward kernels at one row width and dtype."""
    options = {"device": device, "requires_grad": True}
    forget = torch.zeros(2, width, dtype=dtype, **options)
    gain = torch.zeros(2, width, dtype=dtype, **options)
    hidden = torch.zeros(2, width, dtype=dtype, **options)
    message = torch.zeros(2, width, dtype=dtype, **options)
    torch.autograd.grad(fused_gate_lerp(forget, gain, hidden, message).sum(), (forget, gain, hidden, message))
