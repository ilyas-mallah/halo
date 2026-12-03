"""Fused softcapped SwiGLU for Inkling 2's ``Inkling2SoftcappedSwiGLU`` (and its looped copy): the eager fp32 chain
(two softcaps, a sigmoid, three multiplies, the casts) as one Triton kernel pair with our own analytic backward.
One program per row and column block with a masked tail, so the CPU interpreter and the CUDA binary run one body;
tanh is ``(exp(2x) - 1) / (exp(2x) + 1)`` clamped at saturation so both stay finite and agree to fp32's rounding.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# One program's columns, a power of two as ``tl.arange`` takes.
_MAX_BLOCK = 512
# tanh rounds to +-1 in fp32 past this, so the clamp both keeps exp(2x) finite and reproduces the saturation.
_TANH_SATURATION = 9.0


def _block(width: int) -> int:
    return min(_MAX_BLOCK, triton.next_power_of_2(width))


def _require_shape(gate: torch.Tensor, up: torch.Tensor) -> None:
    if gate.shape != up.shape:
        raise ValueError(f"gate's {tuple(gate.shape)} does not match up's {tuple(up.shape)}")


@triton.jit
def _tanh(x):
    x = tl.minimum(tl.maximum(x, -_TANH_SATURATION), _TANH_SATURATION)
    e2 = tl.exp(2.0 * x)
    return (e2 - 1.0) / (e2 + 1.0)


@triton.jit
def _softcapped_swiglu_fwd_kernel(
    gate_ptr, up_ptr, out_ptr, width, gate_softcap, up_softcap, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < width
    base = row * width
    gate = tl.load(gate_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(up_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    softcapped_gate = _tanh(gate / gate_softcap) * gate_softcap
    softcapped_up = _tanh(up / up_softcap) * up_softcap
    out = softcapped_gate * tl.sigmoid(gate) * softcapped_up
    tl.store(out_ptr + base + cols, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _softcapped_swiglu_bwd_kernel(
    grad_ptr, gate_ptr, up_ptr, dgate_ptr, dup_ptr, width, gate_softcap, up_softcap, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < width
    base = row * width
    grad = tl.load(grad_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(up_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    gate_tanh = _tanh(gate / gate_softcap)
    up_tanh = _tanh(up / up_softcap)
    softcapped_gate = gate_tanh * gate_softcap
    softcapped_up = up_tanh * up_softcap
    sigmoid_gate = tl.sigmoid(gate)
    dgate = grad * softcapped_up * sigmoid_gate * ((1.0 - gate_tanh * gate_tanh) + softcapped_gate * (1.0 - sigmoid_gate))
    dup = grad * softcapped_gate * sigmoid_gate * (1.0 - up_tanh * up_tanh)
    tl.store(dgate_ptr + base + cols, dgate.to(dgate_ptr.dtype.element_ty), mask=mask)
    tl.store(dup_ptr + base + cols, dup.to(dup_ptr.dtype.element_ty), mask=mask)


def _grid(rows: int, width: int) -> tuple[tuple[int, int], int]:
    return (rows, triton.cdiv(width, _block(width))), _block(width)


class _FusedSoftcappedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor, gate_softcap: float, up_softcap: float) -> torch.Tensor:
        _require_shape(gate, up)
        gate, up = gate.contiguous(), up.contiguous()
        width = gate.shape[-1]
        rows = gate.numel() // width
        out = torch.empty_like(gate)
        grid, block = _grid(rows, width)
        _softcapped_swiglu_fwd_kernel[grid](
            gate, up, out, width, gate_softcap, up_softcap, BLOCK=block
        )
        ctx.save_for_backward(gate, up)
        ctx.gate_softcap = float(gate_softcap)
        ctx.up_softcap = float(up_softcap)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        gate, up = ctx.saved_tensors
        width = gate.shape[-1]
        rows = gate.numel() // width
        grad_out = grad_out.contiguous()
        dgate, dup = torch.empty_like(gate), torch.empty_like(up)
        grid, block = _grid(rows, width)
        _softcapped_swiglu_bwd_kernel[grid](
            grad_out, gate, up, dgate, dup, width, ctx.gate_softcap, ctx.up_softcap, BLOCK=block
        )
        return dgate, dup, None, None


def supports_fused_softcapped_swiglu(x: torch.Tensor) -> bool:
    """The fused kernels run on CUDA only; CPU (tests, the reference arm's fallback) keeps the eager chain."""
    return x.is_cuda


def fused_softcapped_swiglu(gate: torch.Tensor, up: torch.Tensor, gate_softcap: float, up_softcap: float) -> torch.Tensor:
    """``tanh(gate/gc)*gc * sigmoid(gate) * tanh(up/uc)*uc`` in fp32, stored in ``gate``'s dtype, one launch per
    row-column tile. ``gc`` and ``uc`` are the softcaps; the analytic backward is the chain rule through the softcaps
    and the sigmoid, in fp32, which is how upstream's autograd rounds its gradients too."""
    return _FusedSoftcappedSwiGLU.apply(gate, up, gate_softcap, up_softcap)


def warm_fused_softcapped_swiglu_kernels(
    device: torch.device, dtype: torch.dtype, width: int, gate_softcap: float, up_softcap: float
) -> None:
    """Compile the forward and backward kernels at one row width and dtype."""
    options = {"device": device, "requires_grad": True}
    gate = torch.zeros(2, width, dtype=dtype, **options)
    up = torch.zeros(2, width, dtype=dtype, **options)
    torch.autograd.grad(fused_softcapped_swiglu(gate, up, gate_softcap, up_softcap).sum(), (gate, up))
