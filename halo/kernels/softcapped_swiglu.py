"""Fused softcapped SwiGLU for Inkling 2's ``Inkling2SoftcappedSwiGLU`` (and its looped copy): the eager fp32 chain
(two softcaps, a sigmoid, three multiplies, the casts) as one Triton kernel pair with our own analytic backward.
One program per row and column block with a masked tail, so the CPU interpreter and the CUDA binary run one body;
tanh is ``(exp(2x) - 1) / (exp(2x) + 1)`` clamped at saturation so both stay finite and agree to fp32's rounding.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels._rowwise import Rowwise, RowwiseSpec, validate_same_shape


@triton.jit
def _tanh(x):
    saturation = 9.0  # tanh rounds to ±1 in fp32 past this.
    x = tl.minimum(tl.maximum(x, -saturation), saturation)
    e2 = tl.exp(2.0 * x)
    return (e2 - 1.0) / (e2 + 1.0)


@triton.jit
def _softcapped_swiglu_fwd_kernel(gate_ptr, up_ptr, out_ptr, width, gate_softcap, up_softcap, BLOCK: tl.constexpr):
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
    dgate = (
        grad * softcapped_up * sigmoid_gate * ((1.0 - gate_tanh * gate_tanh) + softcapped_gate * (1.0 - sigmoid_gate))
    )
    dup = grad * softcapped_gate * sigmoid_gate * (1.0 - up_tanh * up_tanh)
    tl.store(dgate_ptr + base + cols, dgate.to(dgate_ptr.dtype.element_ty), mask=mask)
    tl.store(dup_ptr + base + cols, dup.to(dup_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _softcapped_swiglu_packed_fwd_kernel(gate_up_ptr, out_ptr, width, gate_softcap, up_softcap, BLOCK: tl.constexpr):
    """The same chain over one packed ``[gate | up]`` row: the halves are contiguous inside each row, so the up read
    at ``width`` stays coalesced and neither half ever materializes."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < width
    base = row * (2 * width)
    gate = tl.load(gate_up_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(gate_up_ptr + base + width + cols, mask=mask, other=0.0).to(tl.float32)
    softcapped_gate = _tanh(gate / gate_softcap) * gate_softcap
    softcapped_up = _tanh(up / up_softcap) * up_softcap
    out = softcapped_gate * tl.sigmoid(gate) * softcapped_up
    tl.store(out_ptr + row * width + cols, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _softcapped_swiglu_packed_bwd_kernel(
    grad_ptr, gate_up_ptr, dgate_up_ptr, width, gate_softcap, up_softcap, BLOCK: tl.constexpr
):
    """The analytic backward writing both halves' gradients into one preallocated packed buffer, so the gradient
    reaches the ``gate_up`` projection's own backward in its layout and the backward ``cat`` never runs."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < width
    base = row * (2 * width)
    grad = tl.load(grad_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_up_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(gate_up_ptr + base + width + cols, mask=mask, other=0.0).to(tl.float32)
    gate_tanh = _tanh(gate / gate_softcap)
    up_tanh = _tanh(up / up_softcap)
    softcapped_gate = gate_tanh * gate_softcap
    softcapped_up = up_tanh * up_softcap
    sigmoid_gate = tl.sigmoid(gate)
    dgate = (
        grad * softcapped_up * sigmoid_gate * ((1.0 - gate_tanh * gate_tanh) + softcapped_gate * (1.0 - sigmoid_gate))
    )
    dup = grad * softcapped_gate * sigmoid_gate * (1.0 - up_tanh * up_tanh)
    tl.store(dgate_up_ptr + base + cols, dgate.to(dgate_up_ptr.dtype.element_ty), mask=mask)
    tl.store(dgate_up_ptr + base + width + cols, dup.to(dgate_up_ptr.dtype.element_ty), mask=mask)


_SOFTCAPPED_SWIGLU = RowwiseSpec(
    _softcapped_swiglu_fwd_kernel, _softcapped_swiglu_bwd_kernel, launch_options={"enable_fp_fusion": False}
)
_SOFTCAPPED_SWIGLU_PACKED = RowwiseSpec(
    _softcapped_swiglu_packed_fwd_kernel,
    _softcapped_swiglu_packed_bwd_kernel,
    packed_halves=True,
    launch_options={"enable_fp_fusion": False},
)


def supports_fused_softcapped_swiglu(x: torch.Tensor) -> bool:
    """The fused kernels run on CUDA only; CPU (tests, the reference arm's fallback) keeps the eager chain."""
    return x.is_cuda


def fused_softcapped_swiglu(
    gate: torch.Tensor, up: torch.Tensor, gate_softcap: float, up_softcap: float
) -> torch.Tensor:
    """``tanh(gate/gc)*gc * sigmoid(gate) * tanh(up/uc)*uc`` in fp32, stored in ``gate``'s dtype, one launch per
    row-column tile. ``gc`` and ``uc`` are the softcaps; the analytic backward is the chain rule through the softcaps
    and the sigmoid, in fp32, which is how upstream's autograd rounds its gradients too."""
    validate_same_shape(gate, up)
    return Rowwise.apply(_SOFTCAPPED_SWIGLU, (gate_softcap, up_softcap), None, gate, up)


def fused_softcapped_swiglu_packed(gate_up: torch.Tensor, gate_softcap: float, up_softcap: float) -> torch.Tensor:
    """The same softcapped SwiGLU over a fused ``[gate | up]`` projection ``[..., 2 * width]``, both halves read in
    place: no ``.contiguous()`` copy of either half and no backward ``cat``, and the saved set holds the projection's
    own output instead of two materialized halves. Bit-identical to :func:`fused_softcapped_swiglu` on the two
    ``chunk`` views — the copies the unpacked launch makes move values unchanged."""
    if gate_up.shape[-1] % 2:
        raise ValueError(f"the packed softcapped SwiGLU needs an even last dimension, got {gate_up.shape[-1]}")
    return Rowwise.apply(_SOFTCAPPED_SWIGLU_PACKED, (gate_softcap, up_softcap), None, gate_up)


def warm_fused_softcapped_swiglu_kernels(
    device: torch.device, dtype: torch.dtype, width: int, gate_softcap: float, up_softcap: float
) -> None:
    """Compile the forward and backward kernels at one row width and dtype, unpacked and packed."""
    options = {"device": device, "requires_grad": True}
    gate = torch.zeros(2, width, dtype=dtype, **options)
    up = torch.zeros(2, width, dtype=dtype, **options)
    torch.autograd.grad(fused_softcapped_swiglu(gate, up, gate_softcap, up_softcap).sum(), (gate, up))
    gate_up = torch.zeros(2, 2 * width, dtype=dtype, **options)
    torch.autograd.grad(fused_softcapped_swiglu_packed(gate_up, gate_softcap, up_softcap).sum(), (gate_up,))
