"""Fused gate lerp for Inkling-2-Mini's ``Inkling2LoopMessageGate``: the eager fp32 mix ``(1 - forget) * hidden +
gain * message`` (a subtract, two multiplies, an add) as one Triton kernel pair with our own analytic backward. One
program per row and column block with a masked tail, so the CPU interpreter and the CUDA binary run one body. The
message rides its strided view of the pass's message buffer: no ``.contiguous()`` copy (build B1)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels._rowwise import Rowwise, RowwiseSpec, validate_same_shape


@triton.jit
def _gate_lerp_fwd_kernel(forget_ptr, gain_ptr, hidden_ptr, message_ptr, out_ptr, width, message_stride, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < width
    base = row * width
    forget = tl.load(forget_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    gain = tl.load(gain_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    hidden = tl.load(hidden_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    # The message rides a uniformly strided view of the pass's message buffer, so its rows sit at their own stride.
    message = tl.load(message_ptr + row * message_stride + cols, mask=mask, other=0.0).to(tl.float32)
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
    message_stride,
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
    message = tl.load(message_ptr + row * message_stride + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(dforget_ptr + base + cols, (-hidden * dout).to(dforget_ptr.dtype.element_ty), mask=mask)
    tl.store(dgain_ptr + base + cols, (message * dout).to(dgain_ptr.dtype.element_ty), mask=mask)
    tl.store(dhidden_ptr + base + cols, ((1.0 - forget) * dout).to(dhidden_ptr.dtype.element_ty), mask=mask)
    # The message gradient comes back on its own contiguous buffer; the view's backward scatters it into the pass's
    # message buffer, exactly as it takes the copied message's gradient today.
    tl.store(dmessage_ptr + base + cols, (gain * dout).to(dmessage_ptr.dtype.element_ty), mask=mask)


_GATE_LERP = RowwiseSpec(
    _gate_lerp_fwd_kernel, _gate_lerp_bwd_kernel, like_input=2, strided_inputs=(3,), launch_options={"enable_fp_fusion": False}
)


def supports_fused_gate_lerp(x: torch.Tensor) -> bool:
    """The fused kernel runs on CUDA only; CPU (tests, the reference arm's fallback) keeps the eager mix."""
    return x.is_cuda


def fused_gate_lerp(
    forget: torch.Tensor, gain: torch.Tensor, hidden: torch.Tensor, message: torch.Tensor
) -> torch.Tensor:
    """``(1 - forget) * hidden + gain * message`` in fp32, stored in ``hidden``'s dtype, one launch per row-column
    tile. The analytic backward is the chain rule through the mix's four inputs. A uniformly strided ``message`` view
    (the pass's picked message out of ``unbind``) is read in place: no ``.contiguous()`` copy, and its gradient comes
    back as one contiguous buffer the view's own backward scatters into the pass's message buffer."""
    validate_same_shape(forget, gain, hidden, message)
    return Rowwise.apply(_GATE_LERP, (), None, forget, gain, hidden, message)


def warm_fused_gate_lerp_kernels(device: torch.device, dtype: torch.dtype, width: int) -> None:
    """Compile the forward and backward kernels at one row width and dtype, on contiguous and strided messages."""
    options = {"device": device, "requires_grad": True}
    forget = torch.zeros(2, width, dtype=dtype, **options)
    gain = torch.zeros(2, width, dtype=dtype, **options)
    hidden = torch.zeros(2, width, dtype=dtype, **options)
    message = torch.zeros(2, width, dtype=dtype, **options)
    torch.autograd.grad(fused_gate_lerp(forget, gain, hidden, message).sum(), (forget, gain, hidden, message))
    passes = torch.zeros(2, 4, width, dtype=dtype, **options)
    strided = passes[:, 1, :]
    torch.autograd.grad(fused_gate_lerp(forget, gain, hidden, strided).sum(), (forget, gain, hidden, passes))
