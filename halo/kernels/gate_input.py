"""Fused gate input for Inkling-2-Mini's ``Inkling2LoopMessageGate``: the two unweighted norms of the hidden state and of
the message, their concatenation on the last axis and the cast into the rank projection's dtype, as one Triton kernel pair
with its own analytic backward. One program per row, so no fp32 normalised copy and no fp32 concatenation is written.
The message rides its strided view of the pass's message buffer: no ``.contiguous()`` copy (build B1).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels._rowwise import row_block, row_stride, validate_same_shape


def _require(gate_input: torch.Tensor) -> None:
    if gate_input.shape[-1] < 1:
        raise ValueError(f"a row of {gate_input.shape[-1]} features cannot be normalized")
    if gate_input.numel() == 0:
        raise ValueError("the gate input has no rows")


@triton.jit
def _rstd_of(x_ptr, base, hidden, eps, BLOCK: tl.constexpr):
    """``rsqrt(mean(x^2) + eps)`` over one row's column chunks, which is the unweighted norm's reciprocal root."""
    squares = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + base + cols, mask=cols < hidden, other=0.0).to(tl.float32)
        squares += x * x
    return tl.rsqrt(tl.sum(squares, axis=0) / hidden + eps)


# ``message_stride`` stays unspecialized like ``hidden``: a divisible-by-16 stride lets the message loads claim a wider
# blocked layout than the ``row * hidden`` base allows, and the reductions below follow that layout's element order.
@triton.jit(do_not_specialize=["hidden", "message_stride"])
def _gate_input_fwd_kernel(
    hidden_ptr, message_ptr, out_ptr, rstd_ptr, hidden, message_stride, eps, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    base = row * hidden
    # The message rides a uniformly strided view of the pass's message buffer, so its rows sit at their own stride.
    message_base = row * message_stride
    out_base = 2 * base
    hidden_rstd = _rstd_of(hidden_ptr, base, hidden, eps, BLOCK)
    message_rstd = _rstd_of(message_ptr, message_base, hidden, eps, BLOCK)
    tl.store(rstd_ptr + 2 * row, hidden_rstd)
    tl.store(rstd_ptr + 2 * row + 1, message_rstd)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        hidden_states = tl.load(hidden_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        message = tl.load(message_ptr + message_base + cols, mask=in_col, other=0.0).to(tl.float32)
        tl.store(out_ptr + out_base + cols, (hidden_states * hidden_rstd).to(out_ptr.dtype.element_ty), mask=in_col)
        tl.store(
            out_ptr + out_base + hidden + cols,
            (message * message_rstd).to(out_ptr.dtype.element_ty),
            mask=in_col,
        )


@triton.jit(do_not_specialize=["hidden", "message_stride"])
def _gate_input_bwd_kernel(
    grad_ptr, hidden_ptr, message_ptr, rstd_ptr, dhidden_ptr, dmessage_ptr, hidden, message_stride, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    base = row * hidden
    message_base = row * message_stride
    grad_base = 2 * base
    hidden_rstd = tl.load(rstd_ptr + 2 * row)
    message_rstd = tl.load(rstd_ptr + 2 * row + 1)
    # The norm's derivative is ``rstd * grad - x * rstd^3 * mean(grad * x)``, so one pass forms both dot products and
    # the second writes both gradients.
    hidden_dot = tl.zeros((BLOCK,), dtype=tl.float32)
    message_dot = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        hidden_grad = tl.load(grad_ptr + grad_base + cols, mask=in_col, other=0.0).to(tl.float32)
        message_grad = tl.load(grad_ptr + grad_base + hidden + cols, mask=in_col, other=0.0).to(tl.float32)
        hidden_states = tl.load(hidden_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        message = tl.load(message_ptr + message_base + cols, mask=in_col, other=0.0).to(tl.float32)
        hidden_dot += hidden_grad * hidden_states
        message_dot += message_grad * message
    hidden_coefficient = hidden_rstd * hidden_rstd * hidden_rstd * tl.sum(hidden_dot, axis=0) / hidden
    message_coefficient = message_rstd * message_rstd * message_rstd * tl.sum(message_dot, axis=0) / hidden
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        hidden_grad = tl.load(grad_ptr + grad_base + cols, mask=in_col, other=0.0).to(tl.float32)
        message_grad = tl.load(grad_ptr + grad_base + hidden + cols, mask=in_col, other=0.0).to(tl.float32)
        hidden_states = tl.load(hidden_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        message = tl.load(message_ptr + message_base + cols, mask=in_col, other=0.0).to(tl.float32)
        tl.store(
            dhidden_ptr + base + cols,
            (hidden_grad * hidden_rstd - hidden_states * hidden_coefficient).to(dhidden_ptr.dtype.element_ty),
            mask=in_col,
        )
        # The message gradient comes back on its own contiguous buffer; the view's backward scatters it into the
        # pass's message buffer, exactly as it takes the copied message's gradient today.
        tl.store(
            dmessage_ptr + base + cols,
            (message_grad * message_rstd - message * message_coefficient).to(dmessage_ptr.dtype.element_ty),
            mask=in_col,
        )


class _GateInput(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states: torch.Tensor, message: torch.Tensor, eps: float, out_dtype: torch.dtype):
        hidden_states = hidden_states.contiguous()
        stride = row_stride(message)
        if stride is None:
            message = message.contiguous()
            stride = hidden_states.shape[-1]
        hidden = hidden_states.shape[-1]
        rows = hidden_states.numel() // hidden
        out = torch.empty((*hidden_states.shape[:-1], 2 * hidden), device=hidden_states.device, dtype=out_dtype)
        rstd = torch.empty(rows, 2, device=hidden_states.device, dtype=torch.float32)
        _gate_input_fwd_kernel[(rows,)](
            hidden_states, message, out, rstd, hidden, stride, eps, BLOCK=row_block(hidden)
        )
        ctx.save_for_backward(hidden_states, message, rstd)
        ctx.message_stride = stride
        ctx.input_dtypes = (hidden_states.dtype, message.dtype)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        hidden_states, message, rstd = ctx.saved_tensors
        hidden = hidden_states.shape[-1]
        rows = hidden_states.numel() // hidden
        grad_out = grad_out.contiguous()
        dhidden = torch.empty_like(hidden_states, dtype=ctx.input_dtypes[0])
        dmessage = torch.empty(message.shape, device=message.device, dtype=ctx.input_dtypes[1])
        _gate_input_bwd_kernel[(rows,)](
            grad_out,
            hidden_states,
            message,
            rstd,
            dhidden,
            dmessage,
            hidden,
            ctx.message_stride,
            BLOCK=row_block(hidden),
        )
        return dhidden, dmessage, None, None


def supports_fused_gate_input(x: torch.Tensor) -> bool:
    """The fused kernel runs on CUDA only; CPU (tests, the reference arm's fallback) keeps upstream's two norms, the
    concatenation and the cast."""
    return x.is_cuda


def fused_message_gate_input(
    hidden_states: torch.Tensor, message: torch.Tensor, eps: float, out_dtype: torch.dtype
) -> torch.Tensor:
    """``cat([norm(hidden_states), norm(message)], -1)`` in fp32, stored in one ``[..., 2 * hidden]`` tensor of
    ``out_dtype``, one launch per row: the two unweighted norms at ``eps``, no fp32 normalised copy, no fp32
    concatenation. ``out_dtype`` narrows each element exactly where upstream's cast does."""
    validate_same_shape(hidden_states, message)
    _require(hidden_states)
    return _GateInput.apply(hidden_states, message, float(eps), out_dtype)


def warm_fused_gate_input_kernels(
    device: torch.device, x_dtype: torch.dtype, out_dtype: torch.dtype, hidden: int, eps: float
) -> None:
    """Compile the forward and backward kernels at one row width and dtype pair, on contiguous and strided messages."""
    options = {"device": device, "requires_grad": True}
    hidden_states = torch.zeros(2, hidden, dtype=x_dtype, **options)
    message = torch.zeros(2, hidden, dtype=x_dtype, **options)
    out = fused_message_gate_input(hidden_states, message, eps, out_dtype)
    torch.autograd.grad(out.sum(), (hidden_states, message))
    passes = torch.zeros(2, 4, hidden, dtype=x_dtype, **options)
    strided = passes[:, 1, :]
    out = fused_message_gate_input(hidden_states, strided, eps, out_dtype)
    torch.autograd.grad(out.sum(), (hidden_states, passes))
