"""The scan's output through the gated group RMSNorm in one kernel per chunk and norm group, forward and backward.

A norm group is one scan group's heads: a program computes each head's output (``chunk_output``), sums the gated values'
squares on chip and writes the normalised row, so the fp32 scan output never goes to memory. The backward recomputes
the outputs and writes the scan output's and the gate's gradients, plus per chunk partial sums of the weight's."""

import torch
import triton
import triton.language as tl

from halo.kernels.mamba2_scan import CHUNK, chunk_group, chunk_output
from halo.kernels.triton_launch import install_cached_launch


@triton.jit
def _gated(y, gate_ptr, tokens, valid, head, stride_g, P: tl.constexpr):
    """The gate, its sigmoid and ``u = y silu(gate)`` for one head's tile, in fp32."""
    ps = tl.arange(0, P)
    gate = tl.load(gate_ptr + tokens[:, None] * stride_g + head * P + ps[None, :], mask=valid[:, None], other=0.0)
    gate = gate.to(tl.float32)
    sig = tl.sigmoid(gate)
    return gate, sig, y * gate * sig


@install_cached_launch
@triton.jit
def _forward_kernel(
    x_ptr, c_ptr, dt_ptr, a_ptr, d_ptr, scores_ptr, states_ptr, gate_ptr, weight_ptr, out_ptr, chunk_start, chunk_len,
    stride_x_t, stride_x_h, stride_c_t, stride_c_g, stride_dt_t, stride_g, stride_out, eps, heads, groups,
    R: tl.constexpr, BQ: tl.constexpr, P: tl.constexpr, N: tl.constexpr,
):  # fmt: skip
    chunk, group = tl.program_id(0), tl.program_id(1)
    tokens, valid, scores, c = chunk_group(
        scores_ptr, c_ptr, chunk_start, chunk_len, chunk, group, groups, stride_c_t, stride_c_g, BQ, N
    )
    total = tl.zeros((BQ,), dtype=tl.float32)
    for member in range(R):
        head = group * R + member
        y = chunk_output(x_ptr, dt_ptr, a_ptr, d_ptr, states_ptr, scores, c, chunk, head, tokens, valid, stride_x_t,
                         stride_x_h, stride_dt_t, heads, BQ, P, N)  # fmt: skip
        _, _, u = _gated(y, gate_ptr, tokens, valid, head, stride_g, P)
        total += tl.sum(u * u, axis=1)
    rstd = tl.rsqrt(total / (R * P) + eps)
    ps = tl.arange(0, P)
    for member in range(R):
        head = group * R + member
        y = chunk_output(x_ptr, dt_ptr, a_ptr, d_ptr, states_ptr, scores, c, chunk, head, tokens, valid, stride_x_t,
                         stride_x_h, stride_dt_t, heads, BQ, P, N)  # fmt: skip
        _, _, u = _gated(y, gate_ptr, tokens, valid, head, stride_g, P)
        weight = tl.load(weight_ptr + head * P + ps).to(tl.float32)
        tl.store(
            out_ptr + tokens[:, None] * stride_out + head * P + ps[None, :],
            (weight[None, :] * (u * rstd[:, None])).to(out_ptr.dtype.element_ty),
            mask=valid[:, None],
        )


@install_cached_launch
@triton.jit
def _backward_kernel(
    x_ptr, c_ptr, dt_ptr, a_ptr, d_ptr, scores_ptr, states_ptr, gate_ptr, weight_ptr, grad_ptr, dy_ptr, d_gate_ptr,
    d_weight_ptr, chunk_start, chunk_len, stride_x_t, stride_x_h, stride_c_t, stride_c_g, stride_dt_t, stride_g,
    stride_grad, stride_dg, eps, heads, groups, R: tl.constexpr, BQ: tl.constexpr, P: tl.constexpr, N: tl.constexpr,
):  # fmt: skip
    chunk, group = tl.program_id(0), tl.program_id(1)
    tokens, valid, scores, c = chunk_group(
        scores_ptr, c_ptr, chunk_start, chunk_len, chunk, group, groups, stride_c_t, stride_c_g, BQ, N
    )
    ps = tl.arange(0, P)
    total = tl.zeros((BQ,), dtype=tl.float32)
    inner = tl.zeros((BQ,), dtype=tl.float32)
    for member in range(R):
        head = group * R + member
        y = chunk_output(x_ptr, dt_ptr, a_ptr, d_ptr, states_ptr, scores, c, chunk, head, tokens, valid, stride_x_t,
                         stride_x_h, stride_dt_t, heads, BQ, P, N)  # fmt: skip
        _, _, u = _gated(y, gate_ptr, tokens, valid, head, stride_g, P)
        grad = tl.load(
            grad_ptr + tokens[:, None] * stride_grad + head * P + ps[None, :], mask=valid[:, None], other=0.0
        )
        weight = tl.load(weight_ptr + head * P + ps).to(tl.float32)
        total += tl.sum(u * u, axis=1)
        inner += tl.sum(grad.to(tl.float32) * weight[None, :] * u, axis=1)
    rstd = tl.rsqrt(total / (R * P) + eps)
    # The mean over the group of d(normed) * normed, with normed = u rstd.
    mean = inner * rstd / (R * P)
    for member in range(R):
        head = group * R + member
        y = chunk_output(x_ptr, dt_ptr, a_ptr, d_ptr, states_ptr, scores, c, chunk, head, tokens, valid, stride_x_t,
                         stride_x_h, stride_dt_t, heads, BQ, P, N)  # fmt: skip
        gate, sig, u = _gated(y, gate_ptr, tokens, valid, head, stride_g, P)
        grad = tl.load(
            grad_ptr + tokens[:, None] * stride_grad + head * P + ps[None, :], mask=valid[:, None], other=0.0
        )
        grad = grad.to(tl.float32)
        weight = tl.load(weight_ptr + head * P + ps).to(tl.float32)
        normed = u * rstd[:, None]
        d_u = rstd[:, None] * (grad * weight[None, :] - normed * mean[:, None])
        columns = head * P + ps[None, :]
        dy = d_u * gate * sig
        tl.store(dy_ptr + tokens[:, None] * heads * P + columns, dy.to(dy_ptr.dtype.element_ty), mask=valid[:, None])
        d_gate = d_u * y * (sig * (1.0 + gate * (1.0 - sig)))
        tl.store(
            d_gate_ptr + tokens[:, None] * stride_dg + columns, d_gate.to(d_gate_ptr.dtype.element_ty),
            mask=valid[:, None],
        )  # fmt: skip
        tl.store(d_weight_ptr + chunk * heads * P + head * P + ps, tl.sum(grad * normed, axis=0))


def _common(x, step, a, d, c, scores, states, layout, gate):
    _, heads, head_dim = x.shape
    groups, state_size = c.shape[1:]
    pointers = (x, c, step, a, d, scores, states, gate)
    strides = (x.stride(0), x.stride(1), c.stride(0), c.stride(1), step.stride(0), gate.stride(0))
    meta = {"R": heads // groups, "BQ": CHUNK, "P": head_dim, "N": state_size, "num_warps": 4, "num_stages": 2}
    return (layout.chunks, groups), pointers, strides, (heads, groups), meta


def scan_norm_forward(x, step, a, d, c, scores, states, layout, gate, weight, eps, out):
    """``weight * rmsnorm_group(y silu(gate))`` into ``out`` rows, ``y`` the scan output of ``scan_states``' tensors;
    a norm group is one scan group's heads. ``gate`` and ``out`` are rows of any row stride."""
    grid, pointers, strides, dims, meta = _common(x, step, a, d, c, scores, states, layout, gate)
    _forward_kernel[grid](
        *pointers, weight, out, layout.chunk_start, layout.chunk_len, *strides, out.stride(0), eps, *dims, **meta
    )
    return out


def scan_norm_backward(grad, x, step, a, d, c, scores, states, layout, gate, weight, eps, dy, d_gate):
    """Writes the gradient of the scan output into ``dy`` (``[tokens, heads, P]``, contiguous) and of the gate into
    ``d_gate`` rows; returns the weight's gradient."""
    grid, pointers, strides, dims, meta = _common(x, step, a, d, c, scores, states, layout, gate)
    partial = torch.empty(layout.chunks, weight.numel(), device=x.device, dtype=torch.float32)
    _backward_kernel[grid](
        *pointers, weight, grad, dy, d_gate, partial, layout.chunk_start, layout.chunk_len, *strides, grad.stride(0),
        d_gate.stride(0), eps, *dims, **meta,
    )  # fmt: skip
    return partial.sum(0).to(weight.dtype)
