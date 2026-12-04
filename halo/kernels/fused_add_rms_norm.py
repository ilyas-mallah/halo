"""Fused residual add + RMSNorm for the qwen3 decoder layer's post-attention pair: one kernel forward and one
backward replace the eager add, the separate norm kernel and the s-node backward grad sum. The arithmetic is
Liger's ``rms_norm`` llama casting bit for bit (fp32 row moments over the bf16-upcast row, the normalized value
rounded to the input dtype before the weight multiply, fp32 per-program weight-grad accumulators). The backward
runs the norm backward on the norm path's gradient alone and folds the residual branch's gradient into the store,
reproducing the base's separate s-node add kernel bit for bit. A reference path (the same algebra in torch ops)
serves CPU parity tests and any shape or dtype the kernel does not take."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import rsqrt

from halo.env import env_flag

# ``HALO_FUSED_ADD_NORM=0`` runs the pair eagerly on CUDA too, for a GPU where this kernel fails to build.
_FUSED_ADD_NORM_ENABLED = env_flag("HALO_FUSED_ADD_NORM", True)

# Liger's ``calculate_settings`` launch table (``liger_kernel/ops/utils.py``), replicated so the block size and
# the warp count match the kernel this one replaces: the ``tl.sum`` reduction tree, and with it the bits of the
# row moment, follow both.
_MAX_FUSED_SIZE = 65536


def _launch_settings(n_cols: int) -> tuple[int, int]:
    block_size = triton.next_power_of_2(n_cols)
    if block_size > _MAX_FUSED_SIZE:
        raise RuntimeError(f"Cannot launch Triton kernel since n = {n_cols} exceeds the recommended blocksize.")
    num_warps = 4
    if block_size >= 32768:
        num_warps = 32
    elif block_size >= 8192:
        num_warps = 16
    elif block_size >= 2048:
        num_warps = 8
    return int(block_size), int(num_warps)


@triton.jit
def _add_rms_norm_forward_kernel(
    S_ptr,
    Y_ptr,
    X_ptr,
    R_ptr,
    W_ptr,
    RSTD_ptr,
    row_stride,
    n_cols,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    X_row = tl.load(X_ptr + row * row_stride + col_offsets, mask=mask, other=0)
    R_row = tl.load(R_ptr + row * row_stride + col_offsets, mask=mask, other=0)
    # One bf16 add, the same rounding the eager add kernel applies.
    S_row = X_row + R_row
    S_row_f32 = S_row.to(tl.float32)

    eps = eps.to(tl.float32)
    mean_square = tl.sum(S_row_f32 * S_row_f32, axis=0) / n_cols
    rstd = rsqrt(mean_square + eps)
    tl.store(RSTD_ptr + row, rstd)

    # Llama casting: the normalized value is rounded to the input dtype before the weight multiply.
    normed = (S_row_f32 * rstd).to(S_row.dtype)
    W_row = tl.load(W_ptr + col_offsets, mask=mask, other=0)
    Y_row = normed * W_row.to(tl.float32)

    tl.store(S_ptr + row * row_stride + col_offsets, S_row, mask=mask)
    tl.store(Y_ptr + row * row_stride + col_offsets, Y_row, mask=mask)


@triton.jit
def _add_rms_norm_backward_kernel(
    DS_ptr,
    DY_ptr,
    DX_ptr,
    S_ptr,
    W_ptr,
    RSTD_ptr,
    DW_ptr,
    row_stride,
    n_rows,
    n_cols,
    offset,
    rows_per_program,
    BLOCK_SIZE: tl.constexpr,
    COMPUTE_DW: tl.constexpr,
):
    row_block_id = tl.program_id(0).to(tl.int64)
    row_start = row_block_id * rows_per_program
    row_end = tl.minimum(row_start + rows_per_program, n_rows)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    # The accumulator is unconditional: when COMPUTE_DW is a constexpr False, triton dead-code-eliminates it
    # along with the guarded adds and the store.
    dW_row = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    W_row = tl.load(W_ptr + col_offsets, mask=mask, other=0.0)
    # Liger promotes the weight to fp32 through the zero offset before the gradient multiply.
    W_row = W_row + offset.to(tl.float32)

    for row_idx in range(row_start, row_end):
        DS_row = tl.load(DS_ptr + row_idx * row_stride + col_offsets, mask=mask, other=0.0)
        DY_row = tl.load(DY_ptr + row_idx * row_stride + col_offsets, mask=mask, other=0.0)
        S_row = tl.load(S_ptr + row_idx * row_stride + col_offsets, mask=mask, other=0.0)
        S_row_f32 = S_row.to(tl.float32)
        rstd_row = tl.load(RSTD_ptr + row_idx)

        # The norm backward sees only the norm path's gradient; the residual branch's gradient (DS) is folded
        # into the store, as the separate s-node add kernel did in the base.
        m = (DY_row * W_row).to(tl.float32)

        dX_row = rstd_row * m
        dX_row += (rstd_row) * (-(1 / n_cols) * rstd_row * rstd_row * tl.sum(m * S_row_f32, axis=0) * S_row_f32)

        if COMPUTE_DW:
            dW_row += DY_row * (S_row_f32 * rstd_row).to(S_row.dtype)

        DX_row = DS_row + dX_row.to(S_row.dtype)
        tl.store(DX_ptr + row_idx * row_stride + col_offsets, DX_row, mask=mask)

    if COMPUTE_DW:
        tl.store(DW_ptr + row_block_id * n_cols + col_offsets, dW_row, mask=mask)


def _kernel_forward(x: torch.Tensor, r: torch.Tensor, w: torch.Tensor, eps: float):
    rows, n_cols = x.view(-1, x.shape[-1]).shape
    s = torch.empty_like(x)
    y = torch.empty_like(x)
    rstd = torch.empty(rows, dtype=torch.float32, device=x.device)
    block_size, num_warps = _launch_settings(n_cols)
    _add_rms_norm_forward_kernel[(rows,)](
        s,
        y,
        x,
        r,
        w,
        rstd,
        x.stride(-2) if x.dim() > 1 else 1,
        n_cols,
        eps,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    return s, y, rstd


def _kernel_backward(
    grad_s: torch.Tensor, grad_y: torch.Tensor, s: torch.Tensor, w: torch.Tensor, rstd: torch.Tensor, needs_dw: bool
):
    rows, n_cols = s.view(-1, s.shape[-1]).shape
    dx = torch.empty_like(s)
    sm_count = torch.cuda.get_device_properties(s.device).multi_processor_count
    rows_per_program = math.ceil(rows / sm_count)
    dw = torch.empty((sm_count, n_cols), dtype=torch.float32, device=s.device) if needs_dw else None
    block_size, num_warps = _launch_settings(n_cols)
    _add_rms_norm_backward_kernel[(sm_count,)](
        grad_s,
        grad_y,
        dx,
        s,
        w,
        rstd,
        dw,
        s.stride(-2) if s.dim() > 1 else 1,
        rows,
        n_cols,
        0.0,
        rows_per_program,
        BLOCK_SIZE=block_size,
        COMPUTE_DW=needs_dw,
        num_warps=num_warps,
    )
    if needs_dw and dw is not None:
        dw = dw.sum(dim=0).to(w.dtype)
    return dx, dw


def _reference_forward(x: torch.Tensor, r: torch.Tensor, w: torch.Tensor, eps: float):
    """The same algebra in torch ops, mirroring the stock ``Qwen3RMSNorm`` expression order on the moment, so a
    CPU parity run against the stock chain compares like for like."""
    s = x + r
    s_f32 = s.float()
    variance = s_f32.pow(2).mean(-1, keepdim=True)
    rstd = torch.rsqrt(variance + eps)
    normed = (s_f32 * rstd).to(s.dtype)
    return s, w * normed, rstd


def _reference_backward(
    grad_s: torch.Tensor, grad_y: torch.Tensor, s: torch.Tensor, w: torch.Tensor, rstd: torch.Tensor, needs_dw: bool
):
    """The norm backward takes only the norm path's gradient; the residual branch's gradient folds into the
    store exactly as the base's separate s-node add kernel: the norm's dx rounds to the input dtype first, then
    the bf16 add."""
    s_f32 = s.float()
    m = grad_y.float() * w.float()
    n_cols = s.shape[-1]
    dx_norm = rstd * m + rstd * (-(1 / n_cols) * rstd * rstd * (m * s_f32).sum(-1, keepdim=True) * s_f32)
    dx = grad_s + dx_norm.to(s.dtype)
    dw = None
    if needs_dw:
        dw = (grad_y * (s_f32 * rstd).to(s.dtype)).reshape(-1, n_cols).sum(dim=0, dtype=torch.float32).to(w.dtype)
    return dx, dw


def _kernel_takes(x: torch.Tensor, r: torch.Tensor, w: torch.Tensor) -> bool:
    return (
        _FUSED_ADD_NORM_ENABLED
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and r.dtype == x.dtype
        and w.dtype == x.dtype
        and x.shape == r.shape
        and x.is_contiguous()
        and r.is_contiguous()
        and w.is_contiguous()
        and x.dim() >= 1
        and x.shape[-1] <= _MAX_FUSED_SIZE
        and (x.dim() < 2 or x.stride(-1) == 1)
    )


def _backward_kernel_takes(s: torch.Tensor, grad_s: torch.Tensor, grad_y: torch.Tensor) -> bool:
    return (
        _FUSED_ADD_NORM_ENABLED
        and s.is_cuda
        and s.dtype == torch.bfloat16
        and grad_s.dtype == s.dtype
        and grad_y.dtype == s.dtype
        and s.is_contiguous()
        and grad_s.is_contiguous()
        and grad_y.is_contiguous()
        and s.shape[-1] <= _MAX_FUSED_SIZE
    )


class FusedAddRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, r: torch.Tensor, w: torch.Tensor, eps: float):
        needs_any = any(ctx.needs_input_grad)
        if _kernel_takes(x, r, w):
            s, y, rstd = _kernel_forward(x, r, w, eps)
        else:
            s, y, rstd = _reference_forward(x, r, w, eps)
        if needs_any:
            ctx.save_for_backward(s, w, rstd)
        return s, y

    @staticmethod
    def backward(ctx, grad_s: torch.Tensor | None, grad_y: torch.Tensor | None):
        s, w, rstd = ctx.saved_tensors
        needs_x, needs_r, needs_w, _ = ctx.needs_input_grad
        if grad_s is None and grad_y is None:
            return None, None, torch.zeros_like(w) if needs_w else None, None
        if grad_y is None:
            # No norm path: the pair degenerates to the add's pass-through, and the weight takes no gradient.
            return (
                grad_s if needs_x else None,
                grad_s if needs_r else None,
                (torch.zeros_like(w) if needs_w else None),
                None,
            )
        if grad_s is None:
            grad_s = torch.zeros_like(s)
        if _backward_kernel_takes(s, grad_s, grad_y):
            dx, dw = _kernel_backward(grad_s, grad_y, s, w, rstd, needs_w)
        else:
            dx, dw = _reference_backward(grad_s, grad_y, s, w, rstd, needs_w)
        # Both branches of the internal add take the same total gradient, exactly as AddBackward hands one tensor
        # to both of its inputs.
        return dx if needs_x else None, dx if needs_r else None, dw if needs_w else None, None


def fused_add_rms_norm(x: torch.Tensor, r: torch.Tensor, norm: torch.nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
    """``(x + r, rmsnorm(x + r) * weight)`` as one kernel pair on CUDA, from ``norm``'s weight and eps."""
    return FusedAddRMSNorm.apply(x, r, norm.weight, norm.variance_epsilon)
