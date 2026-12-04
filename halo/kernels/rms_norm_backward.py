"""Liger's llama-casting RMSNorm backward on a launch schedule that fills the GPU. Liger starts one program per SM, so
each has one row of loads in flight and the kernel runs far under HBM rate. These kernels keep Liger's per-row
arithmetic, so ``dx`` is bit equal to Liger's; ``dw`` sums more fp32 partials in another order before its one rounding
to the weight dtype. A call they do not take runs Liger's own function."""

from __future__ import annotations

import inspect
import math
from functools import cache
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from liger_kernel.ops import rms_norm as liger_rms_norm
from liger_kernel.ops.utils import device_context, torch_to_triton_dtype

from halo.env import env_flag

# Liger's ``_str_to_casting_mode["llama"]``, pinned by a test.
_LLAMA_CASTING_MODE = 0
# Liger's own choice between its two kernels (``rms_norm_backward``): rows of at most this many columns, once there are
# at least ``_BLOCK_KERNEL_MIN_ROWS`` of them, run as tiles of ``_BLOCK_ROWS`` rows.
_BLOCK_KERNEL_MAX_COLS = 256
_BLOCK_KERNEL_MIN_ROWS = 4096 * 8
_BLOCK_ROWS = 16
# Programs per SM and pipeline depth that keep enough bytes in flight (swept on an H200), and the fewest rows a
# row-kernel program walks, so its dW partial stays a small share of the bytes.
_ROW_PROGRAMS_PER_SM = 2
_ROW_PROGRAMS_MIN_ROWS = 4
_ROW_STAGES = 4
_BLOCK_PROGRAMS_PER_SM = 2
_BLOCK_STAGES = 4

_liger_backward = liger_rms_norm.rms_norm_backward
_LIGER_TAKES_NEEDS_DW = "needs_dw" in inspect.signature(_liger_backward).parameters


class RowSchedule(NamedTuple):
    """The launch of a row-parallel backward kernel: ``programs`` of ``rows_per_program`` rows, loads pipelined
    ``stages`` deep."""

    programs: int
    rows_per_program: int
    stages: int


@triton.jit(do_not_specialize=["n_rows", "rows_per_program"])
def _row_backward_kernel(
    dY_ptr,
    dY_row_stride,
    dX_ptr,
    dX_row_stride,
    X_ptr,
    X_row_stride,
    X_dtype: tl.constexpr,
    W_ptr,
    RSTD_ptr,
    dW_ptr,
    dW_row_stride,
    n_rows,
    n_cols,
    offset,
    rows_per_program,
    BLOCK_SIZE: tl.constexpr,
    COMPUTE_DW: tl.constexpr,
    STAGES: tl.constexpr,
):
    row_block_id = tl.program_id(0).to(tl.int64)
    row_start = row_block_id * rows_per_program
    row_end = tl.minimum((row_block_id + 1) * rows_per_program, n_rows)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    dW_row = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    W_row = tl.load(W_ptr + col_offsets, mask=mask, other=0.0)
    # Adding the fp32 offset promotes the weight to fp32, as in Liger, so the gradient multiply below is fp32.
    W_row = W_row + offset.to(tl.float32)

    for row_idx in tl.range(row_start, row_end, num_stages=STAGES):
        dY_row = tl.load(dY_ptr + row_idx * dY_row_stride + col_offsets, mask=mask, other=0.0)
        X_row = tl.load(X_ptr + row_idx * X_row_stride + col_offsets, mask=mask, other=0.0)
        rstd_row = tl.load(RSTD_ptr + row_idx)

        X_row = X_row.to(tl.float32)
        m = (dY_row * W_row).to(tl.float32)
        dX_row = rstd_row * m
        dX_row += (rstd_row) * (-(1 / n_cols) * rstd_row * rstd_row * tl.sum(m * X_row, axis=0) * X_row)

        if COMPUTE_DW:
            dW_row += dY_row * (X_row * rstd_row).to(X_dtype)

        tl.store(dX_ptr + row_idx * dX_row_stride + col_offsets, dX_row.to(X_dtype), mask=mask)

    if COMPUTE_DW:
        tl.store(dW_ptr + row_block_id * dW_row_stride + col_offsets, dW_row, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _block_backward_kernel(
    dY_ptr,
    dY_row_stride,
    dX_ptr,
    dX_row_stride,
    X_ptr,
    X_row_stride,
    X_dtype: tl.constexpr,
    W_ptr,
    RSTD_ptr,
    dW_ptr,
    dW_row_stride,
    n_rows,
    n_cols,
    offset,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_ROW: tl.constexpr,
    COMPUTE_DW: tl.constexpr,
    STAGES: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    num_programs = tl.num_programs(0)

    col_offsets = tl.arange(0, BLOCK_SIZE)
    col_mask = col_offsets < n_cols

    # One partial per tile row, summed once after the loop rather than across rows on every tile.
    dW_tile = tl.zeros((BLOCK_ROW, BLOCK_SIZE), dtype=tl.float32)
    W_row = tl.load(W_ptr + col_offsets, mask=col_mask, other=0.0)
    W_row = W_row + offset.to(tl.float32)

    for start in tl.range(pid * BLOCK_ROW, n_rows, num_programs * BLOCK_ROW, num_stages=STAGES):
        row_idx = start + tl.arange(0, BLOCK_ROW)
        row_mask = row_idx < n_rows
        dY_row = tl.load(
            dY_ptr + row_idx[:, None] * dY_row_stride + col_offsets[None, :],
            mask=row_mask[:, None] & col_mask[None, :],
            other=0.0,
        )
        X_row = tl.load(
            X_ptr + row_idx[:, None] * X_row_stride + col_offsets[None, :],
            mask=row_mask[:, None] & col_mask[None, :],
            other=0.0,
        )
        rstd_row = tl.load(RSTD_ptr + row_idx, row_mask)

        X_row = X_row.to(tl.float32)
        m = (dY_row * W_row[None, :]).to(tl.float32)
        dX_row = rstd_row[:, None] * m
        dX_row += (rstd_row[:, None]) * (
            -(1 / n_cols) * (rstd_row * rstd_row * tl.sum(m * X_row, axis=1))[:, None] * X_row
        )

        if COMPUTE_DW:
            dW_tile += (dY_row * (X_row * rstd_row[:, None]).to(X_dtype)).to(tl.float32)

        tl.store(
            dX_ptr + row_idx[:, None] * dX_row_stride + col_offsets[None, :],
            dX_row,
            mask=row_mask[:, None] & col_mask[None, :],
        )

    if COMPUTE_DW:
        tl.store(dW_ptr + pid * dW_row_stride + col_offsets, tl.sum(dW_tile, 0), mask=col_mask)


@cache
def _sm_count(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def resolve_row_schedule(n_rows: int, sm_count: int) -> RowSchedule:
    """Up to ``_ROW_PROGRAMS_PER_SM`` programs an SM, none walking fewer than ``_ROW_PROGRAMS_MIN_ROWS`` rows, and no
    program without a row."""
    if n_rows == 0:
        return RowSchedule(1, 0, _ROW_STAGES)
    programs = max(1, min(sm_count * _ROW_PROGRAMS_PER_SM, n_rows // _ROW_PROGRAMS_MIN_ROWS))
    rows_per_program = math.ceil(n_rows / programs)
    return RowSchedule(math.ceil(n_rows / rows_per_program), rows_per_program, _ROW_STAGES)


def resolve_block_programs(n_rows: int, sm_count: int) -> int:
    """Programs of the block kernel, which strides over ``_BLOCK_ROWS``-row tiles."""
    return max(1, min(sm_count * _BLOCK_PROGRAMS_PER_SM, math.ceil(n_rows / _BLOCK_ROWS)))


def _supports_call(dY, X, W, RSTD, casting_mode, block_size) -> bool:
    return (
        dY.is_cuda
        and W is not None
        and casting_mode == _LLAMA_CASTING_MODE
        and dY.dtype in torch_to_triton_dtype
        and X.dtype in torch_to_triton_dtype
        and RSTD.stride(0) == 1
        and dY.shape[-1] <= block_size
    )


def rms_norm_backward(dY, X, W, RSTD, offset, casting_mode, BLOCK_SIZE, num_warps, in_place, row_mode, needs_dw=None):
    """Liger's ``rms_norm_backward`` contract: ``(dX, dW)``, ``dX`` written into ``dY`` when ``in_place``. A call the
    kernels do not take (off CUDA, no weight, another casting mode or dtype) runs Liger's function."""
    if not _supports_call(dY, X, W, RSTD, casting_mode, BLOCK_SIZE):
        extra = {"needs_dw": needs_dw} if _LIGER_TAKES_NEEDS_DW else {}
        return _liger_backward(
            dY, X, W, RSTD, offset, casting_mode, BLOCK_SIZE, num_warps, in_place, row_mode, **extra
        )

    shape = dY.shape
    dY = dY.view(-1, shape[-1])
    n_rows, n_cols = dY.shape
    compute_dw = needs_dw is None or needs_dw
    dX = dY if in_place else torch.empty_like(dY)
    sm_count = _sm_count(X.device)
    with device_context(X.device):
        uses_row_kernel = BLOCK_SIZE > _BLOCK_KERNEL_MAX_COLS or n_rows < _BLOCK_KERNEL_MIN_ROWS or row_mode
        if uses_row_kernel:
            schedule = resolve_row_schedule(n_rows, sm_count)
            programs = schedule.programs
        else:
            programs = resolve_block_programs(n_rows, sm_count)
        partials = torch.empty((programs, n_cols), dtype=torch.float32, device=W.device) if compute_dw else None
        arguments = (
            dY,
            dY.stride(0),
            dX,
            dX.stride(0),
            X,
            X.stride(0),
            torch_to_triton_dtype[X.dtype],
            W,
            RSTD,
            partials,
            partials.stride(0) if compute_dw else 0,
            n_rows,
            n_cols,
            offset,
        )
        if uses_row_kernel:
            _row_backward_kernel[(programs,)](
                *arguments,
                schedule.rows_per_program,
                BLOCK_SIZE=BLOCK_SIZE,
                COMPUTE_DW=compute_dw,
                STAGES=schedule.stages,
                num_warps=num_warps,
            )
        else:
            _block_backward_kernel[(programs,)](
                *arguments,
                BLOCK_SIZE=BLOCK_SIZE,
                BLOCK_ROW=_BLOCK_ROWS,
                COMPUTE_DW=compute_dw,
                STAGES=_BLOCK_STAGES,
                num_warps=num_warps,
            )
    dW = partials.sum(dim=0).to(W.dtype) if compute_dw else None
    return dX.view(*shape), dW


def patch_liger_rms_norm_backward() -> None:
    """Idempotent: ``LigerRMSNormFunction.backward`` runs :func:`rms_norm_backward` unless ``HALO_RMS_NORM_BACKWARD=0``.
    Raises where Liger no longer binds the function by that name."""
    if not env_flag("HALO_RMS_NORM_BACKWARD", True):
        return
    if liger_rms_norm.rms_norm_backward is rms_norm_backward:
        return
    if liger_rms_norm.rms_norm_backward is not _liger_backward:
        raise RuntimeError(
            "liger_kernel.ops.rms_norm.rms_norm_backward was replaced by another patch; unset "
            "HALO_RMS_NORM_BACKWARD or drop that patch"
        )
    liger_rms_norm.rms_norm_backward = rms_norm_backward
