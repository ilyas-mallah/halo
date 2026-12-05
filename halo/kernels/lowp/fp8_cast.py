"""Fused E4M3 casts for the FP8 decoder linears: one read of a BF16 tensor writes the operands a GEMM needs, the
dequantization scale of the call and the abs-max the next call's delayed scale divides by.

The fused launch reads the source once and writes 4 to 6 bytes an element, where the eager chain of a kernel a stage
moves about 21 through FP32 temporaries; a card older than SM90 and the CPU take that eager equivalent.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.lowp.quantization import E4M3_MAX

FP8_DTYPE = torch.float8_e4m3fn
# One program per 64 x 128 block: 16 KB of BF16 in, 8 KB an orientation out, the block the S4 sweep on one H200 found
# fastest at every Qwen3-4B shape it timed.
BLOCK_ROWS = 64
BLOCK_COLS = 128
# Elements per program of the abs-max pass.
AMAX_CHUNK = 8192
# The compute capability whose MMA these casts feed.
MIN_CAPABILITY = 9
_TINY = torch.finfo(torch.float32).tiny
# Smallest abs-max a cast carries forward: the largest magnitude that still scales to 448 without overflowing the
# reciprocal, so an all-zero tensor leaves a floor a later one can divide by instead of an infinity.
AMAX_FLOOR = E4M3_MAX * _TINY
# The kernel's view of E4M3's largest magnitude: a @triton.jit body reads no plain module global, only a constexpr.
_E4M3 = tl.constexpr(E4M3_MAX)


@triton.jit
def _amax_kernel(x_ptr, amax_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs, mask=offs < n, other=0.0).to(tl.float32)
    tl.atomic_max(amax_ptr, tl.max(tl.abs(x), axis=0))


@triton.jit
def _column_amax_kernel(x_ptr, out_ptr, rows, cols, BR: tl.constexpr, BC: tl.constexpr):
    offs_r = tl.program_id(0).to(tl.int64) * BR + tl.arange(0, BR)
    offs_c = tl.program_id(1) * BC + tl.arange(0, BC)
    mask = (offs_r[:, None] < rows) & (offs_c[None, :] < cols)
    x = tl.load(x_ptr + offs_r[:, None] * cols + offs_c[None, :], mask=mask, other=0.0).to(tl.float32)
    tl.atomic_max(out_ptr + offs_c, tl.max(tl.abs(x), axis=0), mask=offs_c < cols)


@triton.jit
def _choose_kernel(cols_ptr, slot_ptr, index_ptr, rest_ptr, width, count, BLOCK: tl.constexpr):
    """One program: read the two column abs-max vectors a split call measured, pick the ``count`` channels with the
    largest product (the first of equal ones), write each channel's slot (or -1), the chosen channels in slot order,
    the abs-max of the channels left, and clear the vectors for the call that measures the next ones."""
    offs = tl.arange(0, BLOCK)
    inside = offs < width
    x = tl.load(cols_ptr + offs, mask=inside, other=0.0)
    w = tl.load(cols_ptr + width + offs, mask=inside, other=0.0)
    score = tl.where(inside, x * w, -1.0)
    slot = tl.full((BLOCK,), -1, tl.int32)
    for j in range(0, count):
        top = tl.argmax(score, axis=0)
        slot = tl.where(offs == top, j, slot)
        score = tl.where(offs == top, -2.0, score)
        tl.store(index_ptr + j, top.to(tl.int64))
    left = slot < 0
    tl.store(slot_ptr + offs, slot, mask=inside)
    tl.store(rest_ptr, tl.max(tl.where(left, x, 0.0), axis=0))
    tl.store(rest_ptr + 1, tl.max(tl.where(left, w, 0.0), axis=0))
    zero = tl.zeros((BLOCK,), tl.float32)
    tl.store(cols_ptr + offs, zero, mask=inside)
    tl.store(cols_ptr + width + offs, zero, mask=inside)


@triton.jit
def _cast_kernel(
    x_ptr,
    row_ptr,
    tr_ptr,
    amax_in_ptr,
    amax_out_ptr,
    deq_ptr,
    used_amax_ptr,
    keep_ptr,
    slot_ptr,
    colmax_ptr,
    compact_ptr,
    rows,
    cols,
    kslots,
    TRACK: tl.constexpr,
    WRITE_ROW: tl.constexpr,
    WRITE_T: tl.constexpr,
    SAVE_AMAX: tl.constexpr,
    MASKED: tl.constexpr,
    SLOTS: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    amax = tl.maximum(tl.load(amax_in_ptr), 1e-30)
    first = (pid_r == 0) & (pid_c == 0)
    if WRITE_ROW:
        tl.store(deq_ptr, amax / _E4M3, mask=first)
    if SAVE_AMAX:
        tl.store(used_amax_ptr, amax, mask=first)
    offs_r = pid_r.to(tl.int64) * BR + tl.arange(0, BR)
    offs_c = pid_c.to(tl.int64) * BC + tl.arange(0, BC)
    mask = (offs_r[:, None] < rows) & (offs_c[None, :] < cols)
    x = tl.load(x_ptr + offs_r[:, None] * cols + offs_c[None, :], mask=mask, other=0.0).to(tl.float32)
    if SLOTS:
        # A delayed split: this call's column abs-maxes for the next choice, the chosen columns copied exactly into
        # their slot of the compact operand, then zeroed in the FP8 operand.
        tl.atomic_max(colmax_ptr + offs_c, tl.max(tl.abs(x), axis=0), mask=offs_c < cols)
        slot = tl.load(slot_ptr + offs_c, mask=offs_c < cols, other=-1)
        chosen = slot >= 0
        tl.store(
            compact_ptr + offs_r[:, None] * kslots + slot[None, :], x.to(tl.bfloat16), mask=mask & chosen[None, :]
        )
        x = tl.where(chosen[None, :], 0.0, x)
    if MASKED:
        x = tl.where(tl.load(keep_ptr + offs_c, mask=offs_c < cols, other=0.0)[None, :] > 0.0, x, 0.0)
    if TRACK:
        # The next call's delayed scale, so this launch is the only one the tensor costs
        tl.atomic_max(amax_out_ptr, tl.maximum(tl.max(tl.max(tl.abs(x), axis=1), axis=0), 448.0 * 1.1754944e-38))
    y = tl.minimum(tl.maximum(x * (_E4M3 / amax), -_E4M3), _E4M3).to(tl.float8e4nv)
    if WRITE_ROW:
        tl.store(row_ptr + offs_r[:, None] * cols + offs_c[None, :], y, mask=mask)
    if WRITE_T:
        tl.store(tr_ptr + offs_c[None, :] * rows + offs_r[:, None], y, mask=mask)


def supported_capability(capability: tuple[int, int] | None) -> bool:
    """Whether a device's compute capability takes the scaled matmul and the casts that feed it.

    The one place the floor is read: a launcher deciding whether to convert a model passes the capability it read, and
    ``fused_casts`` passes the operand's own, so the two can never disagree about which devices qualify.
    """
    return capability is not None and capability[0] >= MIN_CAPABILITY


def fused_casts(x: torch.Tensor) -> bool:
    """Whether ``x`` takes the fused Triton casts: a contiguous 2D BF16 tensor on an SM90 or newer device."""
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and x.is_contiguous()
        and supported_capability(torch.cuda.get_device_capability(x.device))
    )


def scalar(value: float, like: torch.Tensor) -> torch.Tensor:
    """A 0-dim FP32 tensor on ``like``'s device, the shape every scale here and ``torch._scaled_mm`` take.

    Filled by a kernel on the device, never copied from a host scalar: ``torch.tensor(..., device=``cuda``)`` stages the
    value through a pageable host-to-device copy, which a captured step may not take ("Cannot copy between CPU and CUDA
    tensors during CUDA graph capture unless the CPU tensor is pinned"), and one projection's weight amax is built inside
    the captured forward every step.
    """
    out = torch.zeros((), dtype=torch.float32, device=like.device)
    return out if value == 0.0 else out.fill_(value)


def _eager_cast(x: torch.Tensor, deq: torch.Tensor) -> torch.Tensor:
    """One tensor's E4M3 arithmetic without the fusion: ``x / deq`` clamped to the E4M3 range."""
    return (x.float() / deq).clamp_(-E4M3_MAX, E4M3_MAX).to(FP8_DTYPE)


def _eager_pair(x: torch.Tensor, deq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The fused casts' arithmetic without the fusion, in both orientations."""
    quantized = _eager_cast(x, deq)
    return quantized, quantized.t().contiguous()


def abs_max(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Write the largest magnitude of ``x`` into 0-dim FP32 ``out``, in one launch on a fused device."""
    out.zero_()
    if not fused_casts(x):
        return out.copy_(x.abs().amax().float())
    _amax_kernel[(triton.cdiv(x.numel(), AMAX_CHUNK),)](x, out, x.numel(), BLOCK=AMAX_CHUNK, num_warps=8)
    return out


def column_amax(x: torch.Tensor) -> torch.Tensor:
    """The largest magnitude of every column of 2D ``x``, as a 1D FP32 vector, in one launch on a fused device."""
    if not fused_casts(x):
        return x.abs().amax(dim=0).float()
    rows, cols = x.shape
    out = torch.zeros(cols, dtype=torch.float32, device=x.device)
    _column_amax_kernel[(triton.cdiv(rows, BLOCK_ROWS), triton.cdiv(cols, BLOCK_COLS))](
        x, out, rows, cols, BR=BLOCK_ROWS, BC=BLOCK_COLS, num_warps=8
    )
    return out


def dequantization_scale(amax: torch.Tensor) -> torch.Tensor:
    """The scale :func:`cast` reports for an abs-max, for a caller that quantized at another one."""
    return amax.float().clamp_min(1e-30) / E4M3_MAX


def _fused_cast(
    x: torch.Tensor,
    amax: torch.Tensor,
    *,
    row: torch.Tensor | None = None,
    transposed: torch.Tensor | None = None,
    deq: torch.Tensor | None = None,
    carried: torch.Tensor | None = None,
    used_amax: torch.Tensor | None = None,
    keep: torch.Tensor | None = None,
    slots: torch.Tensor | None = None,
    colmax: torch.Tensor | None = None,
    compact: torch.Tensor | None = None,
) -> None:
    """One launch over ``x``, writing only the operands and the scalars the caller passes.

    A pointer the caller leaves out is a destination the launch does not write, so a cast that needs one orientation
    allocates one FP8 tensor and not both. ``carried`` takes the abs-max this call measures, ``used_amax`` the abs-max
    it divides by, which is what lets a backward replay the forward's exact quantization. ``keep`` is one FP32 entry a
    column, and a column it marks zero is written as zeros. ``slots`` is one INT32 entry a column, the slot of a chosen
    column in ``compact`` or -1: the chosen columns are zeroed in the operand, copied exactly into ``compact`` and the
    abs-max of every column is maxed into ``colmax``.
    """
    if carried is not None:
        carried.zero_()
    rows, cols = x.shape
    _cast_kernel[(triton.cdiv(rows, BLOCK_ROWS), triton.cdiv(cols, BLOCK_COLS))](
        x,
        row if row is not None else x,
        transposed if transposed is not None else x,
        amax,
        carried if carried is not None else amax,
        deq if deq is not None else amax,
        used_amax if used_amax is not None else amax,
        keep if keep is not None else amax,
        slots if slots is not None else amax,
        colmax if colmax is not None else amax,
        compact if compact is not None else x,
        rows,
        cols,
        compact.shape[1] if compact is not None else 0,
        TRACK=carried is not None,
        WRITE_ROW=row is not None,
        WRITE_T=transposed is not None,
        SAVE_AMAX=used_amax is not None,
        MASKED=keep is not None,
        SLOTS=slots is not None,
        BR=BLOCK_ROWS,
        BC=BLOCK_COLS,
        num_warps=8,
    )


def cast(
    x: torch.Tensor,
    amax: torch.Tensor,
    *,
    carried: torch.Tensor | None = None,
    extended: bool = True,
    used_amax: torch.Tensor | None = None,
    keep: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Cast ``x`` to E4M3 by ``amax`` and return ``(row major, transposed, dequantization scale)``.

    ``amax`` is the abs-max to normalize by, the previous call's with a delayed scale or a fresh :func:`abs_max`. When
    ``carried``, a 0-dim tensor distinct from ``amax``, the cast also tracks this call's abs-max there for the next one,
    in the same launch; without it the caller already knows the scale. ``extended`` false skips the transposed copy.
    ``used_amax``, when given, is written the abs-max this call divides by, so :func:`cast_transposed` can replay the
    same quantization later without the caller keeping the FP8 tensor. ``keep``, one FP32 entry a column, zeroes the
    columns it marks zero: the ones a caller multiplies exactly instead.
    """
    if not fused_casts(x):
        deq = (amax.float() / E4M3_MAX).clamp_min(_TINY)
        if used_amax is not None:
            used_amax.copy_(amax)
        if carried is not None:
            abs_max(x, carried).clamp_min_(AMAX_FLOOR)
        row_major, transposed = _eager_pair(x if keep is None else x.masked_fill(keep == 0, 0.0), deq)
        return row_major, (transposed if extended else None), deq

    rows, cols = x.shape
    quantized = torch.empty(x.shape, dtype=FP8_DTYPE, device=x.device)
    transposed = torch.empty((cols, rows), dtype=FP8_DTYPE, device=x.device) if extended else None
    deq = torch.empty((), dtype=torch.float32, device=x.device)
    _fused_cast(
        x, amax, row=quantized, transposed=transposed, deq=deq, carried=carried, used_amax=used_amax, keep=keep
    )
    return quantized, transposed, deq


def cast_transposed(x: torch.Tensor, amax: torch.Tensor) -> torch.Tensor:
    """Cast ``x`` to E4M3 by ``amax`` and return only the transposed copy.

    This is the second read of a tensor whose row major copy the forward already wrote and dropped: the backward passes
    the abs-max the forward used, so the operands the GEMMs see do not depend on which of them the step kept.
    """
    if not fused_casts(x):
        deq = (amax.float() / E4M3_MAX).clamp_min(_TINY)
        return _eager_pair(x, deq)[1]
    rows, cols = x.shape
    transposed = torch.empty((cols, rows), dtype=FP8_DTYPE, device=x.device)
    _fused_cast(x, amax, transposed=transposed)
    return transposed


def take_outliers(
    columns: torch.Tensor, count: int, *, fused: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The ``count`` channels a delayed split call multiplies exactly, chosen from the column abs-maxes the previous call
    measured, as ``(slots, index, rest)``.

    ``columns`` is FP32 ``[2, width]``, the input's row then the weight's. A channel's score is the product of its two
    abs-maxes, the first of equal scores wins, and the choice is the same on a device and off it. ``slots`` is INT32
    ``[width]`` (a chosen channel's position in ``index``, else -1), ``index`` INT64 ``[count]`` in slot order, ``rest``
    FP32 ``[2]``, the abs-max of the input's and of the weight's channels left to FP8. ``columns`` is cleared for the
    call that measures the next ones. One launch where ``fused``, no host read and no shape that depends on a value.
    """
    width = columns.shape[1]
    slots = torch.empty(width, dtype=torch.int32, device=columns.device)
    index = torch.empty(count, dtype=torch.int64, device=columns.device)
    rest = torch.empty(2, dtype=torch.float32, device=columns.device)
    if fused:
        _choose_kernel[(1,)](
            columns, slots, index, rest, width, count, BLOCK=max(triton.next_power_of_2(width), 16), num_warps=16
        )
        return slots, index, rest
    order = torch.sort(columns[0] * columns[1], descending=True, stable=True).indices[:count]
    index.copy_(order)
    slots.fill_(-1).index_copy_(0, index, torch.arange(count, dtype=torch.int32, device=columns.device))
    rest.copy_(columns.index_fill(1, index, 0.0).amax(dim=1))
    columns.zero_()
    return slots, index, rest


def cast_split(
    x: torch.Tensor, amax: torch.Tensor, slots: torch.Tensor, index: torch.Tensor, colmax: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cast 2D ``x`` to E4M3 by ``amax`` with the channels ``slots`` names zeroed, in one launch on a fused device.

    The abs-max of every column is maxed into FP32 ``colmax`` (zeroed by :func:`take_outliers`), and the chosen columns
    are copied exactly into a BF16 ``[rows, len(index)]`` operand in slot order. Returns ``(row major, dequantization
    scale, compact operand)``.
    """
    if not fused_casts(x):
        deq = (amax.float() / E4M3_MAX).clamp_min(_TINY)
        colmax.copy_(torch.maximum(colmax, x.abs().amax(dim=0).float()))
        return _eager_cast(x.index_fill(1, index, 0.0), deq), deq, x.index_select(1, index)
    rows, cols = x.shape
    quantized = torch.empty(x.shape, dtype=FP8_DTYPE, device=x.device)
    compact = torch.empty((rows, index.shape[0]), dtype=torch.bfloat16, device=x.device)
    deq = torch.empty((), dtype=torch.float32, device=x.device)
    _fused_cast(x, amax, row=quantized, deq=deq, slots=slots, colmax=colmax, compact=compact)
    return quantized, deq, compact
