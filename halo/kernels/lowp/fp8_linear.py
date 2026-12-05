"""Tensor scaled E4M3FN GEMMs for the bias free BF16 decoder projections of one step, ``x @ W.T``, ``g @ W`` and
``g.T @ x``, with fused Triton casts and optional retention of the transposed FP8 weight for backward.

An activation scales by its previous call's abs-max, a weight by its own. A delayed split (``outlier_delayed``) takes
both from the previous call's column abs-maxes. ``eligible`` is the gate and ``_workspace_fits`` the scratch guard.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.kernels.lowp.fp8_cast import (
    FP8_DTYPE,
    abs_max,
    cast,
    cast_split,
    cast_transposed,
    column_amax,
    dequantization_scale,
    fused_casts,
    scalar,
    take_outliers,
)
from halo.kernels.lowp.fp8_gemm_plans import planned_scaled_mm
from halo.kernels.lowp.quantization import E4M3_MAX

logger = logging.getLogger(__name__)

# The dense rates the S4 shape sweep on one H200 measured, job . BF16 ran 0.68 to 1.19 PFLOP/s
# over the timed shapes and the gate takes the low end, so it declines a shape the sweep accepted rather than the other
# way round. FP8 fast accumulated measured 1.6x to 1.9x the BF16 time of the same operand; 1.15 PFLOP/s is 1.65x of the
# BF16 figure. The fused cast moved 6.5 GB of weight operands in 2.2 ms, 3 TB/s, and 4.5 TB/s is its H200 peak. A launch
# is 2 us of the time a step pays for the kernels around it.
_BF16_FLOPS = 0.70e15
_FP8_FLOPS = 1.15e15
_CAST_BANDWIDTH = 4.5e12
_LAUNCH_SECONDS = 2e-6
# The sweep's narrow projections underfill the FP8 tiles relative to its wide ones: every shape below 2048 columns lost
# more of its FP8 advantage than its GEMM size predicts, and above it the loss is flat.
_FULL_RATE_WIDTH = 16 * 128
# The opt-in K/V path uses the narrowest measured width. At that width the measured GEMM gain was 1.60x at 4096 rows.
_KV_RATE_WIDTH = 8 * 128
_KV_FP8_FLOPS = 1.60 * _BF16_FLOPS
# The saving a call has to clear by, above the sweep's 3 percent run to run spread.
_COST_MARGIN = 0.10
# torch._scaled_mm's operand alignment.
_ALIGNMENT = 16
# What a cuBLAS refusal of a scaled matmul says, against a real fault that must propagate.
_UNSUPPORTED_MARKERS = ("CUBLAS_STATUS_NOT_SUPPORTED", "not supported")
# Whether this run's steps replay a CUDA graph, so the cost gate does not charge a cast's CPU launches: see
# ``set_launch_free``. Off until a trainer that installs a step graph says otherwise.
_LAUNCH_FREE = False
# Whether this step's projections run in bf16 because the run is warming up: see ``set_fp8_warmup``. Off by default.
_FP8_WARMUP = False
# The fewest channels a split call multiplies in BF16, and the granule that count rounds up to so the exact product's
# contraction stays a multiple of eight.
_OUTLIER_MIN_CHANNELS = 4
_OUTLIER_GRANULE = 8
# The device launches a split call adds: two column reductions, the score, the choice, the mask, two scales and the
# exact product's gathers and accumulate.
_SPLIT_LAUNCHES = 9
# A delayed split's launches beyond the casts: the choice, the exact product's accumulate and the whole abs-maxes.
_DELAYED_SPLIT_LAUNCHES = 3
# What one gathered element costs in memory traffic: it reads a 32 byte sector and writes two bytes.
_GATHER_BYTES = 34


def _unsupported(error: RuntimeError) -> bool:
    """Whether a scaled matmul failed for a shape cuBLAS declines rather than for a real fault."""
    text = str(error)
    return isinstance(error, NotImplementedError) or any(marker in text for marker in _UNSUPPORTED_MARKERS)


# The causes a decline has been logged for, and the shapes whose cause was already worked out, so a run logs each cause once
# and a declined shape costs one set lookup per call after its first.
_logged_declines: set[str] = set()
_declined_shapes: set[tuple] = set()


def _log_decline(cause: str, shape: tuple, *, loud: bool = True) -> None:
    """Say once per cause that a projection runs BF16 instead of FP8: a warning for a shape or layout the scaled matmul
    cannot take or a cuBLAS refusal, an info line for the cost model's verdict."""
    if cause in _logged_declines:
        return
    _logged_declines.add(cause)
    (logger.warning if loud else logger.info)(
        "FP8 declined for (rows, contraction, cols) %s: %s. Using BF16 for these projections; logged once per cause.",
        shape,
        cause,
    )


def _decline_cause(
    rows: int,
    contraction: int,
    cols: int,
    like: torch.Tensor,
    weight: torch.Tensor,
    fp8_backward: bool,
    *,
    pad_rows: bool = True,
) -> tuple[str, bool]:
    """Why a projection declined this call, and whether the cause is a shape the scaled matmul cannot take (loud) or the
    cost model's verdict (quiet). ``pad_rows`` is false for a call that holds its operands at the rows they have."""
    if not weight.is_contiguous():
        return "the weight is not contiguous", True
    if rows <= 0:
        return "the batch holds no rows", True
    if contraction % _ALIGNMENT or cols % _ALIGNMENT:
        return f"a projection width is not a multiple of {_ALIGNMENT}", True
    if fp8_backward and not pad_rows and rows % _ALIGNMENT:
        return f"the token count is not a multiple of {_ALIGNMENT} and this call carries no zero tail", True
    if not _supports_scaled_mm(rows, contraction, cols, like, backward=fp8_backward, pad_rows=True):
        return "this device has no fused FP8 casts", True
    return "the cost model prices BF16 below FP8 at this shape", False


def _declined(
    where: str,
    rows: int,
    contraction: int,
    cols: int,
    like: torch.Tensor,
    weight: torch.Tensor,
    fp8_backward: bool,
    *,
    pad_rows: bool,
) -> None:
    """Log a declined call's cause once per cause, and its shape's verdict once per shape."""
    shape = (where, rows, contraction, cols, fp8_backward)
    if shape in _declined_shapes:
        return
    _declined_shapes.add(shape)
    cause, loud = _decline_cause(rows, contraction, cols, like, weight, fp8_backward, pad_rows=pad_rows)
    _log_decline(f"{where}{cause}", (rows, contraction, cols), loud=loud)


def _padded_rows(rows: int) -> int:
    """The token count a cast and a GEMM take: ``rows`` rounded up to the scaled matmul's operand alignment.

    The tail is zeros. A zero row of the input contributes nothing to the weight gradient, which sums over the rows, and
    its own output and input gradient rows are dropped before the reshape, so padding changes no number the step uses;
    what it changes is that an unaligned token count is a cost the gate prices and a shape it can accept, rather than
    a shape it declines without a word.
    """
    return -(-rows // _ALIGNMENT) * _ALIGNMENT


def outlier_channels(contraction: int, share: float) -> int:
    """How many of ``contraction`` input channels a split call multiplies in BF16: ``share`` of them, at least
    :data:`_OUTLIER_MIN_CHANNELS`, rounded up to :data:`_OUTLIER_GRANULE` and never all of them."""
    count = max(_OUTLIER_MIN_CHANNELS, math.ceil(share * contraction))
    count = -(-count // _OUTLIER_GRANULE) * _OUTLIER_GRANULE
    return min(count, contraction - 1)


def _cost_wins(
    rows: int,
    contraction: int,
    cols: int,
    fp8_backward: bool,
    *,
    retain_weight_transpose: bool = False,
    use_kv_cost: bool = False,
    reuse_input_cast: bool = False,
    launches_paid: bool = True,
    outlier_share: float = 0.0,
    outlier_delayed: bool = False,
) -> bool:
    """Whether FP8 of this shape saves more than the casts and launches a step of it costs.

    The GEMM's own time is the operand count over a measured rate, FP8 discounted by how narrow the projection is. The
    cast traffic is what a step of this shape reads and writes: the weight once with its amax, the input once, and with
    a backward the gradient pair plus the transposed weight and input the two backward GEMMs need. ``launches_paid`` is
    false for a step a CUDA graph replays, where the cast kernels are dispatched once at capture and no CPU launch of
    them is part of the step's cost: the same shapes then qualify at a smaller batch.

    With an FP8 backward the token count is rounded up to the operand alignment, which is what the FP8 arm pays and the
    BF16 arm does not, and an unaligned shape also pays the copy into its zero tail. Both are what the padded call
    costs, so the verdict stays a function of ``(rows, contraction, cols)`` and never reads the input.
    """
    padded = _padded_rows(rows) if fp8_backward else rows
    weights = contraction * cols
    inputs = rows * contraction
    gradients = rows * cols
    padded_inputs = padded * contraction
    padded_gradients = padded * cols
    flops = (6 if fp8_backward else 2) * rows * weights
    bf16_time = flops / _BF16_FLOPS
    rate, full_width = (_KV_FP8_FLOPS, _KV_RATE_WIDTH) if use_kv_cost else (_FP8_FLOPS, _FULL_RATE_WIDTH)
    width_efficiency = min(contraction, cols, full_width) / full_width
    fp8_time = (6 if fp8_backward else 2) * padded * weights / (rate * width_efficiency)
    # A cast reads BF16 and writes one FP8 layout, and the weight's amax reads it once more.
    if fp8_backward:
        cast_bytes = (6 if retain_weight_transpose else 8) * weights + 6 * padded_inputs + 4 * padded_gradients
        launches = 8 if retain_weight_transpose else 9
    else:
        cast_bytes = 5 * weights + 3 * padded_inputs
        launches = 5
    if reuse_input_cast:
        cast_bytes -= 3 * padded_inputs
        launches -= 2
    if padded != rows:
        # The tail is copied, not gathered: the input in the forward (once for the siblings that share its cast), then
        # the input again and the gradient in the backward, 2 bytes read and 2 written an element, over the rows that
        # exist rather than over the tail the lines above already price.
        cast_bytes += 4 * ((0 if reuse_input_cast else inputs) + inputs + gradients)
    if outlier_share:
        # The exact channels: their BF16 product and the accumulate that reads and writes the output once more. A call
        # that chooses its own channels also reads the input's columns and gathers both operands; a delayed one has
        # the casts write the compact operands, two bytes an element.
        outliers = outlier_channels(contraction, outlier_share)
        fp8_time += 2 * rows * outliers * cols / _BF16_FLOPS
        if outlier_delayed:
            cast_bytes += 4 * gradients + 2 * outliers * (rows + cols)
            launches += _DELAYED_SPLIT_LAUNCHES
        else:
            cast_bytes += 2 * inputs + 4 * gradients + _GATHER_BYTES * outliers * (rows + cols)
            launches += _SPLIT_LAUNCHES
    # A replayed step pays a cast's GPU time and none of its CPU launches: the graph dispatched them at capture.
    fp8_time += cast_bytes / _CAST_BANDWIDTH + (launches * _LAUNCH_SECONDS if launches_paid else 0.0)
    return fp8_time <= bf16_time * (1 - _COST_MARGIN)


def set_launch_free(launch_free: bool) -> None:
    """Declare whether this run's steps replay a CUDA graph, so the cost gate prices a cast's launches or not.

    A run-level switch and not a per-call query: the shapes a step takes must not change between the eager steps that
    warm the capture and the steps the graph replays, and the trainer that installs a step graph is the only thing that
    knows the answer. Off by default, which is the gate the S4 head was measured with.
    """
    global _LAUNCH_FREE
    _LAUNCH_FREE = launch_free


def launch_free() -> bool:
    """Whether the cost gate is pricing a replayed step, as ``set_launch_free`` last declared."""
    return _LAUNCH_FREE


def set_fp8_warmup(active: bool) -> None:
    """Declare whether the step the trainer is about to take runs the FP8 linears in bf16.

    The first step's forward has no delayed amax history behind it, so it primes every scale from the tensor it reads,
    which is the least safe step of a run. A run-level switch and not a per-call query: the trainer knows how many
    steps it holds, and the step a graph captures reads the flag in Python at capture time. Off by default.
    """
    global _FP8_WARMUP
    _FP8_WARMUP = active


def fp8_warmup() -> bool:
    """Whether the FP8 linears hold this step in bf16, as ``set_fp8_warmup`` last declared."""
    return _FP8_WARMUP


def _capturing() -> bool:
    """Whether the current stream is under a CUDA graph capture.

    Two of the decisions below cannot be asked again by the steps a graph replays, which run no Python: the switch that
    advances a delayed scale, and the two queries the workspace guard makes.
    """
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _workspace_fits(like: torch.Tensor, needed: int) -> bool:
    """Whether ``needed`` bytes of scratch fit free device memory plus what the allocator already holds and can reuse.
    Each projection prices its scratch against free memory with it before the scratch is allocated.

    Answered off the eager path only: a capture takes the eager steps' answer for its own, since a replay repeats the
    allocations the capture made and asks the allocator for nothing it has not already handed out.
    """
    if _capturing():
        return True
    device = like.device
    free, _total = torch.cuda.mem_get_info(device)
    cached = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    return needed <= free + cached


def _backward_bytes(
    rows: int,
    contraction: int,
    cols: int,
    *,
    dgrad: bool,
    wgrad: bool,
    copy_grad: bool,
    retain_weight_transpose: bool = False,
) -> int:
    """The most a backward holds at once, in bytes: the gradient pair and one GEMM's operand casts.

    The dgrad cast is dropped before the wgrad cast is made, and the BF16 input and weight are the forward's own. A
    gradient that is not contiguous is copied first, which is the only buffer that lives across both casts.
    """
    gradient = rows * cols
    inputs = rows * contraction
    weights = contraction * cols
    dgrad_bytes = gradient + (0 if retain_weight_transpose else weights) + 2 * inputs if dgrad else 0
    wgrad_bytes = gradient + inputs + 2 * weights if wgrad else 0
    return (2 * gradient if copy_grad else 0) + max(
        2 * gradient if wgrad else gradient,
        dgrad_bytes + (gradient if wgrad else 0),
        wgrad_bytes + (2 * inputs if dgrad else 0),
    )


def _forward_bytes(
    rows: int, contraction: int, cols: int, *, retain_weight_transpose: bool = False, outlier_share: float = 0.0
) -> int:
    """What a forward holds at once, in bytes: the casts plus the BF16 output the GEMM writes, and a split call's two
    gathered operands."""
    exact = 2 * outlier_channels(contraction, outlier_share) * (rows + cols) if outlier_share else 0
    return rows * contraction + (2 if retain_weight_transpose else 1) * contraction * cols + 2 * rows * cols + exact


def eligible(
    rows: int,
    contraction: int,
    cols: int,
    like: torch.Tensor,
    *,
    fp8_backward: bool = True,
    retain_weight_transpose: bool = False,
    use_kv_cost: bool = False,
    reuse_input_cast: bool = False,
    pad_rows: bool = False,
    outlier_share: float = 0.0,
    outlier_delayed: bool = False,
) -> bool:
    """Whether this device and this shape take the FP8 GEMMs: the aliasing rules of the scaled matmul, the fused casts'
    own requirements, and the cost model's verdict, a model over the sweep's measured rates.

    ``pad_rows`` is the caller's promise to carry an unaligned token count through a zero tail, as the projection's own
    function does. A caller that holds operands at the rows they have (an emitted operand) leaves it off and the
    alignment stays a requirement of the FP8 backward."""
    return _supports_scaled_mm(rows, contraction, cols, like, backward=fp8_backward, pad_rows=pad_rows) and _cost_wins(
        rows,
        contraction,
        cols,
        fp8_backward,
        retain_weight_transpose=retain_weight_transpose,
        use_kv_cost=use_kv_cost,
        reuse_input_cast=reuse_input_cast,
        launches_paid=not _LAUNCH_FREE,
        outlier_share=outlier_share,
        outlier_delayed=outlier_delayed,
    )


def _supports_scaled_mm(
    rows: int, contraction: int, cols: int, like: torch.Tensor, *, backward: bool, pad_rows: bool = False
) -> bool:
    return (
        rows > 0
        and min(contraction, cols) > 0
        and contraction % _ALIGNMENT == 0
        and cols % _ALIGNMENT == 0
        and (pad_rows or not backward or rows % _ALIGNMENT == 0)
        and fused_casts(like)
    )


def _scaled(a: torch.Tensor, b: torch.Tensor, scale_a: torch.Tensor, scale_b: torch.Tensor) -> torch.Tensor:
    """``a @ b`` in FP8 with tensor scales, fast accumulated.

    cuBLASLt takes only a row major first operand and a column major second one, so ``a`` is the contiguous FP8 tensor
    and ``b`` is a transposed view of one, which is why a cast can write either orientation alone. A shape the shipped
    algorithm table names runs the table's algorithm.
    """
    planned = planned_scaled_mm(a, b, scale_a, scale_b)
    if planned is not None:
        return planned
    return torch._scaled_mm(  # pyright: ignore[reportPrivateImportUsage]
        a, b, scale_a, scale_b, out_dtype=torch.bfloat16, use_fast_accum=True
    )


def _channel_score(input_columns: torch.Tensor, weight_columns: torch.Tensor) -> torch.Tensor:
    """How much output a channel can carry, which is how much quantization error it can cost: the product of its
    largest activation and its largest weight."""
    return input_columns * weight_columns


def _split_matmul(
    flat: torch.Tensor, weight: torch.Tensor, share: float, record: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``flat @ weight.T`` with the few channels that carry the most output multiplied in BF16 and the rest in FP8.

    The channels are the top ``share`` of the contraction by :func:`_channel_score`, chosen from the two operands as
    this call finds them. They are zeroed in both FP8 operands, which divide by the abs-max of what is left, so the
    grid is not stretched by the outliers, and their exact product is accumulated into the output. Returns the output
    and the whole operands' abs-maxes, which the backward's own casts divide by. ``record``, FP32 ``[2, width]``, takes
    the two column abs-maxes it measured, which is what a delayed split's next call chooses from.
    """
    input_columns = column_amax(flat)
    weight_columns = column_amax(weight)
    if record is not None:
        record[0].copy_(input_columns)
        record[1].copy_(weight_columns)
    index = _channel_score(input_columns, weight_columns).topk(outlier_channels(flat.shape[1], share)).indices
    keep = torch.ones_like(input_columns).index_fill_(0, index, 0.0)
    x8, _, sx = cast(flat, (input_columns * keep).amax(), extended=False, keep=keep)
    w8, _, sw = cast(weight, (weight_columns * keep).amax(), extended=False, keep=keep)
    out = _scaled(x8, w8.t(), sx, sw)
    del x8, w8
    out.addmm_(flat.index_select(1, index), weight.index_select(1, index).t())
    return out, input_columns.amax(), weight_columns.amax()


def _delayed_split_matmul(
    flat: torch.Tensor, weight: torch.Tensor, share: float, columns: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """:func:`_split_matmul` with the channels and both scales taken from the previous call's column abs-maxes.

    ``columns`` holds them, FP32 ``[2, width]`` at a fixed address; one launch chooses the channels, clears it and
    reports the abs-max of the rest, each cast measures this call's columns back into it and copies the chosen channels
    into a compact operand, and the exact product runs on the two compact operands. No column reduction, gather or host
    read. The whole abs-maxes returned are this call's, read from what the casts measured.
    """
    count = outlier_channels(flat.shape[1], share)
    slots, index, rest = take_outliers(columns, count, fused=fused_casts(flat))
    x8, sx, x_compact = cast_split(flat, rest[0], slots, index, columns[0])
    w8, sw, w_compact = cast_split(weight, rest[1], slots, index, columns[1])
    out = _scaled(x8, w8.t(), sx, sw)
    del x8, w8
    out.addmm_(x_compact, w_compact.t())
    whole = columns.amax(dim=1)
    return out, whole[0], whole[1]


@dataclass
class _DelayedScale:
    """One tensor's delayed scaling: the abs-max its last cast measured, the pair its casts ping-pong, and whether a
    call has measured one yet."""

    amax: torch.Tensor
    next_amax: torch.Tensor
    primed: bool = False
    # The pair of E4M3 copies of one call's output gradient that a producer's backward launch wrote in flight,
    # offered to this scale's projection's backward; ``None`` once taken or when no producer emitted.
    pending_grad: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    @classmethod
    def like(cls, tensor: torch.Tensor) -> _DelayedScale:
        return cls(amax=scalar(0.0, tensor), next_amax=scalar(0.0, tensor))

    def cast(
        self, x: torch.Tensor, *, extended: bool, used_amax: torch.Tensor | None = None, fixed_addresses: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Cast ``x`` at this tensor's delayed scale, carrying the abs-max it measures into the next call.

        ``used_amax`` takes the abs-max this call divided by, which a backward needs to replay the same operand.
        """
        if not self.primed:
            abs_max(x, self.amax)
            self.primed = True
        row, transposed, deq = cast(x, self.amax, carried=self.next_amax, extended=extended, used_amax=used_amax)
        # A replayed step reads the addresses the capture used, and a caller that pinned them says so with
        # ``fixed_addresses``. Either way the new measurement has to reach the buffer the next call reads: one device
        # copy, placed after this launch and before that one in the graph.
        if _capturing() or fixed_addresses:
            self.amax.copy_(self.next_amax)
        else:
            self.amax, self.next_amax = self.next_amax, self.amax
        return row, transposed, deq

    def begin_emit(
        self, rows: int, n_cols: int, like: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """The buffers one producer launch works with: the row major and transposed E4M3 copies, the
        dequantization scale, and the producer's bf16 gradient edge, cached on the scale at fixed addresses from
        the first eager call of a shape on.

        The transposed copy is what the consuming projections' weight gradients read, so it lives across the
        backward by design. The gradient edge is never written by any launch: it exists as the autograd edge the
        consumers' backward return the bf16 input gradient through, because an E4M3 tensor as the producer's graph
        output would have the engine cast that gradient to E4M3, which quantizes it. A graph capture reuses the
        cached buffers and a call that would have to allocate inside a capture, or that has no measurement to
        divide by yet, gets ``None`` and the caller runs stock.
        """
        if not self.primed:
            return None
        cached = self.__dict__.get("_emit_cache")
        if cached is not None and cached[0].shape == (rows, n_cols):
            return cached
        if _capturing():
            return None
        if like.is_cuda and not _workspace_fits(like, 3 * rows * n_cols):
            return None
        row = torch.empty((rows, n_cols), dtype=FP8_DTYPE, device=like.device)
        transposed = torch.empty((n_cols, rows), dtype=FP8_DTYPE, device=like.device)
        cached = (
            row,
            transposed,
            torch.empty((), dtype=torch.float32, device=like.device),
            torch.empty((rows, n_cols), dtype=torch.bfloat16, device=like.device),
        )
        self.__dict__["_emit_cache"] = cached
        return cached

    def advance_after_emit(self) -> None:
        """Fold the measurement a producer launch just made into the scale its next call divides by: the same
        advance :meth:`cast` performs for its own launch, a device copy under capture and a swap outside one."""
        if _capturing():
            self.amax.copy_(self.next_amax)
        else:
            self.amax, self.next_amax = self.next_amax, self.amax

    def stage_grad_emit(
        self, rows: int, n_cols: int, like: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """The gradient-side twin of :meth:`begin_emit`: the pair of E4M3 copies of one call's output gradient that a
        producer's backward launch writes in flight, cached on the scale at fixed addresses from the first eager call
        of a shape on. The producer resets the destination and measures into it; the advance waits for the consumer's
        backward, which takes the pair exactly where its own cast would have measured and advanced, so every branch of
        the consumer's backward leaves the state the stock cast chain would have."""
        if not self.primed:
            return None
        cached = self.__dict__.get("_grad_emit_cache")
        if cached is not None and cached[0].shape == (rows, n_cols):
            return cached
        if _capturing():
            return None
        if like.is_cuda and not _workspace_fits(like, 2 * rows * n_cols):
            return None
        cached = (
            torch.empty((rows, n_cols), dtype=FP8_DTYPE, device=like.device),
            torch.empty((n_cols, rows), dtype=FP8_DTYPE, device=like.device),
            torch.empty((), dtype=torch.float32, device=like.device),
        )
        self.__dict__["_grad_emit_cache"] = cached
        return cached

    def offer_grad_pair(self, row8: torch.Tensor, tr8: torch.Tensor, deq: torch.Tensor) -> None:
        """Hand the pair a producer's backward just wrote to the consuming projection's backward."""
        self.pending_grad = (row8, tr8, deq)

    def take_grad_pair(self, rows: int, n_cols: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """The pair offered for this call's gradient cast, or ``None`` when there is none and the caller casts.

        The consumer's forward clears the slot before its backward can run, so a pair left over from an earlier step
        is never taken, and a pair whose shape does not match this gradient's is refused the same way."""
        pending = self.pending_grad
        if pending is None or pending[0].shape[0] != rows or pending[0].shape[1] != n_cols:
            return None
        self.pending_grad = None
        return pending


class SharedActivationCast:
    """Reuse a cast within one attention or MLP forward, with a delayed scale for the shared input."""

    def __init__(self, owner: nn.Module) -> None:
        self.active = False
        self.source: torch.Tensor | None = None
        self.result: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None
        self.scale: _DelayedScale | None = None
        owner.register_forward_pre_hook(self._enter)
        owner.register_forward_hook(self._leave, always_call=True)

    def _enter(self, _module, _args) -> None:
        self.active = True

    def _leave(self, _module, _args, _output) -> None:
        self.active = False
        self.source = None
        self.result = None

    def has_cast(self, source: torch.Tensor) -> bool:
        return self.source is source and self.result is not None

    def cast(
        self, source: torch.Tensor, flat: torch.Tensor, *, save_amax: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None:
        if not self.active or (self.source is not None and self.source is not source):
            return None
        if self.result is None:
            if self.scale is None:
                if flat.is_cuda and torch.cuda.is_current_stream_capturing():
                    return None
                self.scale = _DelayedScale.like(flat)
            used_amax = torch.empty_like(self.scale.amax) if save_amax else None
            row, _, deq = self.scale.cast(flat, extended=False, used_amax=used_amax, fixed_addresses=True)
            self.source = source
            self.result = row, deq, used_amax
        return self.result


@dataclass
class FP8State:
    """A projection's scaling state: one delayed scale for its activations and one for its gradients."""

    activation: _DelayedScale
    gradient: _DelayedScale
    shared_activation: SharedActivationCast | None = None
    # A delayed split's column abs-maxes, ``[2, width]`` at a fixed address, and whether a call has measured them.
    split_columns: torch.Tensor | None = None
    split_primed: bool = False
    # Set once a scaled matmul of an emitted operand was refused, so the producer's group gate stops offering
    # operands to this projection and it dequantizes nothing further.
    emit_failed: bool = False


@dataclass(frozen=True)
class FP8Operand:
    """The E4M3 operand a producer kernel emitted in flight: the row major copy its consumers' forward GEMMs read,
    the transposed copy their weight gradients read, the dequantization scale both were quantized at, and the
    producer's bf16 gradient edge the consumers' input gradients return through.

    Producers hand this where the bf16 activation used to go, so the activation is never written and never read by
    a cast. That drop is the route the S4 contract asks to select before omitting X: every consumer fallback is the
    bf16 linear on the operand dequantized back at its own scale (bf16 arithmetic, fp8-rounded values), and the
    stock bf16 producer path stays for every ineligible call (an unprimed scale, no room for the emit buffers, a
    capture without its cached decision, ``emit_failed``) and for consumers that are not armed projections.
    ``shape`` and ``dtype`` stand in for the tensor's, so callers written against a tensor keep working
    until the projections take over.
    """

    row: torch.Tensor
    transposed: torch.Tensor
    deq: torch.Tensor
    grad_edge: torch.Tensor

    @property
    def shape(self) -> torch.Size:
        return self.row.shape

    @property
    def dtype(self) -> torch.dtype:
        return torch.bfloat16


def operand_scale(consumers: list[nn.Linear], rows: int, contraction: int, like: torch.Tensor) -> _DelayedScale | None:
    """The one activation scale a producer's operand is quantized at, when every consumer wants the operand.

    A consumer wants it when it is a bias free ``FP8Linear`` with an FP8 backward, a primed scaling state created
    off capture, an eligible shape and no refused operand GEMM. The gate returns the first consumer's activation
    scale and repoints the rest at it, which is exact: they all read the same producer values, so running stock
    they would prime and advance identical scales in lockstep, and sharing one keeps that true across any later
    stock step. ``None`` sends the caller down the stock path, where every projection casts the bf16 itself.
    """
    states: list[FP8State] = []
    for consumer in consumers:
        if (
            not isinstance(consumer, FP8Linear)
            or consumer.bias is not None
            or not consumer.fp8_backward
            or consumer.outlier_share
        ):
            return None
        state = consumer.__dict__.get("_fp8_state")
        if state is None:
            if _capturing():
                return None
            state = FP8State(activation=_DelayedScale.like(like), gradient=_DelayedScale.like(like))
            consumer.__dict__["_fp8_state"] = state
        if state.emit_failed or not state.activation.primed or consumer.outlier_share:
            return None
        weight = consumer.weight
        if not weight.is_contiguous() or not eligible(rows, contraction, weight.shape[0], like, fp8_backward=True):
            return None
        states.append(state)
    if not states:
        return None
    shared = states[0].activation
    for state in states[1:]:
        state.activation = shared
    return shared


def grad_operand_scale(consumers: list[nn.Linear]) -> _DelayedScale | None:
    """The one gradient scale a producer's backward emits its gradient operand into, when every branch consumer's
    backward would cast a gradient at one: an armed, bias free ``FP8Linear`` with no refused operand GEMM, all
    sharing one state's gradient scale. The gate reads no shapes; arming is the scale's own state, the same rule
    the activation side's gate follows. ``None`` sends the producer back to stock and the consumer's backward casts
    the bf16 gradient itself, exactly as it does today."""
    scale = None
    for consumer in consumers:
        if not isinstance(consumer, FP8Linear) or consumer.bias is not None or not consumer.fp8_backward:
            return None
        state = consumer.__dict__.get("_fp8_state")
        if state is None or state.emit_failed or not state.gradient.primed:
            return None
        if scale is None:
            scale = state.gradient
        elif scale is not state.gradient:
            return None
    return scale


def _bf16_grads(
    needs_input: list[bool], ctx_shape: torch.Size, flat: torch.Tensor, weight: torch.Tensor, grad: torch.Tensor
) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None, None, None]:
    grad_x = (grad @ weight).reshape(ctx_shape) if needs_input[0] else None
    grad_weight = grad.t() @ flat if needs_input[1] else None
    return grad_x, grad_weight, None, None, None, None


class _FP8LinearFunction(torch.autograd.Function):
    """One projection's forward and backward on FP8 operands, keeping the BF16 operands and the scales only."""

    @staticmethod
    def forward(ctx, x, weight, state, fp8_backward, retain_weight_transpose=False, outlier_share=0.0):
        flat = x.reshape(-1, weight.shape[1])
        rows = flat.shape[0]
        padded = _padded_rows(rows) if fp8_backward else rows
        ctx.input_shape = x.shape
        ctx.state = state
        ctx.fp8_backward = False
        # A split call's FP8 operands are quantized without the exact channels, so a retained transpose would not be
        # the one the backward quantizes: it casts its own at the whole abs-maxes.
        ctx.retain_weight_transpose = retain_weight_transpose and ctx.needs_input_grad[0] and not outlier_share
        w8 = w8t = x8 = None
        # The shared cast is refused at install beside a split, so a split call never reads it.
        shared = None if outlier_share else state.shared_activation
        # An unaligned token count carries a zero tail through the GEMM: an output row is its own input row's, so the
        # tail changes no number and its rows are dropped below.
        shared_hit = shared is not None and shared.has_cast(x)
        operand = flat if padded == rows or shared_hit else F.pad(flat, (0, 0, 0, padded - rows))
        if not outlier_share:
            weight_amax = torch.empty((), dtype=torch.float32, device=weight.device)
            abs_max(weight, weight_amax)
            w8, w8t, sw = cast(weight, weight_amax, extended=ctx.retain_weight_transpose)
            activation = shared.cast(x, operand, save_amax=fp8_backward) if shared is not None else None
            if activation is None:
                input_amax = torch.empty_like(weight_amax) if fp8_backward else None
                x8, _x8t, sx = state.activation.cast(operand, extended=False, used_amax=input_amax)
            else:
                x8, sx, input_amax = activation
        try:
            if outlier_share:
                columns = state.split_columns
                if columns is not None and state.split_primed:
                    out, input_amax, weight_amax = _delayed_split_matmul(operand, weight, outlier_share, columns)
                else:
                    # The first call of a delayed split is the exact one, and measures what the second chooses from.
                    out, input_amax, weight_amax = _split_matmul(operand, weight, outlier_share, record=columns)
                    state.split_primed = columns is not None and not _capturing()
                sx, sw = dequantization_scale(input_amax), dequantization_scale(weight_amax)
            else:
                out = _scaled(x8, w8.t(), sx, sw)
        except RuntimeError as error:
            if not _unsupported(error):
                raise
            _log_decline("cuBLAS rejected the scaled matmul in the forward", (rows, weight.shape[1], weight.shape[0]))
            del x8, w8
            w8t = None
            out = flat @ weight.t()
        else:
            ctx.fp8_backward = fp8_backward
        if ctx.fp8_backward:
            # Any gradient operand a producer's backward offered for the PREVIOUS step must not survive into this
            # one: the slot is cleared here, so only an offer made after this forward, by the backward launch this
            # step's own graph runs before this backward, can be taken.
            ctx.state.gradient.pending_grad = None
            # The BF16 operands autograd already keeps, the abs-max each forward cast used, and the two scales. With
            # the weight transpose retained the backward reads that FP8 copy instead of casting the weight again.
            ctx.save_for_backward(x, weight, input_amax, w8t if ctx.retain_weight_transpose else weight_amax, sx, sw)
        else:
            ctx.save_for_backward(x, weight)
        return out[:rows].reshape(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad):
        needs = [ctx.needs_input_grad[0], ctx.needs_input_grad[1]]
        x, weight, *scales = ctx.saved_tensors
        flat = x.reshape(-1, weight.shape[1])
        grad = grad.reshape(-1, weight.shape[0])
        rows = grad.shape[0]
        padded = _padded_rows(rows)
        if not ctx.fp8_backward:
            # The forward GEMM itself was declined, so the BF16 operands are what it saved.
            return _bf16_grads(needs, ctx.input_shape, flat, weight, grad)[: len(ctx.needs_input_grad)]
        if grad.is_cuda and not _workspace_fits(
            grad,
            _backward_bytes(
                padded,
                weight.shape[1],
                weight.shape[0],
                dgrad=needs[0],
                wgrad=needs[1],
                copy_grad=not grad.is_contiguous(),
                retain_weight_transpose=ctx.retain_weight_transpose,
            ),
        ):
            logger.debug("FP8 backward workspace exceeds available memory. Using BF16 for this projection.")
            return _bf16_grads(needs, ctx.input_shape, flat, weight, grad)[: len(ctx.needs_input_grad)]

        input_amax, weight_amax_or_transpose, sx, sw = scales
        # A producer's backward launch may have cast this exact gradient in flight: the bf16 the edge carried is the
        # tensor this backward received, so its pair is the cast's own output at this scale, bit for bit. The pair
        # is taken before the workspace check and the advance happens only where the cast's would have, so every
        # decline branch leaves the scale where the stock cast chain leaves it.
        pair = ctx.state.gradient.take_grad_pair(rows, weight.shape[0])
        if padded != rows:
            # An emitted pair holds the real rows and the padded GEMMs need the tail, so this projection casts the bf16
            # gradient itself, which is where the stock chain leaves the scale.
            pair = None
        try:
            if pair is not None:
                g8, g8t, sg = pair
                ctx.state.gradient.advance_after_emit()
            else:
                cast_grad = grad.contiguous()
                if padded != rows:
                    # The gradient's rows are the dgrad's M and the wgrad's K, so the two GEMMs take the same zero tail
                    # and the tail adds nothing to a weight gradient that sums over them.
                    cast_grad = F.pad(cast_grad, (0, 0, 0, padded - rows))
                g8, g8t, sg = ctx.state.gradient.cast(cast_grad, extended=needs[1])
                del cast_grad
            # The transposes are the ones the forward's casts would have written, replayed at the amax they used, or
            # the FP8 copy the forward's own cast retained.
            grad_x = None
            if needs[0]:
                w8t = (
                    weight_amax_or_transpose
                    if ctx.retain_weight_transpose
                    else cast_transposed(weight, weight_amax_or_transpose)
                )
                grad_x = _scaled(g8, w8t.t(), sg, sw)
                del w8t
            del g8
            grad_weight = None
            if needs[1]:
                flat_padded = flat if padded == rows else F.pad(flat, (0, 0, 0, padded - rows))
                grad_weight = _scaled(g8t, cast_transposed(flat_padded, input_amax).t(), sg, sx)
                del flat_padded
        except RuntimeError as error:
            if not _unsupported(error):
                raise
            _log_decline("cuBLAS rejected a scaled matmul in the backward", (rows, weight.shape[1], weight.shape[0]))
            return _bf16_grads(needs, ctx.input_shape, flat, weight, grad)[: len(ctx.needs_input_grad)]
        grads = (
            (grad_x[:rows].reshape(ctx.input_shape) if grad_x is not None else None),
            grad_weight,
            None,
            None,
            None,
            None,
        )
        return grads[: len(ctx.needs_input_grad)]


def _dequantized_linear(operand: FP8Operand, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    """The bf16 linear on the operand dequantized back: the fallback when a projection declines the operand, at
    the precision of the E4M3 operand alone, since the bf16 activation it quantized never exists."""
    return _DequantizedOperandLinear.apply(operand.row, operand.grad_edge, operand.deq, weight, bias)


class _DequantizedOperandLinear(torch.autograd.Function):
    """The declined projection's forward and backward on an emitted operand.

    The forward dequantizes the row major copy and runs the bf16 linear. The input gradient returns through the
    producer's bf16 gradient edge, so a projection that declined the operand still hands the producer the same
    gradient the stock function's would have, and the producer's backward never sees a quantized gradient.
    """

    @staticmethod
    def forward(ctx, row8: torch.Tensor, grad_edge: torch.Tensor, deq: torch.Tensor, weight: torch.Tensor, bias):
        ctx.save_for_backward(row8, deq, weight)
        x = (row8.float() * deq).to(torch.bfloat16)
        return F.linear(x, weight, bias)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        row8, deq, weight = ctx.saved_tensors
        needs_edge, needs_weight = ctx.needs_input_grad[1], ctx.needs_input_grad[3]
        grad2 = grad.reshape(-1, grad.shape[-1])
        dx = (grad2 @ weight).reshape(row8.shape) if needs_edge else None
        grad_weight = None
        if needs_weight:
            x = (row8.float() * deq).to(torch.bfloat16)
            grad_weight = grad2.t() @ x.reshape(-1, x.shape[-1])
        return None, dx, None, grad_weight, None


class _FP8OperandLinearFunction(torch.autograd.Function):
    """One projection's forward and backward on an emitted operand.

    The forward GEMM reads the row major copy at the dequantization scale the producer launch wrote; the weight
    gradient reads the transposed copy the same launch left behind, at the same scale, so the backward never
    recasts anything. The input gradient returns through the producer's bf16 ``grad_edge``: an E4M3 tensor as the
    producer's graph output would have the engine cast this gradient to E4M3, which quantizes it, so the bf16 edge
    carries it instead and the E4M3 copy takes no gradient of its own.
    """

    @staticmethod
    def forward(ctx, row8, grad_edge, tr8, deq, weight, state, fp8_backward):
        ctx.state = state
        weight_amax = torch.empty((), dtype=torch.float32, device=weight.device)
        abs_max(weight, weight_amax)
        w8, _w8t, sw = cast(weight, weight_amax, extended=False)
        try:
            out = _scaled(row8, w8.t(), deq, sw)
        except RuntimeError as error:
            if not _unsupported(error):
                raise
            _log_decline(
                "cuBLAS rejected the scaled matmul on an emitted operand",
                (row8.shape[0], weight.shape[1], weight.shape[0]),
            )
            state.emit_failed = True
            del w8
            dq = (row8.float() * deq).to(torch.bfloat16)
            ctx.bf16 = True
            ctx.save_for_backward(dq, weight)
            return dq @ weight.t()
        ctx.bf16 = False
        ctx.save_for_backward(row8, weight, weight_amax, tr8, deq, sw)
        return out

    @staticmethod
    def backward(ctx, grad):
        needs_edge, needs_weight = ctx.needs_input_grad[1], ctx.needs_input_grad[4]
        grad2 = grad.reshape(-1, grad.shape[-1])
        if ctx.bf16:
            dq, weight = ctx.saved_tensors
            dx = (grad2 @ weight).reshape(dq.shape) if needs_edge else None
            grad_weight = grad2.t() @ dq if needs_weight else None
            return None, dx, None, None, grad_weight, None, None
        row8, weight, weight_amax, tr8, deq, sw = ctx.saved_tensors
        if grad2.is_cuda and not _workspace_fits(
            grad2,
            _backward_bytes(
                grad2.shape[0],
                weight.shape[1],
                weight.shape[0],
                dgrad=needs_edge,
                wgrad=needs_weight,
                copy_grad=not grad2.is_contiguous(),
            ),
        ):
            logger.debug("FP8 backward workspace exceeds available memory. Dequantizing for this projection.")
            dq = (row8.float() * deq).to(torch.bfloat16)
            dx = (grad2 @ weight).reshape(row8.shape) if needs_edge else None
            grad_weight = grad2.t() @ dq if needs_weight else None
            return None, dx, None, None, grad_weight, None, None
        try:
            g8, g8t, sg = ctx.state.gradient.cast(grad2.contiguous(), extended=needs_weight)
            dx = _scaled(g8, cast_transposed(weight, weight_amax).t(), sg, sw) if needs_edge else None
            del g8
            grad_weight = _scaled(g8t, tr8.t(), sg, deq) if needs_weight else None
        except RuntimeError as error:
            if not _unsupported(error):
                raise
            _log_decline("cuBLAS rejected a scaled matmul in the emitted operand's backward", tuple(row8.shape))
            dq = (row8.float() * deq).to(torch.bfloat16)
            dx = (grad2 @ weight).reshape(row8.shape) if needs_edge else None
            grad_weight = grad2.t() @ dq if needs_weight else None
        return None, dx, None, None, grad_weight, None, None


class FP8Linear(nn.Linear):
    """Retype an existing linear without replacing any parameters or adding checkpoint state."""

    fp8_backward: bool = False
    retain_weight_transpose: bool = False
    use_kv_cost: bool = False
    shared_activation: SharedActivationCast | None = None
    # The share of the contraction a call multiplies in BF16 instead of FP8, the channels that carry the most output;
    # zero keeps every channel in FP8.
    outlier_share: float = 0.0
    # Whether a split call after the first takes its channels and scales from the previous call's column abs-maxes.
    outlier_delayed: bool = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight
        if isinstance(x, FP8Operand):
            return self._operand_forward(x)
        if fp8_warmup():
            return F.linear(x, weight, self.bias)
        if self.bias is not None or not x.is_cuda or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
            return F.linear(x, weight, self.bias)
        flat = x.reshape(-1, weight.shape[1])
        rows, contraction = flat.shape
        cols = weight.shape[0]
        shared = self.shared_activation
        reuse_input_cast = shared is not None and shared.has_cast(x)
        retain = (
            self.fp8_backward
            and self.retain_weight_transpose
            and not self.outlier_share
            and torch.is_grad_enabled()
            and x.requires_grad
        )
        if not weight.is_contiguous() or not eligible(
            rows,
            contraction,
            cols,
            flat,
            fp8_backward=self.fp8_backward,
            retain_weight_transpose=retain,
            use_kv_cost=self.use_kv_cost,
            reuse_input_cast=reuse_input_cast,
            outlier_share=self.outlier_share,
            outlier_delayed=self.outlier_delayed,
            pad_rows=True,
        ):
            _declined("", rows, contraction, cols, flat, weight, self.fp8_backward, pad_rows=True)
            return F.linear(x, weight, self.bias)
        padded = _padded_rows(rows) if self.fp8_backward else rows
        if not _workspace_fits(
            flat,
            _forward_bytes(
                padded, contraction, cols, retain_weight_transpose=retain, outlier_share=self.outlier_share
            ),
        ):
            if not retain or not (
                _cost_wins(
                    rows,
                    contraction,
                    cols,
                    self.fp8_backward,
                    use_kv_cost=self.use_kv_cost,
                    reuse_input_cast=reuse_input_cast,
                    launches_paid=not _LAUNCH_FREE,
                )
                and _workspace_fits(flat, _forward_bytes(padded, contraction, cols))
            ):
                logger.debug("FP8 forward workspace exceeds available memory. Using BF16 for this projection.")
                return F.linear(x, weight, self.bias)
            retain = False
        state = self._scales(flat, shared)
        if state is None:
            return F.linear(x, weight, self.bias)
        return _FP8LinearFunction.apply(  # type: ignore[return-value]
            x, weight, state, self.fp8_backward, retain, self.outlier_share
        )

    def _operand_forward(self, operand: FP8Operand) -> torch.Tensor:
        """The forward on an emitted operand: the GEMM at the producer's scale, or the bf16 linear on the operand
        dequantized when this projection declines it (no FP8 backward, an ineligible shape, a refused GEMM)."""
        weight = self.weight
        row8 = operand.row
        rows, contraction = row8.shape
        if (
            fp8_warmup()
            or self.bias is not None
            or not self.fp8_backward
            or weight.dtype != torch.bfloat16
            or not weight.is_contiguous()
        ):
            return _dequantized_linear(operand, weight, self.bias)
        if not eligible(rows, contraction, weight.shape[0], row8, fp8_backward=True):
            _declined("an emitted operand: ", rows, contraction, weight.shape[0], row8, weight, True, pad_rows=False)
            return _dequantized_linear(operand, weight, self.bias)
        state = self._scales(row8)
        if state is None:
            return _dequantized_linear(operand, weight, self.bias)
        return _FP8OperandLinearFunction.apply(
            row8, operand.grad_edge, operand.transposed, operand.deq, weight, state, self.fp8_backward
        )

    def _scales(self, like: torch.Tensor, shared: SharedActivationCast | None = None) -> FP8State | None:
        """The projection's scaling state, created on its first eager call.

        ``None`` for a capture that would have to create it: the buffers would be tensors of the graph's pool, which the
        graph reuses across replays and outlives once it is released, so a projection whose first eligible call happens
        inside a capture runs BF16 for that step instead.
        """
        state = self.__dict__.get("_fp8_state")
        if state is None:
            if _capturing():
                return None
            state = FP8State(
                activation=_DelayedScale.like(like), gradient=_DelayedScale.like(like), shared_activation=shared
            )
            self.__dict__["_fp8_state"] = state
        if self.outlier_share and self.outlier_delayed and state.split_columns is None:
            # Allocated outside a capture, at the address every replay reads and writes.
            if _capturing():
                return None
            state.split_columns = torch.zeros((2, self.weight.shape[1]), dtype=torch.float32, device=like.device)
        return state

    @classmethod
    def convert_(
        cls,
        linear: nn.Linear,
        *,
        fp8_backward: bool,
        retain_weight_transpose: bool = False,
        use_kv_cost: bool = False,
        shared_activation: SharedActivationCast | None = None,
        outlier_share: float = 0.0,
        outlier_delayed: bool = False,
    ) -> None:
        if type(linear) is not nn.Linear or "forward" in vars(linear) or linear.bias is not None:
            raise TypeError("FP8 requires an unmodified bias free nn.Linear.")
        linear.__class__ = cls
        linear.fp8_backward = fp8_backward  # type: ignore[union-attr]
        linear.retain_weight_transpose = retain_weight_transpose  # type: ignore[union-attr]
        linear.use_kv_cost = use_kv_cost  # type: ignore[union-attr]
        linear.shared_activation = shared_activation  # type: ignore[union-attr]
        linear.outlier_share = outlier_share  # type: ignore[union-attr]
        linear.outlier_delayed = outlier_delayed  # type: ignore[union-attr]


def _weight_grad_cost_wins(rows: int, contraction: int, cols: int) -> bool:
    flops = 2 * rows * contraction * cols
    width_efficiency = min(contraction, cols, _FULL_RATE_WIDTH) / _FULL_RATE_WIDTH
    # For each of the two operands, a BF16 max pass and a BF16 read plus FP8 write.
    cast_bytes = 5 * rows * (contraction + cols)
    fp8_time = flops / (_FP8_FLOPS * width_efficiency) + cast_bytes / _CAST_BANDWIDTH + 10 * _LAUNCH_SECONDS
    return fp8_time <= (1 - _COST_MARGIN) * flops / _BF16_FLOPS


def _current_transpose(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    amax = torch.empty((), dtype=torch.float32, device=x.device)
    abs_max(x, amax)
    return cast_transposed(x, amax), amax.clamp_min(1e-30) / E4M3_MAX


class _FP8WeightGradFunction(torch.autograd.Function):
    """Use FP8 only for the weight gradient of a BF16 linear."""

    @staticmethod
    def forward(ctx, x, weight):
        ctx.save_for_backward(x, weight)
        return F.linear(x, weight)

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        cols, contraction = weight.shape
        flat = x.reshape(-1, contraction)
        grad = grad.reshape(-1, cols)
        grad_x = (grad @ weight).reshape_as(x) if ctx.needs_input_grad[0] else None
        if not ctx.needs_input_grad[1]:
            return grad_x, None
        copy_grad = not grad.is_contiguous()
        if grad.is_cuda and not _workspace_fits(
            grad, _backward_bytes(grad.shape[0], contraction, cols, dgrad=False, wgrad=True, copy_grad=copy_grad)
        ):
            logger.debug("FP8 weight gradient workspace exceeds available memory. Using BF16 for this projection.")
            return grad_x, grad.t() @ flat
        g8t, sg = _current_transpose(grad.contiguous())
        x8t, sx = _current_transpose(flat)
        try:
            grad_weight = _scaled(g8t, x8t.t(), sg, sx)
        except RuntimeError as error:
            if not _unsupported(error):
                raise
            _log_decline("cuBLAS rejected the weight gradient's scaled matmul", tuple(flat.shape))
            del g8t, x8t
            grad_weight = grad.t() @ flat
        return grad_x, grad_weight


class FP8WeightGradLinear(FP8Linear):
    """Keep logits and the input gradient in BF16 while quantizing the weight-gradient operands."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight
        if (
            fp8_warmup()
            or self.bias is not None
            or not weight.requires_grad
            or weight.dtype != torch.bfloat16
            or not x.is_cuda
        ):
            return F.linear(x, weight, self.bias)
        cols, contraction = weight.shape
        flat = x.reshape(-1, contraction)
        rows = flat.shape[0]
        if _supports_scaled_mm(rows, contraction, cols, flat, backward=True) and _weight_grad_cost_wins(
            rows, contraction, cols
        ):
            return _FP8WeightGradFunction.apply(x, weight)  # type: ignore[return-value]
        _declined("the tied head's weight gradient: ", rows, contraction, cols, flat, weight, True, pad_rows=False)
        return F.linear(x, weight, self.bias)
