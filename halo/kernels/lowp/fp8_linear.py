"""Tensor scaled E4M3FN GEMMs for the bias free BF16 decoder projections of one step, ``x @ W.T``, ``g @ W`` and
``g.T @ x``, each operand cast by a fused Triton kernel, and nothing FP8 held across the backward.

An activation scales by its previous call's abs-max, a weight by its own. The gate is a cost model over the sweep's
measured rates, and the workspace guards price a projection's scratch against free memory before it is allocated.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.kernels.lowp.fp8_cast import abs_max, cast, cast_transposed, fused_casts, scalar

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
# The saving a call has to clear by, above the sweep's 3 percent run to run spread.
_COST_MARGIN = 0.10
# torch._scaled_mm's operand alignment.
_ALIGNMENT = 16
# What a cuBLAS refusal of a scaled matmul says, against a real fault that must propagate.
_UNSUPPORTED_MARKERS = ("CUBLAS_STATUS_NOT_SUPPORTED", "not supported")
# Whether this run's steps replay a CUDA graph, so the cost gate does not charge a cast's CPU launches: see
# ``set_launch_free``. Off until a trainer that installs a step graph says otherwise.
_LAUNCH_FREE = False


def _unsupported(error: RuntimeError) -> bool:
    """Whether a scaled matmul failed for a shape cuBLAS declines rather than for a real fault."""
    text = str(error)
    return isinstance(error, NotImplementedError) or any(marker in text for marker in _UNSUPPORTED_MARKERS)


def _cost_wins(rows: int, contraction: int, cols: int, fp8_backward: bool, *, launches_paid: bool = True) -> bool:
    """Whether FP8 of this shape saves more than the casts and launches a step of it costs.

    The GEMM's own time is the operand count over a measured rate, FP8 discounted by how narrow the projection is. The
    cast traffic is what a step of this shape reads and writes: the weight once with its amax, the input once, and with
    a backward the gradient pair plus the transposed weight and input the two backward GEMMs need. ``launches_paid`` is
    false for a step a CUDA graph replays, where the cast kernels are dispatched once at capture and no CPU launch of
    them is part of the step's cost: the same shapes then qualify at a smaller batch.
    """
    weights = contraction * cols
    inputs = rows * contraction
    gradients = rows * cols
    flops = (6 if fp8_backward else 2) * rows * weights
    bf16_time = flops / _BF16_FLOPS
    width_efficiency = min(contraction, cols, _FULL_RATE_WIDTH) / _FULL_RATE_WIDTH
    fp8_time = flops / (_FP8_FLOPS * width_efficiency)
    # A cast reads BF16 and writes one FP8 layout, and the weight's amax reads it once more.
    if fp8_backward:
        cast_bytes = 8 * weights + 6 * inputs + 4 * gradients
        launches = 7
    else:
        cast_bytes = 5 * weights + 3 * inputs
        launches = 4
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


def _capturing() -> bool:
    """Whether the current stream is under a CUDA graph capture.

    Two of the decisions below cannot be asked again by the steps a graph replays, which run no Python: the switch that
    advances a delayed scale, and the two queries the workspace guard makes.
    """
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _workspace_fits(like: torch.Tensor, needed: int) -> bool:
    """Whether ``needed`` bytes of scratch fit free device memory plus what the allocator already holds and can reuse.

    Answered off the eager path only: a capture takes the eager steps' answer for its own, since a replay repeats the
    allocations the capture made and asks the allocator for nothing it has not already handed out.
    """
    if _capturing():
        return True
    device = like.device
    free, _total = torch.cuda.mem_get_info(device)
    cached = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    return needed <= free + cached


# What a step holds is one projection's own cast scratch and nothing across the backward: 0.53 GiB at 16384 tokens a
# micro batch and 1.98 GiB at 65536, against 4.48 GiB measured added at 4096x4 while the weight cache was held, and 17.22
# at the start. Nothing here grows with the number of micro batches, so no point of the sweep prices higher than another
# except through its own batch.
def _backward_bytes(rows: int, contraction: int, cols: int, *, dgrad: bool, wgrad: bool, copy_grad: bool) -> int:
    """The most a backward holds at once, in bytes: the gradient pair and one GEMM's operand casts.

    The dgrad cast is dropped before the wgrad cast is made, and the BF16 input and weight are the forward's own. A
    gradient that is not contiguous is copied first, which is the only buffer that lives across both casts.
    """
    gradient = rows * cols
    inputs = rows * contraction
    weights = contraction * cols
    dgrad_bytes = gradient + weights + 2 * inputs if dgrad else 0
    wgrad_bytes = gradient + inputs + 2 * weights if wgrad else 0
    return (2 * gradient if copy_grad else 0) + max(
        2 * gradient if wgrad else gradient,
        dgrad_bytes + (gradient if wgrad else 0),
        wgrad_bytes + (2 * inputs if dgrad else 0),
    )


def _forward_bytes(rows: int, contraction: int, cols: int) -> int:
    """What a forward holds at once, in bytes: the input's cast, the weight's, and the BF16 output the GEMM writes."""
    return rows * contraction + contraction * cols + 2 * rows * cols


def eligible(rows: int, contraction: int, cols: int, like: torch.Tensor, *, fp8_backward: bool = True) -> bool:
    """Whether this device and this shape take the FP8 GEMMs: the aliasing rules of the scaled matmul, the fused casts'
    own requirements, and the cost model's verdict."""
    return (
        rows > 0
        and min(contraction, cols) > 0
        and contraction % _ALIGNMENT == 0
        and cols % _ALIGNMENT == 0
        and (not fp8_backward or rows % _ALIGNMENT == 0)
        and fused_casts(like)
        and _cost_wins(rows, contraction, cols, fp8_backward, launches_paid=not _LAUNCH_FREE)
    )


def _scaled(a: torch.Tensor, b: torch.Tensor, scale_a: torch.Tensor, scale_b: torch.Tensor) -> torch.Tensor:
    """``a @ b`` in FP8 with tensor scales, fast accumulated.

    cuBLASLt takes only a row major first operand and a column major second one, so ``a`` is the contiguous FP8 tensor
    and ``b`` is a transposed view of one, which is why a cast can write either orientation alone.
    """
    return torch._scaled_mm(  # pyright: ignore[reportPrivateImportUsage]
        a, b, scale_a, scale_b, out_dtype=torch.bfloat16, use_fast_accum=True
    )


@dataclass
class _DelayedScale:
    """One tensor's delayed scaling: the abs-max its last cast measured, the pair its casts ping-pong, and whether a
    call has measured one yet."""

    amax: torch.Tensor
    next_amax: torch.Tensor
    primed: bool = False

    @classmethod
    def like(cls, tensor: torch.Tensor) -> _DelayedScale:
        return cls(amax=scalar(0.0, tensor), next_amax=scalar(0.0, tensor))

    def cast(
        self, x: torch.Tensor, *, extended: bool, used_amax: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Cast ``x`` at this tensor's delayed scale, carrying the abs-max it measures into the next call.

        ``used_amax`` takes the abs-max this call divided by, which a backward needs to replay the same operand.
        """
        if not self.primed:
            abs_max(x, self.amax)
            self.primed = True
        row, transposed, deq = cast(x, self.amax, carried=self.next_amax, extended=extended, used_amax=used_amax)
        if _capturing():
            # The launch just recorded reads ``amax`` and writes ``next_amax`` at the addresses every replay will use,
            # and the Python swap below runs for the capture and never again. The new measurement therefore has to reach
            # the buffer the next replay reads: one copy, placed after this launch and before that one in the graph.
            self.amax.copy_(self.next_amax)
        else:
            self.amax, self.next_amax = self.next_amax, self.amax
        return row, transposed, deq


@dataclass
class FP8State:
    """A projection's scaling state: one delayed scale for its activations and one for its gradients."""

    activation: _DelayedScale
    gradient: _DelayedScale


def _bf16_grads(
    needs_input: list[bool], ctx_shape: torch.Size, flat: torch.Tensor, weight: torch.Tensor, grad: torch.Tensor
) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None]:
    grad_x = (grad @ weight).reshape(ctx_shape) if needs_input[0] else None
    grad_weight = grad.t() @ flat if needs_input[1] else None
    return grad_x, grad_weight, None, None


class _FP8LinearFunction(torch.autograd.Function):
    """One projection's forward and backward on FP8 operands, keeping the BF16 operands and the scales only."""

    @staticmethod
    def forward(ctx, x, weight, state, fp8_backward):
        flat = x.reshape(-1, weight.shape[1])
        ctx.input_shape = x.shape
        ctx.state = state
        ctx.fp8_backward = False
        weight_amax = torch.empty((), dtype=torch.float32, device=weight.device)
        abs_max(weight, weight_amax)
        w8, _w8t, sw = cast(weight, weight_amax, extended=False)
        input_amax = torch.empty_like(weight_amax) if fp8_backward else None
        x8, _x8t, sx = state.activation.cast(flat, extended=False, used_amax=input_amax)
        try:
            out = _scaled(x8, w8.t(), sx, sw)
        except RuntimeError as error:
            if not _unsupported(error):
                raise
            logger.warning(
                "FP8 scaled matmul rejected for (%d, %d, %d). Using BF16 for this projection.",
                flat.shape[0],
                weight.shape[0],
                weight.shape[1],
            )
            del x8, w8
            out = flat @ weight.t()
        else:
            ctx.fp8_backward = fp8_backward
        if ctx.fp8_backward:
            # The BF16 operands autograd already keeps, the abs-max each forward cast used, and the two scales: the
            # transposed operands the backward GEMMs need are cast again from the first two.
            ctx.save_for_backward(x, weight, input_amax, weight_amax, sx, sw)
        else:
            ctx.save_for_backward(x, weight)
        return out.reshape(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad):
        needs = [ctx.needs_input_grad[0], ctx.needs_input_grad[1]]
        x, weight, *scales = ctx.saved_tensors
        flat = x.reshape(-1, weight.shape[1])
        grad = grad.reshape(-1, weight.shape[0])
        if not ctx.fp8_backward:
            # The forward GEMM itself was declined, so the BF16 operands are what it saved.
            return _bf16_grads(needs, ctx.input_shape, flat, weight, grad)
        if grad.is_cuda and not _workspace_fits(
            grad,
            _backward_bytes(
                grad.shape[0],
                weight.shape[1],
                weight.shape[0],
                dgrad=needs[0],
                wgrad=needs[1],
                copy_grad=not grad.is_contiguous(),
            ),
        ):
            logger.debug("FP8 backward workspace exceeds available memory. Using BF16 for this projection.")
            return _bf16_grads(needs, ctx.input_shape, flat, weight, grad)

        input_amax, weight_amax, sx, sw = scales
        try:
            g8, g8t, sg = ctx.state.gradient.cast(grad.contiguous(), extended=needs[1])
            # The transposes are the ones the forward's casts would have written, replayed at the amax they used.
            grad_x = _scaled(g8, cast_transposed(weight, weight_amax).t(), sg, sw) if needs[0] else None
            del g8
            grad_weight = _scaled(g8t, cast_transposed(flat, input_amax).t(), sg, sx) if needs[1] else None
        except RuntimeError as error:
            if not _unsupported(error):
                raise
            logger.warning("FP8 scaled matmul rejected in backward. Using BF16 for this projection.")
            return _bf16_grads(needs, ctx.input_shape, flat, weight, grad)
        return (grad_x.reshape(ctx.input_shape) if grad_x is not None else None), grad_weight, None, None


class FP8Linear(nn.Linear):
    """Retype an existing linear without replacing any parameters or adding checkpoint state."""

    fp8_backward: bool = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight
        if self.bias is not None or not x.is_cuda or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
            return F.linear(x, weight, self.bias)
        flat = x.reshape(-1, weight.shape[1])
        rows, contraction = flat.shape
        cols = weight.shape[0]
        if not weight.is_contiguous() or not eligible(rows, contraction, cols, flat, fp8_backward=self.fp8_backward):
            return F.linear(x, weight, self.bias)
        if not _workspace_fits(flat, _forward_bytes(rows, contraction, cols)):
            logger.debug("FP8 forward workspace exceeds available memory. Using BF16 for this projection.")
            return F.linear(x, weight, self.bias)
        state = self._scales(flat)
        if state is None:
            return F.linear(x, weight, self.bias)
        return _FP8LinearFunction.apply(x, weight, state, self.fp8_backward)  # type: ignore[return-value]

    def _scales(self, like: torch.Tensor) -> FP8State | None:
        """The projection's scaling state, created on its first eager call.

        ``None`` for a capture that would have to create it: the buffers would be tensors of the graph's pool, which the
        graph reuses across replays and outlives once it is released, so a projection whose first eligible call happens
        inside a capture runs BF16 for that step instead.
        """
        state = self.__dict__.get("_fp8_state")
        if state is None:
            if _capturing():
                return None
            state = FP8State(activation=_DelayedScale.like(like), gradient=_DelayedScale.like(like))
            self.__dict__["_fp8_state"] = state
        return state

    @classmethod
    def convert_(cls, linear: nn.Linear, *, fp8_backward: bool) -> None:
        if type(linear) is not nn.Linear or "forward" in vars(linear) or linear.bias is not None:
            raise TypeError("FP8 requires an unmodified bias free nn.Linear.")
        linear.__class__ = cls
        linear.fp8_backward = fp8_backward  # type: ignore[union-attr]
