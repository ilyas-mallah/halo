"""Tensor scaled E4M3FN GEMMs for bias free BF16 decoder projections.

One learning step of a projection is three GEMMs, ``x @ W.T``, ``g @ W`` and ``g.T @ x``, and each one's operands are
cast once by a fused Triton kernel that writes the row major and the transposed FP8 copy in a single read
(:mod:`halo.kernels.lowp.fp8_cast`). An activation's scale is the abs-max of its previous call, the delayed scaling the
S4 sweep on one H200 timed at 1.79x BF16 on these shapes; a weight's is its own, measured once per optimizer step and
cached for every micro batch of that step.

The shape gate is the sweep's verdict, not a guess: FP8 beat BF16 on every Qwen3-4B projection that is wide in both
orientations, the 1024 column kv pair is where it did not, and the micro batch the sweep's own measured pipeline
speedups cross one by :data:`COST_MARGIN` is :data:`MIN_TOKENS`, a log linear fit through the three batches it timed. A
device older than SM90, an unaligned shape, or a cuBLAS that rejects the scaled matmul falls back to BF16 for the whole
projection and logs it, so one config reruns on a B200 by declining.

What a step holds is a memory budget, decided once an optimizer step against the card's free bytes: the two FP8 copies of
every eligible weight and the transposed copy of every eligible activation autograd keeps. A step whose estimate, plus
the growth the previous step showed above what is allocated now, plus the 8 GiB the kit's batch probe leaves free for the
base's own peak, does not fit, keeps the same FP8 arithmetic and casts its operands again instead of holding them: the
quantization of a tensor is the same either way, so the loss does not move and only the speed and the peak do.
"""

from __future__ import annotations

import logging
import math
import weakref
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.kernels.lowp.fp8_cast import abs_max, cast, fused_casts, scalar
from halo.kernels.lowp.quantization import E4M3_MAX, WeightVersionCache

logger = logging.getLogger(__name__)

# What the S4 shape sweep on one H200 measured, job : the pipeline speedup over BF16 of one
# projection's three GEMMs, with one weight cast charged a step, at the three micro batches it timed. Below the smallest
# of them the sweep has no measurement, so the fit says where the cast chain has eaten the GEMM's saving.
MEASURED_PIPELINE = ((1024, 1.15), (4096, 1.40), (16384, 1.58))
# The saving a call has to clear by, above the sweep's 3 percent run to run spread.
COST_MARGIN = 0.10
# The narrowest projection that wins: the kv pair is 1024 wide, where the sweep measured 0.85x at 1024 tokens and 1.11x
# at 4096 with the gradient cast left out of its pipeline, and the cast charged puts both inside the cost of converting.
MIN_FEATURES = 2048
# torch._scaled_mm's operand alignment.
ALIGNMENT = 16


def _crossover() -> float:
    """The micro batch at which the sweep's measured pipeline speedups cross ``1 + COST_MARGIN``.

    A log linear fit through :data:`MEASURED_PIPELINE`'s points, extrapolated below the smallest batch the sweep timed,
    which is where a cast chain proportional to the tokens stops paying for a GEMM's saving. The rule this replaces was a
    4096 token floor with no derivation behind it."""
    (first_m, first_ratio), (second_m, second_ratio) = MEASURED_PIPELINE[0], MEASURED_PIPELINE[1]
    slope = (second_ratio - first_ratio) / (math.log(second_m) - math.log(first_m))
    return math.exp(math.log(first_m) - ((first_ratio - 1 - COST_MARGIN) / slope))


# The smallest micro batch FP8 is measured to win above the margin at, in tokens: 776 from the fit, rounded up.
MIN_TOKENS = math.ceil(_crossover())
# The free bytes a step leaves for the base's own peak. The kit's batch probe sizes a `batch: max` point on the base and
# the head then runs that batch, and it leaves 7 to 8.5 GiB free there, so a head that takes more than that turns a point
# the base fits into one it does not, which the row verdict counts against the head.
HEADROOM_BYTES = 8 * 2**30
# What a cuBLAS refusal of a scaled matmul says, against a real fault that must propagate.
_UNSUPPORTED_MARKERS = ("CUBLAS_STATUS_NOT_SUPPORTED", "not supported")


def _unsupported(error: RuntimeError) -> bool:
    """Whether a scaled matmul failed for a shape cuBLAS declines rather than for a real fault."""
    text = str(error)
    return isinstance(error, NotImplementedError) or any(marker in text for marker in _UNSUPPORTED_MARKERS)


# Every retyped projection, so a step can price what holding its FP8 objects would cost without walking the model.
_CONVERTED: weakref.WeakSet = weakref.WeakSet()


def _step_estimate(tokens: int) -> int:
    """The bytes a step holds in FP8 objects if it holds them: two FP8 copies of every eligible weight.

    The transposed copy of an activation is not in the estimate because holding it is not worth its memory: it is one
    byte an element of every projection's input, 10 of the 16 GiB the A/B at 4096x4 added at 16384 tokens a micro batch,
    and re-casting it in backward from the BF16 input autograd already keeps costs a fused cast of a few milliseconds.
    """
    del tokens
    weights = 0
    for linear in list(_CONVERTED):
        cols, contraction = linear.weight.shape[0], linear.weight.shape[1]
        if min(contraction, cols) < MIN_FEATURES:
            continue
        weights += 2 * cols * contraction
    return weights


def _holds(tokens: int) -> bool:
    """Whether a step may hold its FP8 objects.

    The free bytes have to cover the estimate, the growth the last step showed (its high water mark over what is
    allocated now, which for a step whose peak lands at the end is that step's own growth) and :data:`HEADROOM_BYTES`.
    A step that declines is not a slower path through different arithmetic: every cast of a tensor is a pure function of
    that tensor and its scale, so the operands, the GEMMs and the loss are the ones the holding step would have."""
    if not torch.cuda.is_available():
        return False
    free, _total = torch.cuda.mem_get_info()
    growth = torch.cuda.max_memory_allocated() - torch.cuda.memory_allocated()
    if growth <= 0:
        # The first step of a run: nothing has peaked above what is allocated now, so the growth this step will ask for is
        # unknown and the budget has nothing to hold the estimate against. Decline it and let the second step decide on a
        # real measurement, which costs one step of a hundred at worst.
        return False
    return _step_estimate(tokens) + growth + HEADROOM_BYTES <= free


def _scaled(a: torch.Tensor, b: torch.Tensor, scale_a: torch.Tensor, scale_b: torch.Tensor) -> torch.Tensor:
    """``a @ b`` in FP8 with tensor scales, fast accumulated.

    cuBLASLt takes only a row major first operand and a column major second one, so ``a`` is the contiguous FP8 tensor
    and ``b`` is a transposed view of one, which is why each cast writes its tensor in both orientations.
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

    def cast(self, x: torch.Tensor, *, extended: bool) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Cast ``x`` at this tensor's delayed scale, carrying the abs-max it measures into the next call."""
        if not self.primed:
            abs_max(x, self.amax)
            self.primed = True
        quantized, transposed, deq = cast(x, self.amax, carried=self.next_amax, extended=extended)
        self.amax, self.next_amax = self.next_amax, self.amax
        return quantized, transposed, deq


def _weight_operands(
    state: FP8State, weight: torch.Tensor, hold: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The weight in both FP8 orientations and its scale, quantized once per optimizer step when the step holds them.

    Keyed on ``_version``, as :func:`halo.kernels.lowp.quantization.cached_fake_quant` keys an expert's: the fused AdamW
    this row runs updates a parameter in place, which bumps it. A non-leaf weight, a master copy's cast, is quantized
    every call because its ``id`` churns at a constant version. A step that does not hold its objects casts the weight
    again, and the caller drops the row major copy as soon as the fprop GEMM has taken it."""
    fingerprint = (weight._version, weight.device, weight.dtype, weight.shape)
    if weight.is_leaf:
        cached = state.weight_cache.get(weight, fingerprint)
        if cached is not None:
            row, transposed, deq = cached
            return row, transposed, deq
    amax = scalar(0.0, weight)
    abs_max(weight, amax)
    row, transposed, deq = cast(weight, amax, extended=True)
    if not isinstance(transposed, torch.Tensor):
        raise TypeError("A weight cast always writes the transposed operand the dgrad GEMM needs.")
    if weight.is_leaf and hold:
        state.weight_cache.put(weight, fingerprint, (row, transposed, deq))
    return row, transposed, deq


def eligible(rows: int, contraction: int, cols: int, like: torch.Tensor) -> bool:
    """Whether a GEMM of this shape wins in FP8 on this device: the sweep's crossover micro batch, its narrowest winning
    projection, and the operand alignment."""
    return (
        fused_casts(like)
        and rows >= MIN_TOKENS
        and min(contraction, cols) >= MIN_FEATURES
        and contraction % ALIGNMENT == 0
        and cols % ALIGNMENT == 0
    )


@dataclass
class FP8State:
    """A projection's scaling state: one delayed scale for its activations, one for its gradients, its weight cache for
    the step, and whether this step holds the objects at all."""

    activation: _DelayedScale
    gradient: _DelayedScale
    weight_cache: WeightVersionCache = field(default_factory=WeightVersionCache)
    hold: bool = False
    hold_version: int = -1

    def holds(self, weight: torch.Tensor, tokens: int) -> bool:
        """Whether this step holds its FP8 objects, asked once an optimizer step: the weight's ``_version`` bumps when
        the fused AdamW updates it, and every projection of a step sees the same answer."""
        if self.hold_version != weight._version:
            self.hold = _holds(tokens)
            self.hold_version = weight._version
        return self.hold


def _bf16_grads(
    needs_input: list[bool], ctx_shape: torch.Size, flat: torch.Tensor, weight: torch.Tensor, grad: torch.Tensor
) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None]:
    grad_x = (grad @ weight).reshape(ctx_shape) if needs_input[0] else None
    grad_weight = grad.t() @ flat if needs_input[1] else None
    return grad_x, grad_weight, None, None


class _FP8LinearFunction(torch.autograd.Function):
    """One projection's forward and backward on FP8 operands, with BF16 for a GEMM the device declines."""

    @staticmethod
    def forward(ctx, x, weight, state, fp8_backward):
        flat = x.reshape(-1, weight.shape[1])
        ctx.input_shape = x.shape
        ctx.fp8_backward = fp8_backward
        ctx.state = state
        ctx.fp8 = True
        hold = state.holds(weight, flat.shape[0])
        w8, w8t, sw = _weight_operands(state, weight, hold)
        # The transposed activation copy is cast again in backward from the BF16 input autograd already keeps, instead of
        # held for the step: one byte an element of every projection's input is the largest thing a holding step owns.
        x8, _x8t, sx = state.activation.cast(flat, extended=False)
        try:
            out = _scaled(x8, w8.t(), sx, sw)
        except RuntimeError as error:
            if not _unsupported(error):
                raise
            ctx.fp8 = False
            logger.warning(
                "FP8 scaled matmul rejected for (%d, %d, %d). Using BF16 for this projection.",
                flat.shape[0],
                weight.shape[0],
                weight.shape[1],
            )
            ctx.save_for_backward(flat, weight)
            return (flat @ weight.t()).reshape(*x.shape[:-1], weight.shape[0])
        del x8, w8
        # The BF16 input, which is the tensor the BF16 path saves too, plus the two FP8 operands a dgrad and a wgrad need.
        ctx.save_for_backward(x, weight, w8t, sx, sw)
        return out.reshape(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad):
        needs = [ctx.needs_input_grad[0], ctx.needs_input_grad[1]]
        if not ctx.fp8:
            # The forward GEMM itself was declined, so the BF16 operands are what it saved.
            flat, weight = ctx.saved_tensors
            return _bf16_grads(needs, ctx.input_shape, flat, weight, grad.reshape(-1, weight.shape[0]))
        x, weight, w8t, sx, sw = ctx.saved_tensors
        flat = x.reshape(-1, weight.shape[1])
        grad = grad.reshape(-1, weight.shape[0])
        if not ctx.fp8_backward:
            return _bf16_grads(needs, ctx.input_shape, flat, weight, grad)
        # Cast the transposed copy the wgrad needs at the scale the forward cast used: the same arithmetic on the same
        # input the forward saw, so the step's operands do not depend on whether it held anything.
        _, x8t, _ = cast(flat, sx * E4M3_MAX, extended=True)
        g8, g8t, sg = ctx.state.gradient.cast(grad, extended=True)
        try:
            # g @ W takes W column major, which is the transposed copy's own transpose; the same for x in g.T @ x.
            grad_x = _scaled(g8, w8t.t(), sg, sw) if needs[0] else None
            grad_weight = _scaled(g8t, x8t.t(), sg, sx) if needs[1] else None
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
        if not eligible(flat.shape[0], flat.shape[1], weight.shape[0], flat):
            return F.linear(x, weight, self.bias)
        state = self.__dict__.get("_fp8_state")
        if state is None:
            state = FP8State(activation=_DelayedScale.like(flat), gradient=_DelayedScale.like(flat))
            self.__dict__["_fp8_state"] = state
        return _FP8LinearFunction.apply(x, weight, state, self.fp8_backward)  # type: ignore[return-value]

    @classmethod
    def convert_(cls, linear: nn.Linear, *, fp8_backward: bool) -> None:
        if type(linear) is not nn.Linear or "forward" in vars(linear) or linear.bias is not None:
            raise TypeError("FP8 requires an unmodified bias free nn.Linear.")
        linear.__class__ = cls
        linear.fp8_backward = fp8_backward  # type: ignore[union-attr]
        _CONVERTED.add(linear)
