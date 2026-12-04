"""Tensor scaled E4M3FN GEMMs for bias free BF16 decoder projections.

One learning step of a projection is three GEMMs, ``x @ W.T``, ``g @ W`` and ``g.T @ x``, and each one's operands are
cast once by a fused Triton kernel that writes the row major and the transposed FP8 copy in a single read
(:mod:`halo.kernels.lowp.fp8_cast`). An activation's scale is the abs-max of its previous call, the delayed scaling the
S4 sweep on one H200 timed at 1.79x BF16 on these shapes; a weight's is its own, measured once per optimizer step and
cached for every micro batch of that step.

The shape gate is the sweep's verdict, not a guess: from 4096 tokens and 2048 features in both orientations FP8 beat
BF16 on every Qwen3-4B projection, and the shapes that lost, the 1024 column kv pair at every M and everything under
4096 tokens, stay BF16. A device older than SM90, an unaligned shape, or a cuBLAS that rejects the scaled matmul falls
back to BF16 for the whole projection and logs it, so one config reruns on a B200 by declining.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.kernels.lowp.fp8_cast import abs_max, cast, fused_casts, scalar
from halo.kernels.lowp.quantization import WeightVersionCache

logger = logging.getLogger(__name__)

# The smallest GEMM the S4 shape sweep on one H200 won at, in both orientations: the 1024 column kv projections lose at
# every M, and every shape loses under 4096 tokens per step.
MIN_TOKENS = 4096
MIN_FEATURES = 2048
# torch._scaled_mm's operand alignment.
ALIGNMENT = 16
# What a cuBLAS refusal of a scaled matmul says, against a real fault that must propagate.
_UNSUPPORTED_MARKERS = ("CUBLAS_STATUS_NOT_SUPPORTED", "not supported")


def _unsupported(error: RuntimeError) -> bool:
    """Whether a scaled matmul failed for a shape cuBLAS declines rather than for a real fault."""
    text = str(error)
    return isinstance(error, NotImplementedError) or any(marker in text for marker in _UNSUPPORTED_MARKERS)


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


def _weight_operands(state: FP8State, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The weight in both FP8 orientations and its scale, quantized once per optimizer step.

    Keyed on ``_version``, as :func:`halo.kernels.lowp.quantization.cached_fake_quant` keys an expert's: the fused AdamW
    this row runs updates a parameter in place, which bumps it. A non-leaf weight, a master copy's cast, is quantized
    every call because its ``id`` churns at a constant version."""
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
    if weight.is_leaf:
        state.weight_cache.put(weight, fingerprint, (row, transposed, deq))
    return row, transposed, deq


def eligible(rows: int, contraction: int, cols: int, like: torch.Tensor) -> bool:
    """Whether a GEMM of this shape wins in FP8 on this device, by the S4 sweep and the operand alignment."""
    return (
        fused_casts(like)
        and rows >= MIN_TOKENS
        and min(contraction, cols) >= MIN_FEATURES
        and contraction % ALIGNMENT == 0
        and cols % ALIGNMENT == 0
    )


@dataclass
class FP8State:
    """A projection's scaling state: one delayed scale for its activations, one for its gradients, and its weight
    cache for the step."""

    activation: _DelayedScale
    gradient: _DelayedScale
    weight_cache: WeightVersionCache = field(default_factory=WeightVersionCache)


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
        w8, w8t, sw = _weight_operands(state, weight)
        x8, x8t, sx = state.activation.cast(flat, extended=fp8_backward)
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
        ctx.save_for_backward(flat, weight, x8t, w8t, sx, sw)
        return out.reshape(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad):
        flat, weight = ctx.saved_tensors[:2]
        grad = grad.reshape(-1, weight.shape[0])
        needs = [ctx.needs_input_grad[0], ctx.needs_input_grad[1]]
        if not ctx.fp8 or not ctx.fp8_backward:
            return _bf16_grads(needs, ctx.input_shape, flat, weight, grad)
        _, _, x8t, w8t, sx, sw = ctx.saved_tensors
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
