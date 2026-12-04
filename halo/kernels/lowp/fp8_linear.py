"""Tensor scaled E4M3FN GEMMs for the bias free BF16 decoder projections of one step, ``x @ W.T``, ``g @ W`` and
``g.T @ x``, with fused Triton casts and optional retention of the transposed FP8 weight for backward.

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


def _unsupported(error: RuntimeError) -> bool:
    """Whether a scaled matmul failed for a shape cuBLAS declines rather than for a real fault."""
    text = str(error)
    return isinstance(error, NotImplementedError) or any(marker in text for marker in _UNSUPPORTED_MARKERS)


def _cost_wins(
    rows: int,
    contraction: int,
    cols: int,
    fp8_backward: bool,
    *,
    retain_weight_transpose: bool = False,
    use_kv_cost: bool = False,
    reuse_input_cast: bool = False,
) -> bool:
    """Whether FP8 of this shape saves more than the casts and launches a step of it costs.

    The GEMM's own time is the operand count over a measured rate, FP8 discounted by how narrow the projection is. The
    cast traffic is what a step of this shape reads and writes: the weight once with its amax, the input once, and with
    a backward the gradient pair plus the transposed weight and input the two backward GEMMs need.
    """
    weights = contraction * cols
    inputs = rows * contraction
    gradients = rows * cols
    flops = (6 if fp8_backward else 2) * rows * weights
    bf16_time = flops / _BF16_FLOPS
    rate, full_width = (_KV_FP8_FLOPS, _KV_RATE_WIDTH) if use_kv_cost else (_FP8_FLOPS, _FULL_RATE_WIDTH)
    width_efficiency = min(contraction, cols, full_width) / full_width
    fp8_time = flops / (rate * width_efficiency)
    # A cast reads BF16 and writes one FP8 layout, and the weight's amax reads it once more.
    if fp8_backward:
        cast_bytes = (6 if retain_weight_transpose else 8) * weights + 6 * inputs + 4 * gradients
        launches = 8 if retain_weight_transpose else 9
    else:
        cast_bytes = 5 * weights + 3 * inputs
        launches = 5
    if reuse_input_cast:
        cast_bytes -= 3 * inputs
        launches -= 2
    fp8_time += cast_bytes / _CAST_BANDWIDTH + launches * _LAUNCH_SECONDS
    return fp8_time <= bf16_time * (1 - _COST_MARGIN)


def _workspace_fits(like: torch.Tensor, needed: int) -> bool:
    """Whether ``needed`` bytes of scratch fit free device memory plus what the allocator already holds and can reuse."""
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


def _forward_bytes(rows: int, contraction: int, cols: int, *, retain_weight_transpose: bool = False) -> int:
    """What a forward holds at once, in bytes: the casts plus the BF16 output the GEMM writes."""
    return rows * contraction + (2 if retain_weight_transpose else 1) * contraction * cols + 2 * rows * cols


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
) -> bool:
    """Whether this device and this shape take the FP8 GEMMs: the aliasing rules of the scaled matmul, the fused casts'
    own requirements, and the cost model's verdict."""
    return _supports_scaled_mm(rows, contraction, cols, like, backward=fp8_backward) and _cost_wins(
        rows,
        contraction,
        cols,
        fp8_backward,
        retain_weight_transpose=retain_weight_transpose,
        use_kv_cost=use_kv_cost,
        reuse_input_cast=reuse_input_cast,
    )


def _supports_scaled_mm(rows: int, contraction: int, cols: int, like: torch.Tensor, *, backward: bool) -> bool:
    return (
        rows > 0
        and min(contraction, cols) > 0
        and contraction % _ALIGNMENT == 0
        and cols % _ALIGNMENT == 0
        and (not backward or rows % _ALIGNMENT == 0)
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
        self, x: torch.Tensor, *, extended: bool, used_amax: torch.Tensor | None = None, fixed_addresses: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Cast ``x`` at this tensor's delayed scale, carrying the abs-max it measures into the next call.

        ``used_amax`` takes the abs-max this call divided by, which a backward needs to replay the same operand.
        """
        if not self.primed:
            abs_max(x, self.amax)
            self.primed = True
        row, transposed, deq = cast(x, self.amax, carried=self.next_amax, extended=extended, used_amax=used_amax)
        if fixed_addresses:
            self.amax.copy_(self.next_amax)
        else:
            self.amax, self.next_amax = self.next_amax, self.amax
        return row, transposed, deq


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


def _bf16_grads(
    needs_input: list[bool], ctx_shape: torch.Size, flat: torch.Tensor, weight: torch.Tensor, grad: torch.Tensor
) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None, None]:
    grad_x = (grad @ weight).reshape(ctx_shape) if needs_input[0] else None
    grad_weight = grad.t() @ flat if needs_input[1] else None
    return grad_x, grad_weight, None, None, None


class _FP8LinearFunction(torch.autograd.Function):
    """One projection's forward and backward on FP8 operands, keeping the BF16 operands and the scales only."""

    @staticmethod
    def forward(ctx, x, weight, state, fp8_backward, retain_weight_transpose=False):
        flat = x.reshape(-1, weight.shape[1])
        ctx.input_shape = x.shape
        ctx.state = state
        ctx.fp8_backward = False
        weight_amax = torch.empty((), dtype=torch.float32, device=weight.device)
        abs_max(weight, weight_amax)
        ctx.retain_weight_transpose = retain_weight_transpose and ctx.needs_input_grad[0]
        w8, w8t, sw = cast(weight, weight_amax, extended=ctx.retain_weight_transpose)
        shared = state.shared_activation
        activation = shared.cast(x, flat, save_amax=fp8_backward) if shared is not None else None
        if activation is None:
            input_amax = torch.empty_like(weight_amax) if fp8_backward else None
            x8, _x8t, sx = state.activation.cast(flat, extended=False, used_amax=input_amax)
        else:
            x8, sx, input_amax = activation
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
            w8t = None
            out = flat @ weight.t()
        else:
            ctx.fp8_backward = fp8_backward
        if ctx.fp8_backward:
            ctx.save_for_backward(x, weight, input_amax, w8t if ctx.retain_weight_transpose else weight_amax, sx, sw)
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
            return _bf16_grads(needs, ctx.input_shape, flat, weight, grad)[: len(ctx.needs_input_grad)]
        if grad.is_cuda and not _workspace_fits(
            grad,
            _backward_bytes(
                grad.shape[0],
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
        try:
            g8, g8t, sg = ctx.state.gradient.cast(grad.contiguous(), extended=needs[1])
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
            grad_weight = _scaled(g8t, cast_transposed(flat, input_amax).t(), sg, sx) if needs[1] else None
        except RuntimeError as error:
            if not _unsupported(error):
                raise
            logger.warning("FP8 scaled matmul rejected in backward. Using BF16 for this projection.")
            return _bf16_grads(needs, ctx.input_shape, flat, weight, grad)[: len(ctx.needs_input_grad)]
        grads = (grad_x.reshape(ctx.input_shape) if grad_x is not None else None), grad_weight, None, None, None
        return grads[: len(ctx.needs_input_grad)]


class FP8Linear(nn.Linear):
    """Retype an existing linear without replacing any parameters or adding checkpoint state."""

    fp8_backward: bool = False
    retain_weight_transpose: bool = False
    use_kv_cost: bool = False
    shared_activation: SharedActivationCast | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight
        if self.bias is not None or not x.is_cuda or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
            return F.linear(x, weight, self.bias)
        flat = x.reshape(-1, weight.shape[1])
        rows, contraction = flat.shape
        cols = weight.shape[0]
        shared = self.shared_activation
        reuse_input_cast = shared is not None and shared.has_cast(x)
        retain = self.fp8_backward and self.retain_weight_transpose and torch.is_grad_enabled() and x.requires_grad
        if not weight.is_contiguous() or not eligible(
            rows,
            contraction,
            cols,
            flat,
            fp8_backward=self.fp8_backward,
            retain_weight_transpose=retain,
            use_kv_cost=self.use_kv_cost,
            reuse_input_cast=reuse_input_cast,
        ):
            return F.linear(x, weight, self.bias)
        if not _workspace_fits(flat, _forward_bytes(rows, contraction, cols, retain_weight_transpose=retain)):
            if not retain or not (
                _cost_wins(
                    rows,
                    contraction,
                    cols,
                    self.fp8_backward,
                    use_kv_cost=self.use_kv_cost,
                    reuse_input_cast=reuse_input_cast,
                )
                and _workspace_fits(flat, _forward_bytes(rows, contraction, cols))
            ):
                logger.debug("FP8 forward workspace exceeds available memory. Using BF16 for this projection.")
                return F.linear(x, weight, self.bias)
            retain = False
        state = self.__dict__.get("_fp8_state")
        if state is None:
            state = FP8State(
                activation=_DelayedScale.like(flat), gradient=_DelayedScale.like(flat), shared_activation=shared
            )
            self.__dict__["_fp8_state"] = state
        return _FP8LinearFunction.apply(x, weight, state, self.fp8_backward, retain)  # type: ignore[return-value]

    @classmethod
    def convert_(
        cls,
        linear: nn.Linear,
        *,
        fp8_backward: bool,
        retain_weight_transpose: bool = False,
        use_kv_cost: bool = False,
        shared_activation: SharedActivationCast | None = None,
    ) -> None:
        if type(linear) is not nn.Linear or "forward" in vars(linear) or linear.bias is not None:
            raise TypeError("FP8 requires an unmodified bias free nn.Linear.")
        linear.__class__ = cls
        linear.fp8_backward = fp8_backward  # type: ignore[union-attr]
        linear.retain_weight_transpose = retain_weight_transpose  # type: ignore[union-attr]
        linear.use_kv_cost = use_kv_cost  # type: ignore[union-attr]
        linear.shared_activation = shared_activation  # type: ignore[union-attr]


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
            logger.warning("FP8 scaled matmul rejected for the weight gradient. Using BF16 for this projection.")
            del g8t, x8t
            grad_weight = grad.t() @ flat
        return grad_x, grad_weight


class FP8WeightGradLinear(FP8Linear):
    """Keep logits and the input gradient in BF16 while quantizing the weight-gradient operands."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight
        if self.bias is not None or not weight.requires_grad or weight.dtype != torch.bfloat16 or not x.is_cuda:
            return F.linear(x, weight, self.bias)
        cols, contraction = weight.shape
        flat = x.reshape(-1, contraction)
        rows = flat.shape[0]
        if _supports_scaled_mm(rows, contraction, cols, flat, backward=True) and _weight_grad_cost_wins(
            rows, contraction, cols
        ):
            return _FP8WeightGradFunction.apply(x, weight)  # type: ignore[return-value]
        return F.linear(x, weight, self.bias)
