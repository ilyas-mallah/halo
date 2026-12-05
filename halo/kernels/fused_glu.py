"""Fused GLU combines for MoE expert compute: one row-strided Triton kernel pair serves SiLU, tanh-GELU and the clamped
SwiGLU family. :meth:`GluCombine.packed` reads a fused ``[gate | up]`` projection in place and returns its gradient as
one buffer, so the expert path copies on neither side of the activation."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.env import env_flag
from halo.kernels.grouped_mm import grouped_mm_grads
from halo.kernels.moe_permute import MoEExpertBiasGather, add_expert_bias, expert_bias_grad

logger = logging.getLogger(__name__)

# ``HALO_FUSED_GLU=0`` runs every combine eagerly on CUDA too, for a GPU where a GLU kernel fails to build.
_FUSED_GLU_ENABLED = env_flag("HALO_FUSED_GLU", True)

_SILU = 0
_GELU_TANH = 1
_CLAMPED_SILU = 2  # alpha-scaled SiLU with the clamps of the GptOss/DeepSeek-V4/Step-3.7 family

# torch's tanh-GELU, 0.5*x*(1 + tanh(sqrt(2/pi)*(x + k*x^3))); ``tl.constexpr`` because a ``@triton.jit``
# body reads only constexpr module globals.
_GELU_SQRT_2_OVER_PI = tl.constexpr(0.7978845608028654)
_GELU_TANH_COEFF = tl.constexpr(0.044715)

# Both saturating tails, both signs, zero and near-zero; it separates every registered ``ACT2FN`` activation.
_ACTIVATION_PROBE_INPUT = (-64.0, -8.0, -1.0, -0.5, -1e-3, 0.0, 1e-3, 0.5, 1.0, 8.0, 64.0)


def _computes_exactly(act_fn: object, reference_fn: Callable[[torch.Tensor], torch.Tensor], name: str) -> bool:
    """Bit for bit over the probe vector; behavioural, as ``ACT2FN["silu"]`` is neither ``nn.SiLU`` nor ``F.silu``.
    Callers latch the result at construction, so an activation whose parameters train away keeps the kernel."""
    if not callable(act_fn):
        return False
    try:
        probe = torch.tensor(_ACTIVATION_PROBE_INPUT, dtype=torch.float32, device="cpu")
        expected = reference_fn(probe)
        with torch.no_grad():
            out = act_fn(probe)
        return (
            isinstance(out, torch.Tensor)
            and out.shape == expected.shape
            and out.dtype == expected.dtype
            and torch.equal(out, expected)
        )
    except Exception:
        logger.warning(f"Activation {act_fn!r} could not be probed against {name}; treating it as non-{name}.")
        return False


def is_silu_activation(act_fn: object) -> bool:
    return _computes_exactly(act_fn, torch.nn.functional.silu, "F.silu")


def is_gelu_tanh_activation(act_fn: object) -> bool:
    """Exact (erf) GELU is a different function from the tanh-GELU the kernel hardcodes."""
    return _computes_exactly(act_fn, lambda x: torch.nn.functional.gelu(x, approximate="tanh"), "tanh-GELU")


def silu_mul_eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.silu(gate) * up


def gelu_tanh_mul_eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.gelu(gate, approximate="tanh") * up


def gptoss_glu_eager(gate: torch.Tensor, up: torch.Tensor, alpha: float, limit: float) -> torch.Tensor:
    gate = gate.clamp(max=limit)
    up = up.clamp(min=-limit, max=limit)
    return (up + 1) * (gate * torch.sigmoid(gate * alpha))


def clamped_silu_mul_eager(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    """DeepSeek-V4 and GLM-5 Next."""
    return torch.nn.functional.silu(gate.clamp(max=limit)) * up.clamp(min=-limit, max=limit)


def silu_then_clamp_mul_eager(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    """Step-3.7. Saturates at ``limit`` rather than ``silu(limit)``, and its gate gradient vanishes elsewhere."""
    return torch.nn.functional.silu(gate).clamp(max=limit) * up.clamp(min=-limit, max=limit)


def _glu_launch(n_rows: int, width: int) -> tuple[tuple[int, int], dict]:
    """Keyed on the width alone, so the EP layer's small-token warmup compiles the binary a full dispatch runs. Tuned
    on the Gemma 4 and Qwen/GLM expert widths."""
    block_m, rows = (1024, 4) if width <= 1024 else (512, 8)
    return (triton.cdiv(n_rows, rows), triton.cdiv(width, block_m)), {"BLOCK_M": block_m, "ROWS": rows}


@triton.jit
def _gelu_tanh_terms(gate):
    """tanh-GELU of ``gate``, and the tanh its derivative reuses."""
    tanh_inner = tanh(_GELU_SQRT_2_OVER_PI * (gate + _GELU_TANH_COEFF * gate * gate * gate))
    return 0.5 * gate * (1.0 + tanh_inner), tanh_inner


@triton.jit
def _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED: tl.constexpr, UP_PLUS_ONE: tl.constexpr):
    up_g = tl.minimum(tl.maximum(up, -limit), limit)
    if UP_PLUS_ONE:
        up_g = up_g + 1.0
    gate_a = gate if CLAMP_ACTIVATED else tl.minimum(gate, limit)
    s = tl.sigmoid(gate_a * alpha)
    glu = gate_a * s
    activated = tl.minimum(glu, limit) if CLAMP_ACTIVATED else glu
    return activated, up_g, gate_a, s, glu


@triton.jit
def _add_row_biases(gate, up, gate_bias_ptr, up_bias_ptr, expert_ids_ptr, row, n_rows, width, cols):
    """Both halves plus their row's expert bias, each sum rounded as the eager add before the activation is."""
    in_rows = row < n_rows
    expert = tl.load(expert_ids_ptr + row, mask=in_rows, other=0)
    mask = (cols < width) & in_rows
    gate = add_expert_bias(gate, gate_bias_ptr + expert * width, cols, mask)
    return gate, add_expert_bias(up, up_bias_ptr + expert * width, cols, mask)


# ``n_rows`` changes every step; specialized, each class of it (1, a multiple of 16, neither) would compile
# its own binary, an unseen one between an EP dispatch and its combine.
@triton.jit(do_not_specialize=["n_rows"])
def _glu_fwd_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    gate_bias_ptr,
    up_bias_ptr,
    expert_ids_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    alpha,
    limit,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    COL_STRIDE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    # int64, as rows * stride can exceed 2**31.
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        gate = tl.load(gate_ptr + row * stride_gate + cols * COL_STRIDE, mask=mask).to(tl.float32)
        up = tl.load(up_ptr + row * stride_up + cols * COL_STRIDE, mask=mask).to(tl.float32)
        if HAS_BIAS:
            gate, up = _add_row_biases(gate, up, gate_bias_ptr, up_bias_ptr, expert_ids_ptr, row, n_rows, width, cols)
        if ACTIVATION == 0:
            out = gate * tl.sigmoid(gate) * up
        elif ACTIVATION == 1:
            activated, _ = _gelu_tanh_terms(gate)
            out = activated * up
        else:
            activated, up_g, _, _, _ = _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE)
            out = activated * up_g
        tl.store(out_ptr + row * width + cols, out, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _glu_bwd_kernel(
    gate_ptr,
    up_ptr,
    dout_ptr,
    dgate_ptr,
    dup_ptr,
    gate_bias_ptr,
    up_bias_ptr,
    expert_ids_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    stride_dgate,
    stride_dup,
    alpha,
    limit,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    COL_STRIDE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        gate = tl.load(gate_ptr + row * stride_gate + cols * COL_STRIDE, mask=mask).to(tl.float32)
        up = tl.load(up_ptr + row * stride_up + cols * COL_STRIDE, mask=mask).to(tl.float32)
        if HAS_BIAS:
            gate, up = _add_row_biases(gate, up, gate_bias_ptr, up_bias_ptr, expert_ids_ptr, row, n_rows, width, cols)
        dout = tl.load(dout_ptr + row * width + cols, mask=mask).to(tl.float32)
        if ACTIVATION == 0:
            sigmoid = tl.sigmoid(gate)
            activated = gate * sigmoid
            dgate = dout * up * (sigmoid * (1.0 + gate * (1.0 - sigmoid)))
            dup = dout * activated
        elif ACTIVATION == 1:
            activated, tanh_inner = _gelu_tanh_terms(gate)
            inner_grad = _GELU_SQRT_2_OVER_PI * (1.0 + 3.0 * _GELU_TANH_COEFF * (gate * gate))
            activation_grad = 0.5 * (1.0 + tanh_inner) + 0.5 * gate * (1.0 - tanh_inner * tanh_inner) * inner_grad
            dgate = dout * up * activation_grad
            dup = dout * activated
        else:
            activated, up_g, gate_a, s, glu = _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE)
            dglu = s + gate_a * alpha * s * (1.0 - s)
            # As in torch, the bound itself is inside the clamp's pass-through interval.
            up_in = tl.where((up >= -limit) & (up <= limit), 1.0, 0.0)
            gate_in = tl.where(glu <= limit, 1.0, 0.0) if CLAMP_ACTIVATED else tl.where(gate <= limit, 1.0, 0.0)
            dgate = dout * up_g * dglu * gate_in
            dup = dout * activated * up_in
        tl.store(dgate_ptr + row * stride_dgate + cols * COL_STRIDE, dgate, mask=mask)
        tl.store(dup_ptr + row * stride_dup + cols * COL_STRIDE, dup, mask=mask)


def _as_rows(t: torch.Tensor) -> torch.Tensor:
    if t.stride(-1) != 1:
        t = t.contiguous()
    return t.reshape(-1, t.shape[-1])


def _kernel_args(combine: GluCombine) -> dict:
    return {
        "alpha": combine.alpha,
        "limit": combine.limit,
        "ACTIVATION": combine.activation,
        "CLAMP_ACTIVATED": combine.clamp_activated,
        "UP_PLUS_ONE": combine.up_plus_one,
    }


def _bias_args(gate: torch.Tensor, expert_bias: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
    """The kernels' three bias pointers; unread placeholders without a bias."""
    if not expert_bias:
        return gate, gate, gate
    gate_bias, up_bias, expert_ids = expert_bias
    for bias in (gate_bias, up_bias):
        if bias.dtype != gate.dtype or bias.shape[-1] != gate.shape[-1] or expert_ids.shape[0] != gate.shape[0]:
            raise ValueError(
                f"A folded GLU bias needs one bias row of the halves' dtype and width per row: halves "
                f"{tuple(gate.shape)} {gate.dtype}, bias {tuple(bias.shape)} {bias.dtype}, expert_ids "
                f"{tuple(expert_ids.shape)}. Add a bias of another dtype through MoEExpertBiasGather instead."
            )
    return gate_bias.contiguous(), up_bias.contiguous(), expert_ids.contiguous()


def _glu_forward(
    gate: torch.Tensor, up: torch.Tensor, combine: GluCombine, *expert_bias: torch.Tensor, col_stride: int = 1
) -> torch.Tensor:
    n_rows, width = gate.shape
    out = torch.empty((n_rows, width), device=gate.device, dtype=gate.dtype)
    if n_rows == 0:
        return out  # a rank that received no token; the launcher's own zero-grid skip is not relied on
    grid, tile = _glu_launch(n_rows, width)
    _glu_fwd_kernel[grid](
        gate,
        up,
        out,
        *_bias_args(gate, expert_bias),
        n_rows,
        width,
        gate.stride(0),
        up.stride(0),
        **_kernel_args(combine),
        HAS_BIAS=bool(expert_bias),
        COL_STRIDE=col_stride,
        **tile,
    )
    return out


def _glu_backward(
    gate: torch.Tensor,
    up: torch.Tensor,
    grad_out: torch.Tensor,
    dgate: torch.Tensor,
    dup: torch.Tensor,
    combine: GluCombine,
    *expert_bias: torch.Tensor,
    col_stride: int = 1,
) -> None:
    n_rows, width = gate.shape
    if n_rows == 0:
        return
    grid, tile = _glu_launch(n_rows, width)
    _glu_bwd_kernel[grid](
        gate,
        up,
        grad_out.contiguous().view(n_rows, width),
        dgate,
        dup,
        *_bias_args(gate, expert_bias),
        n_rows,
        width,
        gate.stride(0),
        up.stride(0),
        dgate.stride(0),
        dup.stride(0),
        **_kernel_args(combine),
        HAS_BIAS=bool(expert_bias),
        COL_STRIDE=col_stride,
        **tile,
    )


def interleaved_glu_forward(h: torch.Tensor, combine: GluCombine) -> torch.Tensor:
    """``[rows, 2M]`` interleaved ``[g0, u0, g1, u1, ...]`` to ``[rows, M]``, read in place (column stride 2)."""
    gate, up = h[:, 0::2], h[:, 1::2]
    if not (h.is_cuda and fused_glu_enabled()):
        return combine._eager(gate, up)
    if h.shape[0] == 0:
        return torch.empty(gate.shape, device=h.device, dtype=h.dtype)
    return _glu_forward(gate, up, combine, col_stride=2)


def interleaved_glu_backward(h: torch.Tensor, grad_out: torch.Tensor, combine: GluCombine) -> torch.Tensor:
    """The gradient of :func:`interleaved_glu_forward` as one interleaved ``[rows, 2M]`` buffer, the layout the
    interleaved weight's backward GEMMs read."""
    if not (h.is_cuda and fused_glu_enabled()):
        with torch.enable_grad():
            leaf = h.detach().requires_grad_(True)
            (grad,) = torch.autograd.grad(combine._eager(leaf[:, 0::2], leaf[:, 1::2]), leaf, grad_out)
        return grad
    grad = torch.empty_like(h, memory_format=torch.contiguous_format)
    if h.shape[0]:
        _glu_backward(h[:, 0::2], h[:, 1::2], grad_out, grad[:, 0::2], grad[:, 1::2], combine, col_stride=2)
    return grad


class _FusedGLU(torch.autograd.Function):
    """``expert_bias``, empty or ``(gate_bias, up_bias, expert_ids)`` over 2-D halves, adds each row's expert bias to
    both inside the kernels, bit for bit the eager sums, with neither broadcast nor sum materialized."""

    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor, combine: GluCombine, *expert_bias) -> torch.Tensor:
        shape = gate.shape
        gate2d, up2d = _as_rows(gate), _as_rows(up)
        ctx.save_for_backward(gate2d, up2d, *expert_bias)
        ctx.combine, ctx.shape = combine, shape
        return _glu_forward(gate2d, up2d, combine, *expert_bias).view(shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate, up, *expert_bias = ctx.saved_tensors
        dgate, dup = (
            torch.empty_like(gate, memory_format=torch.contiguous_format),
            torch.empty_like(up, memory_format=torch.contiguous_format),
        )
        _glu_backward(gate, up, grad_out, dgate, dup, ctx.combine, *expert_bias)
        grads = (dgate.view(ctx.shape), dup.view(ctx.shape), None)
        if not expert_bias:
            return grads
        gate_bias, up_bias, expert_ids = expert_bias
        gate_bias_grad = expert_bias_grad(dgate, expert_ids, gate_bias.shape[0]) if ctx.needs_input_grad[3] else None
        up_bias_grad = expert_bias_grad(dup, expert_ids, up_bias.shape[0]) if ctx.needs_input_grad[4] else None
        return *grads, gate_bias_grad, up_bias_grad, None


def _glu_kernels_apply(t: torch.Tensor) -> bool:
    """Whether the combine over ``t`` runs the Triton kernels, which :meth:`GluCombine.__call__` decides the same way."""
    return t.is_cuda and fused_glu_enabled()


def _glu_activate(
    gate: torch.Tensor, up: torch.Tensor, combine: GluCombine, expert_bias: tuple[torch.Tensor, ...]
) -> torch.Tensor:
    """``combine`` over 2-D halves with the folded ``expert_bias`` added, as the stock call picks it: the kernel pair
    (which adds the bias itself) or the eager combine over the gathered sums."""
    if _glu_kernels_apply(gate):
        return _glu_forward(gate, up, combine, *expert_bias)
    if expert_bias:
        gate_bias, up_bias, expert_ids = expert_bias
        gate, up = gate + gate_bias.index_select(0, expert_ids), up + up_bias.index_select(0, expert_ids)
    return combine._eager(gate, up)


class _FusedGLUGroupedMM(torch.autograd.Function):
    """``grouped_mm(combine(gate, up), weight, offs)``, the activation recomputed in backward instead of saved. Stock
    autograd keeps the combine's output for the down projection's weight gradient, one ``[rows, width]`` tensor per
    layer; this keeps only the halves the combine's own backward needs anyway, and runs the combine's forward again
    where the weight gradient reads it. The same kernel on the same bits, so the output and every gradient are
    bit for bit the stock pair of Functions'. ``expert_bias`` is as for :class:`_FusedGLU`."""

    @staticmethod
    def forward(ctx, gate, up, combine, weight, offs, *expert_bias):
        gate, up, offs = _as_rows(gate), _as_rows(up), offs.to(torch.int32)
        ctx.save_for_backward(gate, up, weight, offs, *expert_bias)
        ctx.combine = combine
        return F.grouped_mm(_glu_activate(gate, up, combine, expert_bias).to(weight.dtype), weight, offs=offs)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate, up, weight, offs, *expert_bias = ctx.saved_tensors
        needs_gate, needs_up, needs_weight = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[3]
        needs_bias = len(expert_bias) > 0 and (ctx.needs_input_grad[5] or ctx.needs_input_grad[6])
        needs_halves = needs_gate or needs_up or needs_bias
        if _glu_kernels_apply(gate):
            act = _glu_activate(gate, up, ctx.combine, tuple(expert_bias)).to(weight.dtype) if needs_weight else None
            grad_act, grad_weight = grouped_mm_grads(act, weight, grad_out, offs, needs_halves, needs_weight)
            del act
            grads = (None, None)
            if needs_halves:
                dgate, dup = (
                    torch.empty_like(gate, memory_format=torch.contiguous_format),
                    torch.empty_like(up, memory_format=torch.contiguous_format),
                )
                _glu_backward(gate, up, grad_act.to(gate.dtype), dgate, dup, ctx.combine, *expert_bias)
                grads = (dgate, dup)
            bias_grads = ()
            if expert_bias:
                gate_bias, up_bias, expert_ids = expert_bias
                bias_grads = (
                    expert_bias_grad(grads[0], expert_ids, gate_bias.shape[0]) if ctx.needs_input_grad[5] else None,
                    expert_bias_grad(grads[1], expert_ids, up_bias.shape[0]) if ctx.needs_input_grad[6] else None,
                    None,
                )
            return grads[0], grads[1], None, grad_weight, None, *bias_grads
        return _eager_backward(ctx, gate, up, weight, offs, expert_bias, grad_out, needs_weight, needs_halves)


def _eager_backward(ctx, gate, up, weight, offs, expert_bias, grad_out, needs_weight, needs_halves):
    """The stock eager graph rebuilt under autograd over detached halves: the combine, then the down projection's
    gradients, each by the op the stock path runs."""
    with torch.enable_grad():
        leaves = [t.detach().requires_grad_(ctx.needs_input_grad[i]) for i, t in enumerate((gate, up))]
        halves = list(leaves)
        bias_leaves = []
        if expert_bias:
            gate_bias, up_bias, expert_ids = expert_bias
            bias_leaves = [
                gate_bias.detach().requires_grad_(ctx.needs_input_grad[5]),
                up_bias.detach().requires_grad_(ctx.needs_input_grad[6]),
            ]
            halves = [
                halves[0] + MoEExpertBiasGather.apply(bias_leaves[0], expert_ids),
                halves[1] + MoEExpertBiasGather.apply(bias_leaves[1], expert_ids),
            ]
        act = ctx.combine._eager(*halves)
        act_in = act.detach().to(weight.dtype)
    grad_act, grad_weight = grouped_mm_grads(act_in, weight, grad_out, offs, needs_halves, needs_weight)
    grads = [None] * len(leaves + bias_leaves)
    wanted = [t for t in leaves + bias_leaves if t.requires_grad]
    if needs_halves and wanted:
        with torch.enable_grad():
            found = iter(torch.autograd.grad(act, wanted, grad_act.to(act.dtype), allow_unused=True))
        grads = [next(found) if t.requires_grad else None for t in leaves + bias_leaves]
    bias_grads = (*grads[2:], None) if expert_bias else ()
    return grads[0], grads[1], None, grad_weight, None, *bias_grads


class _FusedPackedGLU(torch.autograd.Function):
    """Over a ``[..., 2M]`` ``[gate | up]`` output, read in place with the gradient written as one buffer, so no
    ``.contiguous()`` copies of the halves and no ``cat`` behind ``chunk``."""

    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
        shape = gate_up.shape
        rows2d = _as_rows(gate_up)
        width = shape[-1] // 2
        ctx.save_for_backward(rows2d)
        ctx.combine, ctx.shape = combine, shape
        out = _glu_forward(rows2d[:, :width], rows2d[:, width:], combine)
        return out.view(*shape[:-1], width)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (rows2d,) = ctx.saved_tensors
        width = rows2d.shape[-1] // 2
        grad = torch.empty(rows2d.shape, device=rows2d.device, dtype=rows2d.dtype)
        _glu_backward(rows2d[:, :width], rows2d[:, width:], grad_out, grad[:, :width], grad[:, width:], ctx.combine)
        return grad.view(ctx.shape), None


def fused_glu_enabled() -> bool:
    return _FUSED_GLU_ENABLED


@dataclass(frozen=True)
class GluCombine:
    """``alpha`` and ``limit`` are runtime kernel arguments and the rest ``tl.constexpr``, so every layer with one
    combine shares one compilation."""

    activation: int
    alpha: float = 1.0
    limit: float = 0.0
    clamp_activated: bool = False
    up_plus_one: bool = False

    @classmethod
    def silu(cls) -> GluCombine:
        return cls(_SILU)

    @classmethod
    def gelu_tanh(cls) -> GluCombine:
        return cls(_GELU_TANH)

    @classmethod
    def clamped_silu(cls, limit: float, *, clamp_activated: bool = False) -> GluCombine:
        """The gate clamped before SiLU (DeepSeek-V4, GLM-5 Next) or, with ``clamp_activated``, after (Step-3.7)."""
        return cls(_CLAMPED_SILU, limit=float(limit), clamp_activated=clamp_activated)

    @classmethod
    def gptoss(cls, alpha: float, limit: float) -> GluCombine:
        return cls(_CLAMPED_SILU, alpha=float(alpha), limit=float(limit), up_plus_one=True)

    @property
    def name(self) -> str:
        if self.activation != _CLAMPED_SILU:
            return "silu" if self.activation == _SILU else "gelu_tanh"
        if self.up_plus_one:
            return "gptoss"
        return "silu_then_clamp" if self.clamp_activated else "clamped_silu"

    def __call__(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if _glu_kernels_apply(gate):
            return _FusedGLU.apply(gate, up, self)
        return self._eager(gate, up)

    def with_expert_bias(
        self,
        gate: torch.Tensor,
        up: torch.Tensor,
        gate_bias: torch.Tensor,
        up_bias: torch.Tensor,
        expert_ids: torch.Tensor,
    ) -> torch.Tensor:
        """``self(gate + gate_bias[expert_ids], up + up_bias[expert_ids])`` over 2-D halves, the fused kernels adding
        the biases where they run."""
        if _glu_kernels_apply(gate):
            return _FusedGLU.apply(gate, up, self, gate_bias, up_bias, expert_ids)
        return self(
            gate + MoEExpertBiasGather.apply(gate_bias, expert_ids),
            up + MoEExpertBiasGather.apply(up_bias, expert_ids),
        )

    def then_grouped_mm(
        self,
        gate: torch.Tensor,
        up: torch.Tensor,
        weight: torch.Tensor,
        offs: torch.Tensor,
        *expert_bias: torch.Tensor,
    ) -> torch.Tensor:
        """``grouped_mm(self(gate, up), weight, offs=offs)`` over 2-D halves, or with ``expert_bias`` the
        ``with_expert_bias`` activation, saving the halves and not the activation: it runs again in backward, bit
        for bit as the forward ran it."""
        return _FusedGLUGroupedMM.apply(gate, up, self, weight, offs, *expert_bias)

    def packed(self, gate_up: torch.Tensor) -> torch.Tensor:
        if _glu_kernels_apply(gate_up):
            return _FusedPackedGLU.apply(gate_up, self)
        return self._eager(*gate_up.chunk(2, dim=-1))

    def _eager(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if self.activation == _SILU:
            return silu_mul_eager(gate, up)
        if self.activation == _GELU_TANH:
            return gelu_tanh_mul_eager(gate, up)
        if self.up_plus_one:
            return gptoss_glu_eager(gate, up, self.alpha, self.limit)
        if self.clamp_activated:
            return silu_then_clamp_mul_eager(gate, up, self.limit)
        return clamped_silu_mul_eager(gate, up, self.limit)


def resolve_fused_glu_mul(act_fn: object) -> GluCombine | None:
    """The fused combine computing ``act_fn(gate) * up``, or None for the eager ``act_fn`` combine."""
    if is_silu_activation(act_fn):
        return GluCombine.silu()
    if is_gelu_tanh_activation(act_fn):
        return GluCombine.gelu_tanh()
    return None


def resolve_clamped_glu_mul(
    act_fn: object, limit: float, *, clamp_activated: bool
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Fused for a SiLU gate; any other activation runs the same clamps eagerly."""
    if is_silu_activation(act_fn):
        return GluCombine.clamped_silu(limit, clamp_activated=clamp_activated)

    def clamped_glu_mul_eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        activated = act_fn(gate).clamp(max=limit) if clamp_activated else act_fn(gate.clamp(max=limit))
        return activated * up.clamp(min=-limit, max=limit)

    return clamped_glu_mul_eager
