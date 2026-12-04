"""Fused GLU combines for MoE expert compute: one row-strided Triton kernel pair serves SiLU, tanh-GELU and the clamped
SwiGLU family. :meth:`GluCombine.packed` reads a fused ``[gate | up]`` projection in place and returns its gradient as
one buffer, so the expert path copies on neither side of the activation."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.env import env_flag
from halo.kernels.lowp.fp8_cast import cast as fp8_cast
from halo.kernels.lowp.fp8_linear import FP8Operand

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


# ``n_rows`` changes every step; specialized, each class of it (1, a multiple of 16, neither) would compile
# its own binary, an unseen one between an EP dispatch and its combine.
@triton.jit(do_not_specialize=["n_rows"])
def _glu_fwd_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    alpha,
    limit,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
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
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask).to(tl.float32)
        up = tl.load(up_ptr + row * stride_up + cols, mask=mask).to(tl.float32)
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
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask).to(tl.float32)
        up = tl.load(up_ptr + row * stride_up + cols, mask=mask).to(tl.float32)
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
        tl.store(dgate_ptr + row * stride_dgate + cols, dgate, mask=mask)
        tl.store(dup_ptr + row * stride_dup + cols, dup, mask=mask)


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


def _glu_forward(gate: torch.Tensor, up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
    n_rows, width = gate.shape
    out = torch.empty((n_rows, width), device=gate.device, dtype=gate.dtype)
    grid, tile = _glu_launch(n_rows, width)
    _glu_fwd_kernel[grid](gate, up, out, n_rows, width, gate.stride(0), up.stride(0), **_kernel_args(combine), **tile)
    return out


def _glu_backward(
    gate: torch.Tensor,
    up: torch.Tensor,
    grad_out: torch.Tensor,
    dgate: torch.Tensor,
    dup: torch.Tensor,
    combine: GluCombine,
) -> None:
    n_rows, width = gate.shape
    grid, tile = _glu_launch(n_rows, width)
    _glu_bwd_kernel[grid](
        gate,
        up,
        grad_out.contiguous().view(n_rows, width),
        dgate,
        dup,
        n_rows,
        width,
        gate.stride(0),
        up.stride(0),
        dgate.stride(0),
        dup.stride(0),
        **_kernel_args(combine),
        **tile,
    )


class _FusedGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
        shape = gate.shape
        gate2d, up2d = _as_rows(gate), _as_rows(up)
        ctx.save_for_backward(gate2d, up2d)
        ctx.combine, ctx.shape = combine, shape
        return _glu_forward(gate2d, up2d, combine).view(shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate, up = ctx.saved_tensors
        dgate, dup = (
            torch.empty_like(gate, memory_format=torch.contiguous_format),
            torch.empty_like(up, memory_format=torch.contiguous_format),
        )
        _glu_backward(gate, up, grad_out, dgate, dup, ctx.combine)
        return dgate.view(ctx.shape), dup.view(ctx.shape), None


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
        if gate.is_cuda and fused_glu_enabled():
            return _FusedGLU.apply(gate, up, self)
        return self._eager(gate, up)

    def packed(self, gate_up: torch.Tensor) -> torch.Tensor:
        if gate_up.is_cuda and fused_glu_enabled():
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


# ``@triton.jit`` bodies read no plain module global, only a constexpr: the same two constants
# ``fp8_cast._cast_kernel`` quantizes with, restated here so the epilogue's arithmetic is the cast's.
_E4M3 = tl.constexpr(448.0)
_AMAX_FLOOR = tl.constexpr(448.0 * 1.1754944e-38)


@triton.jit
def _swiglu_emit8_forward_kernel(
    gate_ptr,
    up_ptr,
    row8_ptr,
    tr8_ptr,
    amax_in_ptr,
    amax_out_ptr,
    deq_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    BLOCK_SIZE: tl.constexpr,
):
    """Liger's SwiGLU forward with the E4M3 epilogue: ``silu(f32(gate))`` rounds to bf16 before the bf16 multiply,
    exactly Liger's ``c_row``, and that bf16 value quantizes to the row major and transposed operands in the same
    launch, so the bf16 product the down projection would read and cast never lands in memory."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < width
    a_row = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0).to(tl.float32)
    b_row = tl.load(up_ptr + row * stride_up + cols, mask=mask, other=0)
    c_row = (a_row * tl.sigmoid(a_row)).to(b_row.dtype) * b_row
    c_f32 = c_row.to(tl.float32)
    amax = tl.maximum(tl.load(amax_in_ptr), 1e-30)
    c8 = tl.minimum(tl.maximum(c_f32 * (_E4M3 / amax), -_E4M3), _E4M3).to(tl.float8e4nv)
    tl.store(row8_ptr + row * width + cols, c8, mask=mask)
    tl.store(tr8_ptr + cols.to(tl.int64) * n_rows + row, c8, mask=mask)
    tl.atomic_max(amax_out_ptr, tl.maximum(tl.max(tl.abs(c_f32), axis=0), _AMAX_FLOOR))
    if row == 0:
        tl.store(deq_ptr, amax / _E4M3)


@triton.jit
def _swiglu_emit8_backward_kernel(
    dc_ptr,
    gate_ptr,
    up_ptr,
    dgate_ptr,
    dup_ptr,
    width,
    stride_gate,
    stride_up,
    stride_dgate,
    stride_dup,
    BLOCK_SIZE: tl.constexpr,
):
    """Liger's SwiGLU backward, its exact expression order: the gate gradient is
    ``dc * (silu_a * (1 - sig) + sig) * up``, the up gradient ``dc * silu_a``, the gradients rounded to bf16 the
    way Liger's in-place stores round them."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < width
    a_row = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0).to(tl.float32)
    b_row = tl.load(up_ptr + row * stride_up + cols, mask=mask, other=0).to(tl.float32)
    dc_row = tl.load(dc_ptr + row * width + cols, mask=mask, other=0).to(tl.float32)
    sig_a = tl.sigmoid(a_row)
    silu_a = a_row * sig_a
    da_row = dc_row * (silu_a * (1.0 - sig_a) + sig_a) * b_row
    db_row = dc_row * silu_a
    tl.store(dgate_ptr + row * stride_dgate + cols, da_row, mask=mask)
    tl.store(dup_ptr + row * stride_dup + cols, db_row, mask=mask)


def _swiglu_emit8_takes(gate: torch.Tensor, up: torch.Tensor) -> bool:
    """The SwiGLU emit kernel's gate: bf16 CUDA rows of one width the kernel blocks over, the layout Liger's
    own kernel indexes."""
    return (
        _FUSED_GLU_ENABLED
        and gate.is_cuda
        and gate.dtype == torch.bfloat16
        and up.dtype == gate.dtype
        and up.shape == gate.shape
        and gate.is_contiguous()
        and up.is_contiguous()
        and gate.dim() >= 1
        and gate.shape[-1] <= 65536
    )


class _SwiGLUEmit8(torch.autograd.Function):
    """SwiGLU whose activation output is emitted as E4M3 operands in flight. The forward is Liger's SwiGLU with
    the cast epilogue; the backward is Liger's, with the gradients rounded to bf16 the way its in-place stores
    round them. The gradient that arrives is the down projection's bf16 input gradient, returned through the
    producer's unwritten bf16 gradient edge, because an E4M3 graph output would have the engine quantize it."""

    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor, scale, row8, tr8, deq, proxy):
        needs_any = ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
        gate2d, up2d = gate.reshape(-1, gate.shape[-1]), up.reshape(-1, up.shape[-1])
        n_rows, width = gate2d.shape
        if _swiglu_emit8_takes(gate2d, up2d):
            scale.next_amax.zero_()
            block_size = triton.next_power_of_2(width)
            num_warps = 4
            if block_size >= 32768:
                num_warps = 32
            elif block_size >= 8192:
                num_warps = 16
            elif block_size >= 2048:
                num_warps = 8
            _swiglu_emit8_forward_kernel[(n_rows,)](
                gate2d,
                up2d,
                row8,
                tr8,
                scale.amax,
                scale.next_amax,
                deq,
                n_rows,
                width,
                gate2d.stride(0),
                up2d.stride(0),
                BLOCK_SIZE=block_size,
                num_warps=num_warps,
            )
        else:
            activation = torch.nn.functional.silu(gate2d.float()).to(up2d.dtype) * up2d
            _row, _tr, _deq = fp8_cast(activation, scale.amax, carried=scale.next_amax, extended=True)
            assert _tr is not None
            row8.copy_(_row.view(row8.shape))
            tr8.copy_(_tr.view(tr8.shape))
            deq.copy_(_deq)
        scale.advance_after_emit()
        if needs_any:
            ctx.save_for_backward(gate2d, up2d)
            ctx.shapes = (gate.shape, up.shape)
        # A detached alias of the cached buffer, so autograd attaches this Function's node to the edge.
        return proxy.detach()

    @staticmethod
    def backward(ctx, grad_proxy: torch.Tensor | None):
        gate, up = ctx.saved_tensors
        if grad_proxy is None:
            return None, None, None, None, None, None, None
        dgate = torch.empty_like(gate)
        dup = torch.empty_like(up)
        n_rows, width = gate.shape
        if gate.is_cuda and _FUSED_GLU_ENABLED:
            block_size = triton.next_power_of_2(width)
            num_warps = 4
            if block_size >= 32768:
                num_warps = 32
            elif block_size >= 8192:
                num_warps = 16
            elif block_size >= 2048:
                num_warps = 8
            _swiglu_emit8_backward_kernel[(n_rows,)](
                grad_proxy.reshape(n_rows, width),
                gate,
                up,
                dgate,
                dup,
                width,
                gate.stride(0),
                up.stride(0),
                dgate.stride(0),
                dup.stride(0),
                BLOCK_SIZE=block_size,
                num_warps=num_warps,
            )
        else:
            a_row = gate.float()
            sig_a = torch.sigmoid(a_row)
            silu_a = a_row * sig_a
            dc = grad_proxy.reshape(n_rows, width).float()
            dgate = (dc * (silu_a * (1.0 - sig_a) + sig_a) * up.float()).to(dgate.dtype)
            dup = (dc * silu_a).to(dup.dtype)
        return dgate.view(ctx.shapes[0]), dup.view(ctx.shapes[1]), None, None, None, None, None


def swiglu_emit8(gate: torch.Tensor, up: torch.Tensor, scale) -> FP8Operand | None:
    """The Liger SwiGLU emitting the activation's E4M3 operand through the down projection's delayed ``scale``.

    Returns the :class:`halo.kernels.lowp.fp8_linear.FP8Operand` the down projection takes in place of the bf16
    activation, or ``None`` when ``scale`` cannot emit this call (unprimed, no buffers, or inside a capture that
    has none): the caller runs the stock combine and the down projection casts the bf16.
    """
    rows = gate.numel() // gate.shape[-1]
    buffers = scale.begin_emit(rows, gate.shape[-1], gate)
    if buffers is None:
        return None
    row8, tr8, deq, proxy = buffers
    edge = _SwiGLUEmit8.apply(gate, up, scale, row8, tr8, deq, proxy)
    return FP8Operand(row8, tr8, deq, edge)
