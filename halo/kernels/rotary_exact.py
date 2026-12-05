"""Gemma 4's rotary embedding, ``(x * cos) + (rotate_half(x) * sin)``, as one kernel a direction that equals the eager
chain bit for bit in bf16, forward and backward. Mechanism on ``_rotary_kernel``, the owning page is
``agent-docs/models/gemma4.md``."""

from __future__ import annotations

import functools
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from triton.runtime.interpreter import InterpretedFunction

SUPPORTED_DTYPE = torch.bfloat16
# A program's half head width, as ``tl.arange`` takes it: head dims past 2 * this fall back to the eager chain.
MAX_HALF_HEAD_DIM = 1024
# Heads one program rotates after reading its token's cos and sin once.
_MAX_HEADS_PER_PROGRAM = 8
# Elements a program should hold so a launch is not a thousand tiny programs: tokens times heads rarely reach it.
_MIN_PROGRAM_ELEMENTS = 4096


@triton.jit
def round_bf16(x):
    """``x`` as it stands after a round to nearest even into bf16, widened back to fp32. NaN passes through: the
    carry of the rounding add would otherwise turn a NaN with all its high mantissa bits set into a zero."""
    bits = x.to(tl.uint32, bitcast=True)
    rounded = ((bits + (0x7FFF + ((bits >> 16) & 1))) >> 16) << 16
    return tl.where(x != x, x, rounded.to(tl.float32, bitcast=True))


@triton.jit
def negate(x):
    """``-x`` with the sign of a zero flipped too. Triton's unary minus is ``0 - x``, which turns ``+0`` into ``+0``."""
    return x * -1.0


@triton.jit
def positive_zero(x):
    """``x`` with a negative zero turned into a positive one. Autograd adds each half's gradient to a zero plane of
    the full width, and ``-0 + 0`` is ``+0``, so the eager gradient never holds a negative zero."""
    return tl.where(x == 0.0, 0.0, x)


@triton.jit(
    do_not_specialize=[
        "num_heads",
        "seq_len",
        "stride_xb",
        "stride_xs",
        "stride_xh",
        "stride_ob",
        "stride_os",
        "stride_oh",
        "stride_cb",
        "stride_cs",
    ]
)
def _rotary_kernel(
    x_ptr,
    cos_ptr,
    sin_ptr,
    out_ptr,
    num_heads,
    seq_len,
    stride_xb,
    stride_xs,
    stride_xh,
    stride_ob,
    stride_os,
    stride_oh,
    stride_cb,
    stride_cs,
    HALF: tl.constexpr,
    BLOCK: tl.constexpr,
    HEADS_PER_PROGRAM: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    """One program takes a token and ``HEADS_PER_PROGRAM`` heads and reads the token's cos and sin once.

    A product of two bf16 values is exact in fp32, so rounding it once to bf16 is what eager's multiply does. Each
    product is rounded on the integer bits before the add, so the compiler has no multiply and add to contract into an
    FMA, and the add in fp32 plus one more rounding is eager's add. The rounding is on the bits, not a cast, because
    Triton's interpreter truncates a bf16 cast where hardware and torch round to nearest even. The backward is the
    eager autograd: dx1 = r(r(g1 c1) + r(g2 s2)) and dx2 = r(r(g2 c2) - r(g1 s1)), with no negative zero, since
    autograd adds each half's gradient to a zero plane of the full width. Only bf16 runs; the plan names the rest."""
    token = tl.program_id(0).to(tl.int64)
    first_head = tl.program_id(1).to(tl.int64) * HEADS_PER_PROGRAM
    batch = token // seq_len
    position = token % seq_len
    lane = tl.arange(0, BLOCK)
    keep = lane < HALF

    # cos and sin share one row per token, so the table reads happen once for all the program's heads.
    row = batch * stride_cb + position * stride_cs
    cos1 = tl.load(cos_ptr + row + lane, mask=keep, other=0.0).to(tl.float32)
    cos2 = tl.load(cos_ptr + row + HALF + lane, mask=keep, other=0.0).to(tl.float32)
    sin1 = tl.load(sin_ptr + row + lane, mask=keep, other=0.0).to(tl.float32)
    sin2 = tl.load(sin_ptr + row + HALF + lane, mask=keep, other=0.0).to(tl.float32)

    for i in range(HEADS_PER_PROGRAM):
        head = first_head + i
        live = keep & (head < num_heads)
        src = x_ptr + batch * stride_xb + position * stride_xs + head * stride_xh
        dst = out_ptr + batch * stride_ob + position * stride_os + head * stride_oh
        a = tl.load(src + lane, mask=live, other=0.0).to(tl.float32)
        b = tl.load(src + HALF + lane, mask=live, other=0.0).to(tl.float32)
        if BACKWARD:
            # a, b are the gradient's halves: dx1 = g1 c1 + g2 s2 and dx2 = g2 c2 - g1 s1.
            out1 = positive_zero(round_bf16(round_bf16(a * cos1) + round_bf16(b * sin2)))
            out2 = positive_zero(round_bf16(round_bf16(b * cos2) + negate(round_bf16(a * sin1))))
        else:
            # a, b are x's halves: o1 = x1 c1 + (-x2) s1 and o2 = x2 c2 + x1 s2, each product rounded before the add.
            out1 = round_bf16(round_bf16(a * cos1) + negate(round_bf16(b * sin1)))
            out2 = round_bf16(round_bf16(b * cos2) + round_bf16(a * sin2))
        tl.store(dst + lane, out1.to(tl.bfloat16), mask=live)
        tl.store(dst + HALF + lane, out2.to(tl.bfloat16), mask=live)


@dataclass(frozen=True)
class RotaryPlan:
    """What one call shape runs: the kernel with its launch constants, or the eager chain and why."""

    reason: str | None
    half: int = 0
    block: int = 0
    num_warps: int = 0
    heads_per_program: int = 0

    @property
    def fused(self) -> bool:
        return self.reason is None


@functools.cache
def rotary_plan(
    dtype: torch.dtype, tokens: int, heads: int, head_dim: int, cos_dtype: torch.dtype, sin_dtype: torch.dtype
) -> RotaryPlan:
    """The plan for ``tokens`` rows of ``heads`` heads of ``head_dim``. Launch constants never change a value, so the
    keyed choice is free to be tuned; the fallbacks are the shapes and dtypes the kernel was proven on only."""
    if dtype != SUPPORTED_DTYPE or cos_dtype != dtype or sin_dtype != dtype:
        return RotaryPlan(f"{dtype} with {cos_dtype} tables, where only bf16 is proven bit exact")
    if tokens <= 0 or heads <= 0 or head_dim <= 0:
        return RotaryPlan("an empty plane")
    if head_dim % 2 or head_dim // 2 > MAX_HALF_HEAD_DIM:
        return RotaryPlan(f"a head dim of {head_dim}, not even and at most {2 * MAX_HALF_HEAD_DIM}")
    half = head_dim // 2
    block = triton.next_power_of_2(half)
    per_program = max(1, min(heads, _MAX_HEADS_PER_PROGRAM, _MIN_PROGRAM_ELEMENTS // head_dim))
    num_warps = 2 if block <= 64 else 4 if block <= 256 else 8
    return RotaryPlan(None, half, block, num_warps, per_program)


def unfusable_reason(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int) -> str | None:
    """Why ``apply_rotary_pos_emb(x, cos, sin, unsqueeze_dim)`` cannot run on the kernel, or ``None``."""
    if unsqueeze_dim != 2:
        return f"unsqueeze_dim {unsqueeze_dim}, where the kernel reads [batch, seq, heads, dim]"
    if x.ndim != 4 or cos.ndim != 3 or sin.ndim != 3:
        return "planes that are not [batch, seq, heads, dim] and [batch, seq, dim]"
    if x.device.type != "cuda" and not _interpreting():
        return "a plane off CUDA"
    if cos.requires_grad or sin.requires_grad:
        return "tables that take a gradient"
    if x.stride(-1) != 1 or cos.stride(-1) != 1 or sin.stride(-1) != 1:
        return "a plane whose last dimension is strided"
    batch, seq, heads, head_dim = x.shape
    if cos.shape[0] not in (1, batch) or sin.shape[0] not in (1, batch) or cos.shape != sin.shape:
        return "tables that do not broadcast over the batch"
    if cos.shape[1] != seq or cos.shape[2] != head_dim:
        return "tables of another length or width than the plane"
    if x.stride(0) < 0 or x.stride(1) < 0 or x.stride(2) < 0:
        return "a plane with a negative stride"
    return rotary_plan(x.dtype, batch * seq, heads, head_dim, cos.dtype, sin.dtype).reason


def _interpreting() -> bool:
    return isinstance(_rotary_kernel, InterpretedFunction)


def _launch(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, backward: bool) -> torch.Tensor:
    # A gradient can arrive with the head dimension strided (a matmul attention's key gradient is the transpose of
    # k^T's), which the kernel does not index: it reads the plane dense.
    if x.stride(-1) != 1 or x.dtype != cos.dtype:
        x = x.to(cos.dtype).contiguous()
    batch, seq, heads, head_dim = x.shape
    plan = rotary_plan(x.dtype, batch * seq, heads, head_dim, cos.dtype, sin.dtype)
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    grid = (batch * seq, triton.cdiv(heads, plan.heads_per_program))
    _rotary_kernel[grid](
        x,
        cos,
        sin,
        out,
        heads,
        seq,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        0 if cos.shape[0] == 1 else cos.stride(0),
        cos.stride(1),
        HALF=plan.half,
        BLOCK=plan.block,
        HEADS_PER_PROGRAM=plan.heads_per_program,
        BACKWARD=backward,
        num_warps=plan.num_warps,
    )
    return out


class _Rotary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(cos, sin)
        return _launch(x, cos, sin, backward=False)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        cos, sin = ctx.saved_tensors
        return _launch(grad_output, cos, sin, backward=True), None, None


def rotary_exact(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """The rotary embedding of ``x`` ``[batch, seq, heads, dim]`` by ``cos`` and ``sin`` ``[batch or 1, seq, dim]``,
    bit equal to ``(x * cos.unsqueeze(2)) + (rotate_half(x) * sin.unsqueeze(2))``. The caller checks
    :func:`unfusable_reason` first."""
    return _Rotary.apply(x, cos, sin)
