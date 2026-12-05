"""The gpt-oss expert FFN on quack varlen GEMMs (Apache-2.0, Dao-AILab/quack 0.6.4, in the Hopper image): the forward
runs gate and up as one GEMM on the interleaved weight with the bias, clamp and GLU fused into its epilogue, the
backward plain varlen GEMMs around the Triton GLU backward. ``HALO_EP_QUACK_GEMM`` selects it per run: ``auto`` (the
default) runs it on Hopper where quack 0.6.4 imports and the staged warm-up passes on every rank, ``off`` never."""

from __future__ import annotations

import importlib.util
import logging
import os
import sys

import torch
from torch.autograd import Function

from halo.env import env_flag, env_str
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled, interleaved_glu_backward, interleaved_glu_forward
from halo.kernels.jit_cache import anchor_jit_cache_dir
from halo.kernels.moe_permute import expert_bias_grad

logger = logging.getLogger(__name__)

QUACK_GEMM_MODES = ("off", "hybrid", "auto")
DEFAULT_QUACK_GEMM = "auto"
ENV_QUACK_GEMM = "HALO_EP_QUACK_GEMM"
ENV_QUACK_RECOMPUTE = "HALO_EP_QUACK_RECOMPUTE"
# What the microbenchmark measured on H200 (2026-12-05); ``auto`` runs quack only inside it.
VALIDATED_QUACK_VERSION = "0.6.4"
VALIDATED_CAPABILITY_MAJOR = 9
# quack's TMA loads need every stride a multiple of 16 bytes: 8 bf16 elements.
_ALIGN_ELEMENTS = 8
# The constants ``swiglu_oai`` of the fused epilogue carries; any other combine is not this kernel.
_ALPHA, _LIMIT = 1.702, 7.0


def anchor_quack_cache_dir() -> None:
    """quack reads ``QUACK_CACHE_DIR`` once, as it is imported: point it at ``$HF_HOME/quack_cache`` (else the temp dir)
    unless the run exports it, so the kernels the first step compiles land in a writable node local directory outside
    the repo that every rank of the node shares under quack's file lock. A quack some other import brought in first
    has read the variable already, so its module constant is set too."""
    if importlib.util.find_spec("quack") is None:
        return
    anchor_jit_cache_dir("QUACK_CACHE_DIR", "quack_cache")
    cache_utils = sys.modules.get("quack.cache_utils")
    if cache_utils is not None and getattr(cache_utils, "CACHE_DIR", "") is None and os.environ.get("QUACK_CACHE_DIR"):
        cache_utils.CACHE_DIR = os.environ["QUACK_CACHE_DIR"]


anchor_quack_cache_dir()

try:  # optional dependency: the CPU tier and non-Hopper images run without it
    from quack.activation import swiglu_oai
    from quack.epilogue.frontend import gemm_epilogue
    from quack.epilogue.math import pack, unpack
    from quack.gemm_interface import gemm as _quack_gemm

    QUACK_IMPORT_ERROR: str | None = None
except Exception as exc:  # any import or ABI failure means the same: no quack
    QUACK_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"
    _quack_gemm = swiglu_oai = pack = unpack = None

    def gemm_epilogue(**_):
        return lambda fn: fn


# Module level, and the body as measured: quack mints and caches an epilogue by the identity of its function.
@gemm_epilogue(outputs=("postact",), mode="acc_pair")
def swiglu_oai_limit_bias_mod(acc, bias):
    """acc is [g0, u0, g1, u1, ...] per row, bias the interleaved per expert row vector; D keeps the preactivation."""
    v = acc + bias
    g, u = unpack(v)
    return {"D": pack(g, u), "postact": swiglu_oai(g, u, limit=7.0)}


def quack_gemm_mode() -> str:
    """``HALO_EP_QUACK_GEMM``: ``auto`` (default: quack on Hopper where it imports at the validated version and every rank
    warms it, else the default GEMMs), ``hybrid`` (quack wherever it imports, a failure is an ERROR) or ``off``. A
    misspelling raises: it would otherwise run the other path while the run believed it ran this one."""
    mode = env_str(ENV_QUACK_GEMM, DEFAULT_QUACK_GEMM).strip().lower()
    if mode not in QUACK_GEMM_MODES:
        raise ValueError(f"{ENV_QUACK_GEMM}={mode!r} is not one of {QUACK_GEMM_MODES}.")
    return mode


def quack_recompute_enabled() -> bool:
    """``HALO_EP_QUACK_RECOMPUTE`` (default on): where the expert activation recompute is on, the hybrid layer runs with
    it (:class:`_GateUpGluDownRecompute`). 0 keeps the c2 rule, the recompute takes the layer and quack stays off."""
    return env_flag(ENV_QUACK_RECOMPUTE, True)


def quack_version() -> str | None:
    try:
        import quack  # noqa: PLC0415 - optional dependency

        return getattr(quack, "__version__", "unknown")
    except Exception:
        return None


def hopper_reason(device: torch.device) -> str | None:
    """None on a Hopper CUDA device, else why ``auto`` does not apply: the kernels were measured on H200 only, so any
    other device keeps the default GEMMs and is no fault."""
    if device.type != "cuda":
        return f"device {device} is not CUDA"
    major, minor = torch.cuda.get_device_capability(device)
    if major != VALIDATED_CAPABILITY_MAJOR:
        return f"compute capability {major}.{minor} is not Hopper (validated: {VALIDATED_CAPABILITY_MAJOR}.x)"
    return None


def installation_reason() -> str | None:
    """None where quack imports at the validated version, else why not. On a Hopper device that is a fault of the
    image, which ``auto`` reports as an ERROR."""
    if QUACK_IMPORT_ERROR is not None:
        return f"quack is not importable ({QUACK_IMPORT_ERROR})"
    if (version := quack_version()) != VALIDATED_QUACK_VERSION:
        return f"quack {version} is not the validated {VALIDATED_QUACK_VERSION}"
    return None


def validated_environment(device: torch.device) -> str | None:
    """None where this run matches what was measured, else why not (``auto`` then keeps the current path)."""
    return hopper_reason(device) or installation_reason()


def unsupported_reason(
    *, hidden: int, width: int, dtype: torch.dtype, param_dtype: torch.dtype, combine: GluCombine
) -> str | None:
    """Why this layer's shapes, dtypes or GLU cannot take the quack path, or None."""
    if QUACK_IMPORT_ERROR is not None:
        return f"quack is not importable ({QUACK_IMPORT_ERROR})"
    if dtype != torch.bfloat16 or param_dtype != torch.bfloat16:
        return f"compute dtype {dtype} and parameter dtype {param_dtype} must both be bfloat16"
    if hidden % _ALIGN_ELEMENTS or width % _ALIGN_ELEMENTS:
        return f"hidden {hidden} and expert width {width} must be multiples of {_ALIGN_ELEMENTS}"
    if not fused_glu_enabled():
        return "HALO_FUSED_GLU=0 asks for the eager GLU, which the interleaved layout does not have"
    if (combine.alpha, combine.limit, combine.up_plus_one) != (_ALPHA, _LIMIT, True):
        return f"GLU constants alpha={combine.alpha}, limit={combine.limit} are not gpt-oss's ({_ALPHA}, {_LIMIT})"
    return None


# ---------------------------------------------------------------------------------------------------------------------
# Backend calls. Each is one quack launch; a test replaces them to run the layer logic without quack or a GPU.
# ---------------------------------------------------------------------------------------------------------------------


def varlen_m_gemm(a: torch.Tensor, b: torch.Tensor, cu: torch.Tensor, *, bias=None, tuned: bool = False):
    """``[rows, K]`` by ``[E, K, N]`` per expert group, ``cu`` the int32 group starts with the total appended."""
    return _quack_gemm(a, b, bias=bias, cu_seqlens_m=cu, tuned=tuned)


def varlen_k_gemm(a_t: torch.Tensor, b: torch.Tensor, cu: torch.Tensor, *, tuned: bool = False):
    """``a_t`` ``[K, rows]`` (a transposed view) by ``b`` ``[rows, N]`` per group to ``[E, K, N]``; an empty group is
    zero."""
    return _quack_gemm(a_t, b, cu_seqlens_k=cu, tuned=tuned)


def gate_up_epilogue(x, w_int, cu, bias_int, *, tuned: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """One varlen GEMM over the interleaved weight: the biased preactivation ``h`` and the clamped GLU ``y``."""
    rows, width = x.shape[0], w_int.shape[-1]
    if rows in (bias_int.shape[0], width):
        # quack 0.6.4 `_infer_kind` reads the [E, N] bias as a tile when rows == E and cannot tell row from column when
        # rows == N, and a varlen launch has no tile loads: the plain GEMM takes the bias explicitly, the Triton GLU follows.
        # Alternative (needs a device to verify): `ops={"bias": RowVecLoad("bias")}` on the epilogue pins the operand.
        h = varlen_m_gemm(x, w_int, cu, bias=bias_int, tuned=tuned)
        return h, interleaved_glu_forward(h, GluCombine.gptoss(_ALPHA, _LIMIT))
    h = torch.empty(rows, width, device=x.device, dtype=x.dtype)
    y = torch.empty(rows, width // 2, device=x.device, dtype=x.dtype)
    swiglu_oai_limit_bias_mod(x, w_int, None, out={"D": h, "postact": y}, cu_seqlens_m=cu, tuned=tuned, bias=bias_int)
    return h, y


# ---------------------------------------------------------------------------------------------------------------------


def group_starts(offs: torch.Tensor) -> torch.Tensor:
    """``[0, offs...]`` as the int32 ``cu_seqlens`` quack reads."""
    return torch.cat([offs.new_zeros(1), offs]).to(torch.int32)


def interleave_gate_up(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """``[..., M]`` twice to ``[..., 2M]`` as ``[g0, u0, g1, u1, ...]``, the order of the HF ``gate_up_proj``."""
    return torch.stack([gate, up], dim=-1).reshape(*gate.shape[:-1], 2 * gate.shape[-1])


def split_interleaved(packed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return packed[..., 0::2].contiguous(), packed[..., 1::2].contiguous()


class _GateUpGlu(Function):
    """``y = GLU(x @ [Wg|Wu] + [bg|bu])`` per expert group over the interleaved weight. ``fused_epilogue`` computes the
    GLU in the GEMM epilogue, else a plain GEMM with the bias and the Triton GLU. The backward is the Triton GLU
    backward and plain varlen GEMMs either way, so the saved tensors are ``x``, the preactivation and the weight."""

    @staticmethod
    def forward(ctx, x, wg, wu, bg, bu, cu, expert_ids, combine, fused_epilogue, tuned):
        w_int, b_int = interleave_gate_up(wg, wu), interleave_gate_up(bg, bu)
        if fused_epilogue:
            h, y = gate_up_epilogue(x, w_int, cu, b_int, tuned=tuned)
        else:
            h = varlen_m_gemm(x, w_int, cu, bias=b_int, tuned=tuned)
            y = interleaved_glu_forward(h, combine)
        ctx.save_for_backward(x, h, w_int, cu, expert_ids)
        ctx.combine, ctx.tuned = combine, tuned
        return y

    @staticmethod
    def backward(ctx, grad_y):
        x, h, w_int, cu, expert_ids = ctx.saved_tensors
        grad_x, grad_wg, grad_wu, grad_bg, grad_bu = _gate_up_backward(
            x, h, w_int, cu, expert_ids, grad_y, ctx.combine, ctx.tuned, ctx.needs_input_grad[:5]
        )
        return grad_x, grad_wg, grad_wu, grad_bg, grad_bu, None, None, None, None, None


def _gate_up_backward(x, h, w_int, cu, expert_ids, grad_y, combine, tuned, needs):
    """The Triton GLU backward over the saved preactivation ``h``, then plain varlen GEMMs and the bias gradient: the
    gradients of ``x``, ``Wg``, ``Wu``, ``bg``, ``bu`` (None where ``needs`` is false)."""
    grad_h = interleaved_glu_backward(h, grad_y.contiguous(), combine)
    grad_x = grad_w = grad_b = None
    if needs[0]:
        grad_x = varlen_m_gemm(grad_h, w_int.transpose(-2, -1), cu, tuned=tuned)
    if needs[1] or needs[2]:
        grad_w = split_interleaved(varlen_k_gemm(x.transpose(0, 1), grad_h, cu, tuned=tuned))
    if needs[3] or needs[4]:
        grad_b = split_interleaved(expert_bias_grad(grad_h, expert_ids, w_int.shape[0]))
    grad_wg, grad_wu = grad_w or (None, None)
    grad_bg, grad_bu = grad_b or (None, None)
    return grad_x, grad_wg, grad_wu, grad_bg, grad_bu


class _DownProj(Function):
    """``y @ Wd`` per expert group as a plain varlen GEMM, bitwise ``F.grouped_mm``'s result in the forward, the data
    gradient and the weight gradient (measured on H200). The bias stays with the caller."""

    @staticmethod
    def forward(ctx, y, wd, cu, tuned):
        ctx.save_for_backward(y, wd, cu)
        ctx.tuned = tuned
        return varlen_m_gemm(y, wd, cu, tuned=tuned)

    @staticmethod
    def backward(ctx, grad_out):
        y, wd, cu = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        grad_y = grad_wd = None
        if ctx.needs_input_grad[0]:
            grad_y = varlen_m_gemm(grad_out, wd.transpose(-2, -1), cu, tuned=ctx.tuned)
        if ctx.needs_input_grad[1]:
            grad_wd = varlen_k_gemm(y.transpose(0, 1), grad_out, cu, tuned=ctx.tuned)
        return grad_y, grad_wd, None, None


class _GateUpGluDownRecompute(Function):
    """The whole expert FFN ``(GLU(x @ [Wg|Wu] + [bg|bu])) @ Wd`` as one Function that never keeps the GLU output ``y``:
    the forward is :class:`_GateUpGlu` then the down GEMM, with ``y`` dropped once the down GEMM has read it. It saves
    ``x``, the preactivation ``h``, the interleaved weight and ``Wd``. The backward runs the Triton GLU forward over
    ``h`` again (stride 2, in place) for the down weight gradient ``dWd = y^T dY`` and then the same backward calls as
    the plain hybrid layer. Bit for bit that layer's gradients where ``y`` is the GLU of the saved ``h`` (the fused
    epilogue rounds ``y`` from the fp32 accumulator, the recompute from the rounded ``h``: the head's own order)."""

    @staticmethod
    def forward(ctx, x, wg, wu, bg, bu, wd, cu, expert_ids, combine, fused_epilogue, tuned):
        w_int, b_int = interleave_gate_up(wg, wu), interleave_gate_up(bg, bu)
        if fused_epilogue:
            h, y = gate_up_epilogue(x, w_int, cu, b_int, tuned=tuned)
        else:
            h = varlen_m_gemm(x, w_int, cu, bias=b_int, tuned=tuned)
            y = interleaved_glu_forward(h, combine)
        out = varlen_m_gemm(y, wd, cu, tuned=tuned)
        del y
        ctx.save_for_backward(x, h, w_int, wd, cu, expert_ids)
        ctx.combine, ctx.tuned = combine, tuned
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, h, w_int, wd, cu, expert_ids = ctx.saved_tensors
        needs = ctx.needs_input_grad
        grad_out = grad_out.contiguous()
        grad_wd = None
        if needs[5]:
            y = interleaved_glu_forward(h, ctx.combine)
            grad_wd = varlen_k_gemm(y.transpose(0, 1), grad_out, cu, tuned=ctx.tuned)
            del y
        grad_y = varlen_m_gemm(grad_out, wd.transpose(-2, -1), cu, tuned=ctx.tuned)
        grad_x, grad_wg, grad_wu, grad_bg, grad_bu = _gate_up_backward(
            x, h, w_int, cu, expert_ids, grad_y, ctx.combine, ctx.tuned, needs[:5]
        )
        return grad_x, grad_wg, grad_wu, grad_bg, grad_bu, grad_wd, None, None, None, None, None


def quack_expert_ffn(
    tokens: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    gate_bias: torch.Tensor,
    up_bias: torch.Tensor,
    offs: torch.Tensor,
    expert_ids: torch.Tensor,
    combine: GluCombine,
    *,
    fused_epilogue: bool = True,
    tuned: bool = False,
    recompute: bool = False,
) -> torch.Tensor:
    """The expert FFN without the down bias, over ``tokens`` sorted by expert (``offs`` their int32 group ends).
    ``recompute`` keeps the GLU output out of the saved set and recomputes it in backward."""
    cu = group_starts(offs)
    if recompute:
        args = (tokens, gate, up, gate_bias, up_bias, down, cu, expert_ids, combine, fused_epilogue, tuned)
        return _GateUpGluDownRecompute.apply(*args)
    y = _GateUpGlu.apply(tokens, gate, up, gate_bias, up_bias, cu, expert_ids, combine, fused_epilogue, tuned)
    return _DownProj.apply(y, down, cu, tuned)


def warm_quack_expert(
    device: torch.device,
    dtype: torch.dtype,
    hidden: int,
    width: int,
    experts: int,
    combine: GluCombine,
    *,
    recompute: bool = False,
) -> None:
    """Compile and load every kernel variant the layer launches: forward and backward at a one row and a 129 row group
    size, an uneven set with an empty group and a total that is no tile multiple. Zero operands, grad on. The compile
    key carries no row count (the churn probe of the bench): these cover every dispatch. ``recompute`` runs the
    recompute Function, which also launches the stride 2 Triton GLU forward in backward."""
    # The one row a group set has `experts` rows, the count `gate_up_epilogue` hands to the plain GEMM (see its guard).
    for sizes in ([1] * experts, [129] * experts, [3, 0, 131, 1][:experts] + [1] * max(0, experts - 4)):
        rows = sum(sizes)
        offs = torch.cumsum(torch.tensor(sizes, device=device, dtype=torch.int64), 0).to(torch.int32)
        eids = torch.repeat_interleave(torch.arange(experts, device=device), torch.tensor(sizes, device=device))
        leaves = [
            torch.zeros(shape, device=device, dtype=dtype, requires_grad=True)
            for shape in (
                (rows, hidden),
                (experts, hidden, width),
                (experts, hidden, width),
                (experts, width, hidden),
                (experts, width),
                (experts, width),
            )
        ]
        x, gate, up, down, gate_bias, up_bias = leaves
        out = quack_expert_ffn(x, gate, up, down, gate_bias, up_bias, offs, eids, combine, recompute=recompute)
        torch.autograd.grad(out.sum(), leaves)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
