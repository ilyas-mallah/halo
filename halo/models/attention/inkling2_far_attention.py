"""Far-key attention of Inkling 2's full layers: the keys a query reaches beyond the relative bias (``extent`` or more
positions back) carry no bias, so they run on a plain causal flash kernel, and the FlexAttention call that holds the
bias only sees the ``extent`` nearest keys. The two partial attentions are merged through their normalizers, with the
sink as one more term of the denominator, into the attention over every key."""

from __future__ import annotations

import functools
import importlib
import logging
from collections.abc import Callable
from typing import Any, NamedTuple

import torch
import torch.nn.functional as F

from halo.kernels.unfused_kernels import is_kernel_fused

logger = logging.getLogger(__name__)

# A row splits from this many extents of length: below, the second kernel's launches cost more than they save.
MIN_LENGTH_IN_EXTENTS = 3
_HOPPER = 9
# Set on a forward's ``position_ids``: True where every row counts up from 0 (the backbone's entry certifies it), so
# no layer reads the device for it.
ONE_DOCUMENT_ATTR = "_far_one_document"


class FarKernel(NamedTuple):
    """A causal attention kernel on ``[batch, length, heads, width]``. ``forward(q, k, v, scale)`` returns the output
    and the ``[batch, heads, length]`` log-sum-exp; ``backward(grad_out, q, k, v, out, lse, scale)`` returns the three
    gradients of the softmax whose output and normalizer it is handed, which need not be its own."""

    name: str
    supports: Callable[[torch.dtype, int], bool]
    forward: Callable[..., Any]
    backward: Callable[..., Any]


# ---- the kernels ---------------------------------------------------------------------------------------------------


def _flash_attn_3_kernel() -> FarKernel | None:
    """FlashAttention-3's low-level ops as a ``FarKernel``, None where the package is not installed."""
    try:
        fa3 = importlib.import_module("flash_attn_interface")
    except ImportError:
        return None

    def forward(q, k, v, scale):
        out, lse, *_ = fa3._flash_attn_forward(q, k, v, softmax_scale=scale, causal=True)
        return out, lse

    def backward(grad_out, q, k, v, out, lse, scale):
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        fa3._flash_attn_backward(
            grad_out, q, k, v, out, lse.contiguous(),
            dq=dq, dk=dk, dv=dv, softmax_scale=scale, is_causal=True, deterministic=False,
        )  # fmt: skip
        return dq, dk, dv

    def supports(dtype, head_dim):
        return dtype in (torch.bfloat16, torch.float16) and head_dim % 8 == 0 and 0 < head_dim <= 256

    return FarKernel("flash_attn_3", supports, forward, backward)


@functools.cache
def resolve_far_kernel(major: int) -> FarKernel | None:
    """The far kernel of a device by its compute capability major, None (said once) where there is none."""
    if major != _HOPPER:
        logger.info(f"Far-key attention is off on SM{major}0: its far keys run on FlexAttention with the near ones.")
        return None
    kernel = _flash_attn_3_kernel()
    if kernel is None:
        logger.warning(
            "Far-key attention is off on this Hopper device: flash_attn_interface (FlashAttention-3) cannot be "
            "imported, so the far keys run on FlexAttention."
        )
    return kernel


def warm_far_attention(
    kernel: FarKernel, heads: int, kv_heads: int, head_dim: int, dtype: torch.dtype, device: torch.device
) -> None:
    """Runs the kernel's forward and backward once at the call's shapes, so a step does not load it."""
    if not kernel.supports(dtype, head_dim):
        return
    q = torch.zeros(1, 256, heads, head_dim, dtype=dtype, device=device)
    k = v = torch.zeros(1, 256, kv_heads, head_dim, dtype=dtype, device=device)
    out, lse = kernel.forward(q, k, v, head_dim**-0.5)
    kernel.backward(out, q, k, v, out, lse, head_dim**-0.5)


# ---- the split condition -------------------------------------------------------------------------------------------


@functools.cache
def _say_once(message: str) -> None:
    logger.info(message)


def _skipped(reason: str) -> bool:
    _say_once(f"Far-key attention skipped a full layer: {reason}. It runs its whole triangle on FlexAttention.")
    return False


def _is_one_document(position_ids: torch.Tensor) -> bool:
    """Whether every row counts up from 0 without a restart. Read once per ``position_ids``, which the layers share."""
    known = getattr(position_ids, ONE_DOCUMENT_ATTR, None)
    if known is None:
        length = position_ids.shape[-1]
        known = bool((position_ids == torch.arange(length, device=position_ids.device)).all())
        setattr(position_ids, ONE_DOCUMENT_ATTR, known)
    return known


def far_split_plan(
    query: torch.Tensor,
    extent: int,
    *,
    sliding_window: int | None,
    padded: bool,
    position_ids: torch.Tensor,
    kernel: FarKernel | None,
) -> bool:
    """Whether a layer's attention splits into near and far keys: a full layer on a kernel that takes its precision,
    long enough to pay and with a far key to have, one document per row and no padding."""
    length = query.shape[2]
    if kernel is None or sliding_window is not None or not is_kernel_fused("far_attention"):
        return False
    if length <= extent or length < MIN_LENGTH_IN_EXTENTS * extent or not kernel.supports(query.dtype, query.shape[3]):
        return False
    if padded:
        return _skipped("the row carries a padding mask")
    if not _is_one_document(position_ids):
        return _skipped("the row packs several documents")
    return True


# ---- the merge -----------------------------------------------------------------------------------------------------


class _Merge(torch.autograd.Function):
    """The attention over every key from its near part and the far keys' flash call. Queries ``extent`` and later have
    far keys ``0 .. i - extent``: the far call is the causal triangle of ``query[extent:]`` over ``key[:-extent]``.

    With ``T = logsumexp(lse_near, lse_far, sink)`` the output is ``exp(lse_near - T) o_near + exp(lse_far - T) o_far``.
    The backward gives the near part ``exp(lse_near - T) g`` as its output gradient and
    ``exp(lse_near - T) (g . o_near - g . out)`` as its normalizer gradient, and the sink
    ``-exp(sink - T) g . out``; the far kernel is handed ``out`` and ``T``, which makes its backward the far keys' share
    of the gradient of the whole softmax."""

    @staticmethod
    def forward(ctx, near_out, near_lse, query, key, value, sinks, scale, extent, kernel):
        compute = torch.promote_types(query.dtype, torch.float32)
        far_q, far_k, far_v = (
            query.transpose(1, 2)[:, extent:],
            key.transpose(1, 2)[:, :-extent],
            value.transpose(1, 2)[:, :-extent],
        )
        far_out, far_lse = kernel.forward(far_q, far_k, far_v, scale)
        total = torch.logaddexp(near_lse.to(compute), sinks.squeeze(-1).to(compute))
        total[..., extent:] = torch.logaddexp(total[..., extent:], far_lse.to(compute))
        near_weight = torch.exp(near_lse.to(compute) - total)
        far_weight = torch.exp(far_lse.to(compute) - total[..., extent:])
        merged = near_out.transpose(1, 2).to(compute) * near_weight.transpose(1, 2).unsqueeze(-1)
        merged[:, extent:] += far_out.to(compute) * far_weight.transpose(1, 2).unsqueeze(-1)
        out = merged.to(query.dtype)
        ctx.save_for_backward(near_out, near_lse, query, key, value, sinks, out, total)
        ctx.scale, ctx.extent, ctx.kernel = scale, extent, kernel
        return out

    @staticmethod
    def backward(ctx, grad_out):
        near_out, near_lse, query, key, value, sinks, out, total = ctx.saved_tensors
        extent, compute = ctx.extent, total.dtype
        want_near_out, want_lse, want_q, want_k, want_v, want_sinks = ctx.needs_input_grad[:6]
        grad = grad_out.to(compute)
        near_weight = torch.exp(near_lse.to(compute) - total)
        along_out = torch.einsum("blhd,blhd->bhl", grad, out.to(compute))
        d_near_out = d_lse = d_sinks = d_query = d_key = d_value = None
        if want_near_out:
            d_near_out = (grad * near_weight.transpose(1, 2).unsqueeze(-1)).to(near_out.dtype).transpose(1, 2)
        if want_lse:
            along_near = torch.einsum("blhd,blhd->bhl", grad, near_out.transpose(1, 2).to(compute))
            d_lse = (near_weight * (along_near - along_out)).to(near_lse.dtype)
        if want_sinks:
            d_sinks = (-torch.exp(sinks.squeeze(-1).to(compute) - total) * along_out).unsqueeze(-1).to(sinks.dtype)
        if want_q or want_k or want_v:
            far_q, far_k, far_v = (
                query.transpose(1, 2)[:, extent:],
                key.transpose(1, 2)[:, :-extent],
                value.transpose(1, 2)[:, :-extent],
            )
            dq, dk, dv = ctx.kernel.backward(
                grad_out[:, extent:], far_q, far_k, far_v, out[:, extent:], total[..., extent:].contiguous(), ctx.scale
            )
            d_query = F.pad(dq, (0, 0, 0, 0, extent, 0)).transpose(1, 2) if want_q else None
            d_key = F.pad(dk, (0, 0, 0, 0, 0, extent)).transpose(1, 2) if want_k else None
            d_value = F.pad(dv, (0, 0, 0, 0, 0, extent)).transpose(1, 2) if want_v else None
        return d_near_out, d_lse, d_query, d_key, d_value, d_sinks, None, None, None


def merge_near_far(
    near_out: torch.Tensor,
    near_lse: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sinks: torch.Tensor,
    scale: float,
    extent: int,
    kernel: FarKernel,
) -> torch.Tensor:
    """The attention over every key, ``[batch, length, heads, width]``, from FlexAttention's output ``near_out``
    ``[batch, heads, length, width]`` and normalizer ``near_lse`` over the ``extent`` nearest keys (no sink), the
    layer's ``query`` ``[B, H, L, D]``, ``key`` and ``value`` ``[B, KV, L, D]``, and ``sinks`` ``[B, H, L, 1]``."""
    return _Merge.apply(near_out, near_lse, query, key, value, sinks, scale, extent, kernel)
