"""Far keys of Inkling 2's full attention layers, run on a plain causal flash kernel beside the FlexAttention call.

The far keys run on a plain causal flash kernel; the near keys stay on FlexAttention; ``_NearFarMerge`` joins them.
"""

from __future__ import annotations

import functools
import importlib
import logging
from collections.abc import Callable
from typing import NamedTuple

import torch

from halo.kernels.unfused_kernels import is_kernel_fused

logger = logging.getLogger(__name__)

# Set on the forward's ``position_ids`` like the block masks, so every layer and the checkpoint recompute of one forward
# read the row's documents once.
_SINGLE_DOCUMENT_ATTR = "_inkling2_far_attention_single_document"

# Where the far triangle starts to pay for the merge's extra passes and launches: three extents, where the far triangle
# holds more than half the full layer's key pairs. On an H200 one layer's forward and backward at two extents (2,048
# tokens) is 2 percent slower split than on FlexAttention alone and at three extents (3,072) 25 percent faster
# (`scripts/profiling/inkling2_far_attention_bench.py`).
MIN_LENGTH_IN_EXTENTS = 3

# FlashAttention-3 reads half precision and head widths that are a multiple of 8, up to 256.
_FA3_DTYPES = (torch.bfloat16, torch.float16)
_FA3_MAX_HEAD_DIM = 256


class FarKernel(NamedTuple):
    """A causal attention kernel and its backward, in the token-major layout flash kernels read.

    ``forward(query, key, value, scale)`` takes ``query`` ``[batch, length, heads, head_dim]`` and ``key``/``value``
    ``[batch, length, kv_heads, head_dim]`` (any strides with a unit last one), equal lengths, causal with query ``i``
    seeing keys ``0..i``. It returns the output ``[batch, length, heads, head_dim]`` and the natural-log normalizer of
    the scaled scores, fp32 ``[batch, heads, length]``.

    ``backward(grad_out, query, key, value, out, lse, scale)`` returns ``(dq, dk, dv)`` of the call's own inputs'
    shapes. ``out`` and ``lse`` may be another softmax's, which makes the gradients that softmax's.

    ``supports(dtype, head_dim)`` says whether the kernel takes a call of that precision and width."""

    name: str
    supports: Callable[[torch.dtype, int], bool]
    forward: Callable[..., tuple[torch.Tensor, torch.Tensor]]
    backward: Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]]


def _flash_attn_3_kernel() -> FarKernel | None:
    """FlashAttention-3 through the low-level ops of ``flash_attn_interface``, the module the Hopper image builds from
    ``Dockerfile``'s pinned source. None when it does not import or has no such ops."""
    try:
        interface = importlib.import_module("flash_attn_interface")
    except ImportError:
        return None
    forward_op = getattr(interface, "_flash_attn_forward", None)
    backward_op = getattr(interface, "_flash_attn_backward", None)
    if forward_op is None or backward_op is None:
        return None

    def forward(query, key, value, scale):
        out, lse, *_ = forward_op(query, key, value, softmax_scale=scale, causal=True)
        return out, lse

    def backward(grad_out, query, key, value, out, lse, scale):
        dq, dk, dv = torch.empty_like(query), torch.empty_like(key), torch.empty_like(value)
        deterministic = torch.are_deterministic_algorithms_enabled()
        backward_op(
            grad_out, query, key, value, out, lse, dq=dq, dk=dk, dv=dv, softmax_scale=scale, is_causal=True,
            deterministic=deterministic,
        )  # fmt: skip
        return dq, dk, dv

    def supports(dtype, head_dim):
        return dtype in _FA3_DTYPES and head_dim % 8 == 0 and head_dim <= _FA3_MAX_HEAD_DIM

    return FarKernel("flash_attn_3", supports, forward, backward)


@functools.cache
def resolve_far_kernel(compute_capability_major: int) -> FarKernel | None:
    """The far kernel of a device, once per capability: FlashAttention-3 on Hopper (SM90). Every other device has none,
    and a Hopper image without it says so, because that run loses most of the long points' gain."""
    if compute_capability_major != 9:
        logger.info(
            f"Far-key attention is off on SM{compute_capability_major}0: its kernel is FlashAttention-3, which only "
            "Hopper builds. Full layers run their whole triangle on FlexAttention."
        )
        return None
    kernel = _flash_attn_3_kernel()
    if kernel is None:
        logger.warning(
            "Far-key attention is off on this Hopper device: `flash_attn_interface` is missing or has no "
            "`_flash_attn_forward`/`_flash_attn_backward`. Full layers run their whole triangle on FlexAttention, which "
            "is correct and several times slower on the far keys of long rows."
        )
    return kernel


@functools.cache
def _say_once(reason: str) -> None:
    logger.info(f"Far-key attention skipped a full layer: {reason}. It runs its whole triangle on FlexAttention.")


def _is_single_document(position_ids: torch.Tensor, length: int) -> bool:
    """Whether no row of ``position_ids`` restarts at 0 after its first token. One host sync per forward, cached."""
    cache = getattr(position_ids, _SINGLE_DOCUMENT_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _SINGLE_DOCUMENT_ATTR, cache)
    if length not in cache:
        cache[length] = bool((position_ids[:, 1:length] != 0).all().item())
    return cache[length]


def far_split_plan(
    query: torch.Tensor,
    position_bias_extent: int,
    *,
    sliding_window: int | None,
    padded: bool,
    position_ids: torch.Tensor,
    kernel: FarKernel | None,
) -> bool:
    """Whether this call splits its far keys off the FlexAttention call: a full layer (no window) over one unpadded
    document per row, long enough, on a device with a far kernel, in half precision."""
    length = query.shape[2]
    if kernel is None or sliding_window is not None or not is_kernel_fused("far_attention"):
        return False
    if length <= position_bias_extent or length < MIN_LENGTH_IN_EXTENTS * position_bias_extent:
        return False
    if not kernel.supports(query.dtype, query.shape[-1]):
        _say_once(f"{query.dtype} with head width {query.shape[-1]} is outside {kernel.name}'s range")
        return False
    if padded:
        _say_once("the batch carries a padding mask")
        return False
    if not _is_single_document(position_ids, length):
        _say_once("the row packs several documents")
        return False
    return True


class _NearFarMerge(torch.autograd.Function):
    """A full layer's relative logits reach ``rel_extent`` keys back and are zero past it. Every key at a distance of
    ``rel_extent`` or more therefore scores ``scale * q.k`` with no bias, which a causal flash kernel computes with
    no ``score_mod`` and no captured tensor. The layer splits in two:

    * the **near** keys (distance below ``rel_extent``) stay on the FlexAttention call, whose block mask now carries
      the window the sliding layers already use, and which returns its output and its softmax normalizer;
    * the **far** keys form one causal triangle after a shift of ``rel_extent``: query ``i`` of ``q[rel_extent:]``
      sees keys ``j <= i`` of ``k[:-rel_extent]``, which is key ``j`` at distance ``rel_extent + i - j`` of the
      original query.

    The two parts and the sink (one extra logit per query, value zero) meet in three normalizers. With ``near`` and
    ``far`` the log-sum-exps of the two parts and ``z`` the sink logit, ``total = logaddexp(near, far, z)`` and the
    output is ``exp(near - total) * near_out + exp(far - total) * far_out``; the sink takes the rest.

    The backward needs no output of the far part. A flash backward computes ``P = exp(S - lse)`` and
    ``D = rowsum(dO * O)``, so handed the merged output and the merged normalizer it produces the gradients of the far
    scores under the softmax of all three groups, exactly. The near part gets ``exp(near - total) * dO`` and the normalizer
    gradient ``exp(near - total) * (dO.near_out - D)``; the sink logit gets ``-exp(z - total) * D``.

    Only rows that are one document with no padding take this path (`far_split_plan`): a packed row would need a
    varlen kernel per document. Anything else keeps the whole triangle on FlexAttention, and says so once.

    ``near_out``/``near_lse`` from FlexAttention over the near keys, ``query``/``key``/``value`` ``[batch, heads,
    length, head_dim]``, ``sinks`` ``[batch, heads, length, 1]``. Returns the merged attention ``[batch, length,
    heads, head_dim]``, token-major, as the attention interface hands it on.
    """

    @staticmethod
    def forward(ctx, near_out, near_lse, query, key, value, sinks, scale, extent, kernel):
        length = near_out.shape[2]
        q_far = query.transpose(1, 2)[:, extent:]
        k_far = key.transpose(1, 2)[:, : length - extent]
        v_far = value.transpose(1, 2)[:, : length - extent]
        far_out, far_lse = kernel.forward(q_far, k_far, v_far, scale)

        compute = torch.promote_types(near_out.dtype, torch.float32)
        sink = sinks.squeeze(-1).to(compute)
        total = torch.logaddexp(near_lse, sink)
        total[:, :, extent:] = torch.logaddexp(total[:, :, extent:], far_lse)
        near_share = torch.exp(near_lse - total)
        far_share = torch.exp(far_lse - total[:, :, extent:])

        merged = (near_out.to(compute) * near_share.unsqueeze(-1)).transpose(1, 2)
        merged[:, extent:].addcmul_(far_out.to(compute), far_share.transpose(1, 2).unsqueeze(-1))
        out = torch.empty(merged.shape, dtype=near_out.dtype, device=near_out.device)
        out.copy_(merged)

        ctx.save_for_backward(query, key, value, near_out, near_lse, out, total, sink)
        ctx.scale, ctx.extent, ctx.kernel = scale, extent, kernel
        ctx.sinks_dtype = sinks.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out):
        query, key, value, near_out, near_lse, out, total, sink = ctx.saved_tensors
        need_near_out, need_near_lse, need_q, need_k, need_v, need_sink = ctx.needs_input_grad[:6]
        extent, length = ctx.extent, near_out.shape[2]
        grad_out = grad_out.contiguous()

        grad_q = grad_k = grad_v = None
        if need_q or need_k or need_v:
            dq, dk, dv = ctx.kernel.backward(
                grad_out[:, extent:],
                query.transpose(1, 2)[:, extent:],
                key.transpose(1, 2)[:, : length - extent],
                value.transpose(1, 2)[:, : length - extent],
                out[:, extent:],
                total[:, :, extent:].contiguous(),
                ctx.scale,
            )
            if need_q:
                grad_q = query.new_zeros(out.shape)
                grad_q[:, extent:] = dq
                grad_q = grad_q.transpose(1, 2)
            if need_k:
                grad_k = key.new_zeros(key.shape[0], length, key.shape[1], key.shape[3])
                grad_k[:, : length - extent] = dk
                grad_k = grad_k.transpose(1, 2)
            if need_v:
                grad_v = value.new_zeros(value.shape[0], length, value.shape[1], value.shape[3])
                grad_v[:, : length - extent] = dv
                grad_v = grad_v.transpose(1, 2)

        grad_heads = grad_out.transpose(1, 2).to(sink.dtype)
        row_dot = (grad_heads * out.transpose(1, 2).to(sink.dtype)).sum(-1)
        near_share = torch.exp(near_lse - total)
        grad_near_out = (near_share.unsqueeze(-1) * grad_heads).to(near_out.dtype) if need_near_out else None
        grad_near_lse = (
            near_share * ((grad_heads * near_out.to(sink.dtype)).sum(-1) - row_dot) if need_near_lse else None
        )  # fmt: skip
        grad_sink = (-torch.exp(sink - total) * row_dot).unsqueeze(-1).to(ctx.sinks_dtype) if need_sink else None
        return grad_near_out, grad_near_lse, grad_q, grad_k, grad_v, grad_sink, None, None, None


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
    """The attention of a full layer from its near part and the far kernel, ``[batch, length, heads, head_dim]``."""
    return _NearFarMerge.apply(near_out, near_lse, query, key, value, sinks, scale, extent, kernel)


def warm_far_attention(
    kernel: FarKernel, heads: int, kv_heads: int, head_dim: int, dtype: torch.dtype, device: torch.device
) -> None:
    """One forward and backward of the far kernel at a layer's head layout, so the kernel's own lazy load of its device
    code happens at the load and no step pays it. Rank-local."""
    if not kernel.supports(dtype, head_dim):
        return
    length = 256
    scale = head_dim**-0.5
    query = torch.zeros(1, length, heads, head_dim, device=device, dtype=dtype)
    key = torch.zeros(1, length, kv_heads, head_dim, device=device, dtype=dtype)
    value = torch.zeros_like(key)
    out, lse = kernel.forward(query, key, value, scale)
    kernel.backward(torch.zeros_like(out), query, key, value, out, lse, scale)
    logger.info(f"Warmed the far-key kernel {kernel.name} at {heads} heads over {kv_heads}, width {head_dim}")
