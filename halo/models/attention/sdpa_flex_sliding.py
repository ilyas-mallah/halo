"""The ``sdpa_flex_sliding`` attention: windowed sliding layers on the flash varlen entry, the other masked causal
layers on compiled FlexAttention, wide-head global layers on matmul attention, on FFPA's varlen kernel where it is
installed, or, on packed rows past the budget, mem-efficient attention per document; the rest on ``sdpa``."""

from __future__ import annotations

import inspect
import logging
import sys
from collections.abc import Callable
from functools import lru_cache
from importlib import import_module
from importlib.machinery import PathFinder
from importlib.util import module_from_spec
from pathlib import Path
from threading import Lock

import torch
from torch.autograd.function import once_differentiable
from torch.nn.attention.flex_attention import BlockMask, flex_attention
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.env import env_flag, env_int, env_str
from halo.hardware import is_hopper_gpu
from halo.kernels.fp32_matmul import bmm_fp32, to_autocast_dtype
from halo.log import warn_once
from halo.models.attention.gpt_oss_sinks import uses_gpt_oss_sinks
from halo.models.attention.layout import AttentionCall, attention_call, attention_calls, has_sliding_window_layers
from halo.models.attention.selection import (
    FLASH_MAX_HEAD_DIM,
    declared_model_class,
    effective_attn_implementation,
    flash_kernel,
    has_attention_logit_softcap,
    has_head_dim_beyond_flash,
    layer_widths_fit_flash,
    preferred_flash_impl,
)
from halo.models.moe.family_specs import GEMMA4
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

SDPA_FLEX_SLIDING = "sdpa_flex_sliding"

# A call carrying any of these keeps SDPA.
_SDPA_ONLY_KWARGS = ("s_aux", "softcap", "position_bias")

# Saved for backward per score: the fp32 softmax output and the 16-bit weights.
_SAVED_BYTES_PER_SCORE = 6
# 16 heads at 4,096 tokens per row; past it a global layer moves to mem-efficient SDPA.
MATMUL_GLOBAL_BUDGET_BYTES = 2 * 2**30
_CHUNKED_GLOBAL_ROWS = 256
_CHUNKED_GLOBAL_HEAD_DIM = 512
# The width Gemma 4's global layers attend at, the one shape FFPA's varlen kernel was measured on.
_FFPA_HEAD_DIM = 512
# FFPA's kernel is checked on rows of 700 tokens and more; a shorter row keeps the path below, which serves any length.
_FFPA_MIN_ROW = 128
# Query tokens (batch times row length) under which a global call keeps the base's matmul attention, FFPA's fixed cost
# per layer not being paid back there (S1 points, the short shape report). `HALO_SHAPE_GATE=0` lifts the floor.
_FFPA_MIN_TOKENS = 2048

# Tuned on Gemma 4's head_dim-256 sliding layers on SM100 (compute capability 10.x). A length-dependent choice would be
# a guard the compiled kernel recompiles on.
_SM100_SLIDING_KERNEL_OPTIONS = {
    "BLOCK_M": 128,
    "BLOCK_N": 64,
    "BLOCK_M1": 32,
    "BLOCK_N1": 64,
    "BLOCK_M2": 64,
    "BLOCK_N2": 32,
    "num_warps": 8,
    "num_stages": 2,
}
# The 99 KiB of shared memory per block of compute capability 8.6, 8.9 and 12.x, which neither SM100's tiles nor
# FlexAttention's defaults fit at head_dim 256; these do: torch's own SM120 forward tiles and a 32-wide backward.
_COMPACT_SHARED_MEMORY_BYTES = 99 * 1024
_COMPACT_SLIDING_KERNEL_OPTIONS = {
    "BLOCK_M": 32,
    "BLOCK_N": 64,
    "fwd_num_warps": 4,
    "fwd_num_stages": 2,
    "BLOCK_M1": 32,
    "BLOCK_N1": 32,
    "BLOCK_M2": 32,
    "BLOCK_N2": 32,
    "bwd_num_warps": 8,
    "bwd_num_stages": 2,
}
_TUNED_HEAD_DIM = 256

# FlexAttention's block-sparsity tile.
_TILE = 128
# The narrowest query/key or value head Inductor's FlexAttention kernel takes (``tl.dot``'s minimum); a narrower
# one keeps SDPA, as a head wider than FLASH_MAX_HEAD_DIM does.
FLEX_MIN_HEAD_DIM = 16
# Query rows of a dense mask reduced to key runs per pass, to bound the temporaries.
_INTERVAL_ROWS = 256

# On the dense mask (empty for a mask SDPA serves), so every layer of a forward shares them and they are freed with it.
_BLOCK_MASKS_ATTR = "_flex_sliding_block_masks"
_DOCUMENTS_ATTR = "_flex_sliding_documents"
_WINDOWED_DOCUMENTS_ATTR = "_flex_sliding_windowed_documents"
# ``custom_mask_type`` of the mem-efficient kernel: causal from each document's first query and key.
_CAUSAL_FROM_TOP_LEFT = 1

# The dtypes the flash kernels run.
_FLASH_DTYPES = (torch.bfloat16, torch.float16)

# Every call has one shape family per attention signature (one padded row, a block mask, autocast off, all
# inputs requiring grad or none), so it compiles twice, a training and a forward-only graph, both at warm-up.
_compiled_flex = torch.compile(flex_attention, dynamic=True)

# The deterministic-algorithms mode the warm-up compiled under, ``None`` in a process that ran none.
_warmed_deterministic: bool | None = None

_warned_unwarmed_calls: set[tuple] = set()
_warned_gate: set[tuple[int, ...]] = set()
_ffpa_import_lock = Lock()
# The HALO_FFPA_TARGET values whose import failed: each is tried and warned about once, then keeps the path below.
_ffpa_failed_targets: set[str | None] = set()
# Whether FFPA's own kernel failed at the load-time warm-up: the process then keeps the stock path on every layer.
_ffpa_launch_failed = False
# Whether the windowed flash entry failed at the load-time warm-up (a build with no kernel for this GPU's arch): the
# process then keeps the sliding layers on FlexAttention, the path the base takes.
_window_flash_launch_failed = False


def _pad_to_tile(length: int) -> int:
    return -length % _TILE


def key_intervals(allowed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Per query, the first and last key of a boolean ``[Q, K]`` mask as int32 ``[Q]`` tensors (an empty row gets
    ``first = K``, ``last = -1``), or ``None`` when some query's keys are not one contiguous run."""
    q_len, kv_len = allowed.shape
    first = torch.empty(q_len, dtype=torch.int32, device=allowed.device)
    last = torch.empty_like(first)
    contiguous = torch.ones((), dtype=torch.bool, device=allowed.device)
    for start in range(0, q_len, _INTERVAL_ROWS):
        rows = allowed[start : start + _INTERVAL_ROWS]
        count = rows.sum(dim=-1, dtype=torch.int32)
        lo = rows.view(torch.uint8).argmax(dim=-1)  # the first allowed key (0 for an empty row)
        runs = rows[:, 0].to(torch.int32) + (rows[:, 1:] & ~rows[:, :-1]).sum(dim=-1, dtype=torch.int32)
        contiguous &= (runs <= 1).all()
        empty = count == 0
        first[start : start + rows.shape[0]] = torch.where(empty, kv_len, lo)
        last[start : start + rows.shape[0]] = torch.where(empty, -1, lo + count - 1)
    if not contiguous.item():  # one host sync per mask, which every sliding layer of a forward shares
        return None
    return first, last


def interval_block_mask(first: torch.Tensor, last: torch.Tensor, kv_len: int) -> BlockMask:
    """Both sides padded to whole tiles. The mask function compares against the two ``[Q]`` bounds, as a ``[Q, K]``
    grid's flattened offset outgrows int32 past about 46k tokens."""
    q_len = first.shape[0]
    q_pad, kv_pad = q_len + _pad_to_tile(q_len), kv_len + _pad_to_tile(kv_len)
    first = torch.nn.functional.pad(first, (0, q_pad - q_len), value=kv_pad)
    last = torch.nn.functional.pad(last, (0, q_pad - q_len), value=-1)
    tile_first, tile_last = first.view(-1, _TILE), last.view(-1, _TILE)
    starts = torch.arange(0, kv_pad, _TILE, device=first.device, dtype=torch.int32)
    ends = starts + _TILE - 1
    full = (tile_first.amax(dim=1)[:, None] <= starts) & (tile_last.amin(dim=1)[:, None] >= ends)
    reached = (tile_first.amin(dim=1)[:, None] <= ends) & (tile_last.amax(dim=1)[:, None] >= starts)
    partial = reached & ~full

    def blocks(selected: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        counts = selected.sum(dim=-1, dtype=torch.int32)
        indices = torch.argsort(selected.to(torch.int8), dim=-1, descending=True, stable=True).to(torch.int32)
        return counts[None, None], indices[None, None]

    def mask_mod(b, h, q_idx, kv_idx):
        return (kv_idx >= first[q_idx]) & (kv_idx <= last[q_idx])

    return BlockMask.from_kv_blocks(
        *blocks(partial), *blocks(full), BLOCK_SIZE=_TILE, mask_mod=mask_mod, seq_lengths=(q_pad, kv_pad)
    )


def row_block_masks(attention_mask: torch.Tensor) -> list[BlockMask] | None:
    """``None`` when a row allows some query a non-contiguous set of keys, left to SDPA. Built once per mask."""
    masks = getattr(attention_mask, _BLOCK_MASKS_ATTR, None)
    if masks is not None:
        return masks or None
    kv_len = attention_mask.shape[-1]
    masks = []
    for row in attention_mask.to(torch.bool):
        intervals = key_intervals(row[0])
        if intervals is None:
            masks = []
            break
        masks.append(interval_block_mask(*intervals, kv_len))
    setattr(attention_mask, _BLOCK_MASKS_ATTR, masks)
    return masks or None


def causal_documents(attention_mask: torch.Tensor) -> tuple[torch.Tensor, int] | None:
    """``(cu_seqlens, max_len)`` when each query attends exactly its own document, from the document's first token up
    to itself; ``None`` for any other mask, which SDPA then serves. Built once per mask tensor."""
    if hasattr(attention_mask, _DOCUMENTS_ATTR):
        return getattr(attention_mask, _DOCUMENTS_ATTR)
    batch, _, seq, _ = attention_mask.shape
    positions = torch.arange(seq, dtype=torch.int32, device=attention_mask.device)
    causal = torch.ones((), dtype=torch.bool, device=attention_mask.device)
    starts, documents = [], None
    for row in attention_mask:
        intervals = key_intervals(row[0])
        if intervals is None:
            break
        first, last = intervals
        begins = first == positions
        document_start = torch.where(begins, positions, 0).cummax(dim=0).values
        causal &= ((last == positions) & (first == document_start)).all()
        starts.append(positions[begins] + len(starts) * seq)
    else:
        if causal.item():
            cu_seqlens = torch.cat([*starts, positions.new_tensor([batch * seq])])
            documents = cu_seqlens, int(cu_seqlens.diff().max())
    setattr(attention_mask, _DOCUMENTS_ATTR, documents)
    return documents


def window_documents(attention_mask: torch.Tensor, window: int) -> torch.Tensor | None:
    """``cu_seqlens`` when each query attends its own document from ``max(document start, itself - window + 1)`` up to
    itself, which the flash entry's causal window reproduces; ``None`` for any other mask, which keeps the present path.
    Built once per mask and window, as every sliding layer of a forward shares them."""
    cache = getattr(attention_mask, _WINDOWED_DOCUMENTS_ATTR, None) or {}
    if window not in cache:
        cache[window] = _windowed_cu_seqlens(attention_mask, window)
        setattr(attention_mask, _WINDOWED_DOCUMENTS_ATTR, cache)
    return cache[window]


def _windowed_cu_seqlens(attention_mask: torch.Tensor, window: int) -> torch.Tensor | None:
    """The document offsets of a windowed causal mask, or ``None`` where a query reads keys outside its own document's
    window or a non-contiguous run of them, which the flash entry cannot reproduce."""
    batch, _, seq, _ = attention_mask.shape
    positions = torch.arange(seq, dtype=torch.int32, device=attention_mask.device)
    reaches = positions - (window - 1)
    banded = torch.ones((), dtype=torch.bool, device=attention_mask.device)
    starts = []
    for row in attention_mask:
        intervals = key_intervals(row[0])
        if intervals is None:
            return None
        first, last = intervals
        begins = first == positions
        document_start = torch.where(begins, positions, 0).cummax(dim=0).values
        banded &= ((last == positions) & (first == torch.maximum(document_start, reaches))).all()
        starts.append(positions[begins] + len(starts) * seq)
    if not banded.item():  # one host sync per mask, which every sliding layer of a forward shares
        return None
    return torch.cat([*starts, positions.new_tensor([batch * seq])])


def _padded_rows(tensor: torch.Tensor) -> list[torch.Tensor]:
    """Each batch row of ``[B, H, S, D]`` as a contiguous ``[1, H, S', D]``, ``S'`` padded to whole tiles."""
    padding = _pad_to_tile(tensor.shape[-2])
    return [
        torch.nn.functional.pad(row, (0, 0, 0, padding)) if padding else row.contiguous() for row in tensor.split(1)
    ]


def _resolve_sliding_kernel_options(query: torch.Tensor) -> dict | None:
    """The tiles of a 16-bit head_dim-256 call on this process's GPU, ``None`` for FlexAttention's defaults, which fit
    above 99 KiB of shared memory per block (SM80, SM90). Raises ``RuntimeError`` on a GPU with less than 99 KiB."""
    if (
        query.dtype not in (torch.bfloat16, torch.float16)
        or query.shape[-1] != _TUNED_HEAD_DIM
        or not torch.cuda.is_available()
    ):
        return None
    if torch.cuda.get_device_capability()[0] == 10:
        return _SM100_SLIDING_KERNEL_OPTIONS
    shared_memory = torch.cuda.get_device_properties().shared_memory_per_block_optin
    if shared_memory > _COMPACT_SHARED_MEMORY_BYTES:
        return None
    if shared_memory < _COMPACT_SHARED_MEMORY_BYTES:
        raise RuntimeError(
            f"{SDPA_FLEX_SLIDING}: this GPU allows {shared_memory} B of shared memory per block, under the "
            f"{_COMPACT_SHARED_MEMORY_BYTES} B its smallest FlexAttention tiles at head_dim {_TUNED_HEAD_DIM} are "
            "sized for. Set HALO_FLEX_SLIDING=0 to run these layers on plain SDPA."
        )
    return _COMPACT_SLIDING_KERNEL_OPTIONS


def _block_sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_masks: list[BlockMask],
    scaling: float | None,
) -> torch.Tensor:
    """Returns ``[B, S, H, D]``."""
    q_len = query.shape[-2]
    # fp32 rotary output beside 16-bit values would otherwise be a graph the warm-up never compiled.
    query, key, value = to_autocast_dtype(query, key, value)
    records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value))
    if records_grad:
        # A frozen input joins as a detached leaf, so the graph never depends on which projections train.
        query, key, value = (t if t.requires_grad else t.detach().requires_grad_() for t in (query, key, value))
    kernel_options = _resolve_sliding_kernel_options(query)
    rows = zip(_padded_rows(query), _padded_rows(key), _padded_rows(value), block_masks, strict=True)
    with torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):
        out = torch.cat(
            [
                _compiled_flex(
                    q,
                    k,
                    v,
                    block_mask=block_mask,
                    scale=scaling,
                    enable_gqa=query.shape[1] != key.shape[1],
                    kernel_options=kernel_options,
                )
                for q, k, v, block_mask in rows
            ]
        )
    return out[:, :, :q_len].transpose(1, 2).contiguous()


class _Fp32ScoreMatmul(torch.autograd.Function):
    """In at least fp32 at 16-bit GEMM speed (upcast inputs would run an fp32 GEMM, ~18x slower at Gemma 4's shapes).
    :func:`bmm_fp32` has no derivative on that path, hence the explicit backward."""

    @staticmethod
    def forward(ctx, query: torch.Tensor, key_t: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(query, key_t)
        return bmm_fp32(query, key_t)

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        query, key_t = ctx.saved_tensors
        grad = grad.to(query.dtype)
        grad_query = torch.bmm(grad, key_t.transpose(1, 2)) if ctx.needs_input_grad[0] else None
        grad_key_t = torch.bmm(query.transpose(1, 2), grad) if ctx.needs_input_grad[1] else None
        return grad_query, grad_key_t


def _matmul_global_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    is_causal: bool,
) -> torch.Tensor:
    """Two matmuls and a softmax over fp32 logits, as mem-efficient SDPA keeps them. Each KV group's query heads stack
    on the sequence axis, so no KV copy is made; masked scores take the dtype minimum, so no row softmaxes to NaN."""
    batch, heads, q_len, dim = query.shape
    kv_heads = key.shape[1]
    group = heads // kv_heads
    causal = attention_mask is None and is_causal and q_len > 1
    if causal:
        key, value = key[:, :, :q_len], value[:, :, :q_len]
    kv_len = key.shape[-2]
    q = query.reshape(batch * kv_heads, group * q_len, dim)
    k = key.reshape(batch * kv_heads, kv_len, dim)
    q, k = to_autocast_dtype(q, k)  # bmm's out_dtype form falls through autocast
    scores = _Fp32ScoreMatmul.apply(q, k.transpose(1, 2))
    if scaling != 1.0:
        scores.mul_(scaling)
    scores = scores.view(batch, kv_heads, group, q_len, kv_len)
    if causal:
        allowed = torch.ones(q_len, kv_len, dtype=torch.bool, device=query.device).tril()
    elif attention_mask is not None:
        allowed = (
            attention_mask[:, :, None]
            if attention_mask.shape[1] == 1
            else attention_mask.view(batch, kv_heads, group, q_len, kv_len)
        )
    else:
        allowed = None
    if allowed is not None:
        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
    # Rebound, so the fp32 logits are freed before the 16-bit copy of the weights is made.
    scores = torch.softmax(scores, dim=-1)
    out = torch.matmul(scores.to(query.dtype).view(batch, kv_heads, group * q_len, kv_len), value)
    return out.view(batch, heads, q_len, dim).transpose(1, 2).contiguous()


def _chunked_scores(
    query: torch.Tensor, key: torch.Tensor, positions: torch.Tensor, start: int, stop: int, scale: float
) -> torch.Tensor:
    scores = bmm_fp32(query[:, start:stop].flatten(1, 2), key[:, :stop].transpose(1, 2))
    if scale != 1.0:
        scores.mul_(scale)
    causal_mask = positions[:stop] > positions[start:stop, None, None]
    scores.unflatten(1, (stop - start, query.shape[2])).masked_fill_(causal_mask, -torch.inf)
    return scores


class _ChunkedGlobalAttention(torch.autograd.Function):
    """Causal attention that saves row statistics and recomputes scores in backward."""

    @staticmethod
    def forward(ctx, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scaling: float) -> torch.Tensor:
        batch, heads, seq, dim = query.shape
        kv_heads = key.shape[1]
        group = heads // kv_heads
        rows = env_int("HALO_CHUNKED_GLOBAL_BWD_ROWS", _CHUNKED_GLOBAL_ROWS)
        rows = min(rows, _CHUNKED_GLOBAL_ROWS) if rows > 0 else _CHUNKED_GLOBAL_ROWS
        query, key, value = to_autocast_dtype(query, key, value)
        q = query.reshape(batch * kv_heads, group, seq, dim).transpose(1, 2).contiguous()
        k = key.reshape(batch * kv_heads, seq, dim)
        v = value.reshape_as(k)
        out = torch.empty_like(q)
        row_max = q.new_empty(q.shape[:-1], dtype=torch.float32)
        row_sum = torch.empty_like(row_max)
        positions = torch.arange(seq, device=q.device)
        with torch.autocast(q.device.type, enabled=False):
            for start in range(0, seq, rows):
                stop = min(start + rows, seq)
                scores = _chunked_scores(q, k, positions, start, stop, scaling)
                maximum = scores.amax(dim=-1, keepdim=True)
                weights = scores.sub_(maximum).exp_()
                total = weights.sum(dim=-1, keepdim=True)
                row_max[:, start:stop] = maximum.reshape(-1, stop - start, group)
                row_sum[:, start:stop] = total.reshape(-1, stop - start, group)
                chunk = torch.bmm(weights.div_(total).to(q.dtype), v[:, :stop])
                out[:, start:stop] = chunk.reshape(-1, stop - start, group, dim)
        ctx.save_for_backward(q, k, v, row_max, row_sum)
        ctx.rows, ctx.scaling = rows, scaling
        return out.view(batch, kv_heads, seq, group, dim).transpose(1, 2).reshape(batch, seq, heads, dim)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        q, k, v, row_max, row_sum = ctx.saved_tensors
        kv_batches, seq, group, dim = q.shape
        batch, _, heads, _ = grad_out.shape
        dout = grad_out.to(q.dtype).reshape(batch, seq, heads // group, group, dim)
        dout = dout.transpose(1, 2).reshape_as(q)
        needs_query, needs_key, needs_value = ctx.needs_input_grad[:3]
        grad_query = torch.empty_like(q) if needs_query else None
        grad_key = torch.zeros_like(k, dtype=torch.float32) if needs_key else None
        grad_value = torch.zeros_like(v, dtype=torch.float32) if needs_value else None
        positions = torch.arange(seq, device=q.device)
        with torch.autocast(q.device.type, enabled=False):
            for start in range(0, seq, ctx.rows):
                stop = min(start + ctx.rows, seq)
                maximum = row_max[:, start:stop].flatten(1)[..., None]
                total = row_sum[:, start:stop].flatten(1)[..., None]
                scores = _chunked_scores(q, k, positions, start, stop, ctx.scaling)
                weights = scores.sub_(maximum).exp_().div_(total)
                dout_chunk = dout[:, start:stop].flatten(1, 2)
                if grad_value is not None:
                    grad_value[:, :stop].add_(bmm_fp32(weights.to(q.dtype).transpose(1, 2), dout_chunk))
                if grad_query is None and grad_key is None:
                    continue
                d_probs = bmm_fp32(dout_chunk, v[:, :stop].transpose(1, 2))
                # Center on the largest weight to retain gradients when the softmax is saturated.
                d_probs.sub_(d_probs.gather(-1, weights.argmax(dim=-1, keepdim=True)))
                d_probs.sub_((d_probs * weights).sum(-1, keepdim=True))
                d_scores = weights.mul_(d_probs)
                if ctx.scaling != 1.0:
                    d_scores.mul_(ctx.scaling)
                # Keep the score gradient in fp32: casting it to fp16 here rounds the subnormal grades a
                # saturated softmax produces to zero, so dQ loses them and the fp32 dK accumulator never sees them.
                if grad_query is not None:
                    dq = bmm_fp32(d_scores, k[:, :stop]).to(q.dtype)
                    grad_query[:, start:stop] = dq.reshape(kv_batches, stop - start, group, dim)
                if grad_key is not None:
                    chunk = q[:, start:stop].flatten(1, 2)
                    grad_key[:, :stop].add_(bmm_fp32(d_scores.transpose(1, 2), chunk))
        dq = grad_query.transpose(1, 2).reshape(batch, heads, seq, dim) if grad_query is not None else None
        dk = grad_key.to(k.dtype).reshape(batch, heads // group, seq, dim) if grad_key is not None else None
        dv = grad_value.to(v.dtype).reshape(batch, heads // group, seq, dim) if grad_value is not None else None
        return dq, dk, dv, None


def chunked_global_backward_enabled() -> bool:
    return env_flag("HALO_CHUNKED_GLOBAL_BWD", True)


def _chunked_global_serves(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    sliding_window: int | None,
    is_causal: bool | None,
    module: torch.nn.Module,
) -> bool:
    # Tracing this custom backward can produce zero gradients.
    if torch.compiler.is_compiling() or not chunked_global_backward_enabled():
        return False
    causal = getattr(module, "is_causal", False) if is_causal is None else is_causal
    tensors = (query, key, value)
    if not (
        causal
        and sliding_window is None
        and attention_mask is None
        and all(t.is_cuda and t.device == query.device and t.ndim == 4 and t.layout == torch.strided for t in tensors)
    ):
        return False
    batch, heads, seq, dim = query.shape
    if not (
        batch > 0
        and heads > 0
        and seq > 0
        and dim == _CHUNKED_GLOBAL_HEAD_DIM
        and key.shape == value.shape
        and key.shape[0] == batch
        and key.shape[2:] == (seq, dim)
        and key.shape[1] > 0
        and heads % key.shape[1] == 0
    ):
        return False
    half = (torch.bfloat16, torch.float16)
    device_type = query.device.type
    if torch.is_autocast_enabled(device_type):
        return torch.get_autocast_dtype(device_type) in half and all(
            t.dtype in (*half, torch.float32) for t in tensors
        )
    return query.dtype in half and query.dtype == key.dtype == value.dtype


class _VarlenCausalAttention(torch.autograd.Function):
    """The kernel SDPA runs these heads on, causal within each ``cu_seqlens`` document, over their own tiles."""

    @staticmethod
    def forward(ctx, query, key, value, cu_seqlens: torch.Tensor, max_len: int, scale: float) -> torch.Tensor:
        records_grad = any(ctx.needs_input_grad[:3])
        out, logsumexp, seed, offset, *_ = torch.ops.aten._efficient_attention_forward(
            query,
            key,
            value,
            None,
            cu_seqlens,
            cu_seqlens,
            max_len,
            max_len,
            0.0,
            _CAUSAL_FROM_TOP_LEFT,
            compute_log_sumexp=records_grad,
            scale=scale,
        )
        if records_grad:
            ctx.save_for_backward(query, key, value, out, logsumexp, cu_seqlens, seed, offset)
            ctx.max_len, ctx.scale = max_len, scale
        return out

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        query, key, value, out, logsumexp, cu_seqlens, seed, offset = ctx.saved_tensors
        grad_query, grad_key, grad_value, _ = torch.ops.aten._efficient_attention_backward(
            grad.contiguous(),
            query,
            key,
            value,
            None,
            out,
            cu_seqlens,
            cu_seqlens,
            ctx.max_len,
            ctx.max_len,
            logsumexp,
            0.0,
            seed,
            offset,
            _CAUSAL_FROM_TOP_LEFT,
            False,
            scale=ctx.scale,
        )
        return grad_query, grad_key, grad_value, None, None, None


def _varlen_causal_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    documents: tuple[torch.Tensor, int],
    scaling: float,
) -> torch.Tensor:
    """The KV heads repeat per query group as SDPA repeats them. Returns ``[B, S, H, D]``."""
    batch, heads, seq, dim = query.shape
    query, key, value = to_autocast_dtype(query, key, value)

    def tokens(tensor: torch.Tensor) -> torch.Tensor:
        tokens_first, group = tensor.transpose(1, 2), heads // tensor.shape[1]
        if group > 1:
            tokens_first = tokens_first.repeat_interleave(group, dim=2)
        return tokens_first.reshape(1, batch * seq, heads, dim)

    with torch.autocast(query.device.type, enabled=False):
        out = _VarlenCausalAttention.apply(tokens(query), tokens(key), tokens(value), *documents, scaling)
    return out.view(batch, seq, heads, dim)


def load_ffpa_varlen_kernel() -> Callable[..., torch.Tensor] | None:
    """Resolve FFPA from its configured pip target or the interpreter's optional packages."""
    target = env_str("HALO_FFPA_TARGET")
    name = "ffpa_attn"
    if target is None:
        try:
            return import_module(name).ffpa_attn_varlen_func
        except (AttributeError, ImportError, OSError):
            return None

    path = Path(target).absolute()
    with _ffpa_import_lock:
        module = sys.modules.get(name)
        if module is None:
            # Search only for FFPA in the target. Its dependencies still use the image's import path.
            spec = PathFinder.find_spec(name, [str(path)])
            if spec is None or spec.loader is None:
                raise ImportError(f"HALO_FFPA_TARGET has no ffpa_attn package at {path}")
            module = module_from_spec(spec)
            sys.modules[name] = module
            try:
                spec.loader.exec_module(module)
            except BaseException:
                for key in tuple(sys.modules):
                    if key == name or key.startswith(f"{name}."):
                        del sys.modules[key]
                raise
        else:
            origin = getattr(module, "__file__", None)
            if origin is None or Path(origin).parent.parent != path:
                raise ImportError("ffpa_attn was loaded outside HALO_FFPA_TARGET")
        return module.ffpa_attn_varlen_func


def _ffpa_kernel() -> Callable[..., torch.Tensor] | None:
    """`load_ffpa_varlen_kernel`, except that a package that cannot be loaded warns once and returns ``None``, so the
    call keeps the path below instead of ending the run."""
    target = env_str("HALO_FFPA_TARGET")
    if target in _ffpa_failed_targets:
        return None
    try:
        return load_ffpa_varlen_kernel()
    except Exception as error:
        _ffpa_failed_targets.add(target)
        logger.warning(
            f"FFPA could not be loaded (HALO_FFPA_TARGET={target}): {type(error).__name__}: {error}. "
            "The 512-wide global layers keep the stock attention path, and the step time has no FFPA gain."
        )
        return None


def ffpa_attention_enabled() -> bool:
    return env_flag("HALO_FFPA_ATTENTION", True)


def _decline_ffpa_for_the_process(error: Exception) -> None:
    """Turn FFPA off for the process after its kernel failed at the warm-up: one WARNING, and every later call keeps
    the path the base takes, instead of the failure raising through model load."""
    global _ffpa_launch_failed
    _ffpa_launch_failed = True
    logger.warning(
        f"FFPA is off for this process: its kernel failed at the load-time warm-up "
        f"({type(error).__name__}: {error}). The 512-wide global layers keep the stock attention path, "
        "and the step time has no FFPA gain."
    )


def shape_gate_enabled() -> bool:
    """``HALO_SHAPE_GATE=0`` lifts the gate below, the A/B of the gated and the ungated dispatch on one row."""
    return env_flag("HALO_SHAPE_GATE", True)


def ffpa_min_tokens() -> int:
    """The query tokens a call needs for FFPA to take it (``HALO_FFPA_MIN_TOKENS``), 0 with the gate off."""
    return max(0, env_int("HALO_FFPA_MIN_TOKENS", _FFPA_MIN_TOKENS)) if shape_gate_enabled() else 0


def _matmul_global_fits(query: torch.Tensor, key: torch.Tensor) -> bool:
    """Whether the scores saved for backward fit the matmul attention's budget, the base's own memory plan."""
    return query.shape[:-1].numel() * key.shape[-2] * _SAVED_BYTES_PER_SCORE <= MATMUL_GLOBAL_BUDGET_BYTES


def _warn_ffpa_kept_below(query: torch.Tensor) -> None:
    """One WARNING per call shape on the main process, so a call the gate keeps on the base path is never silent."""
    if is_global_main_process():
        batch, heads, seq, dim = query.shape
        warn_once(
            logger,
            _warned_gate,
            tuple(query.shape),
            "%s: FFPA keeps the base path (matmul attention) for a global call of batch %d, %d heads, %d tokens, "
            "width %d, under its floor of %d query tokens (HALO_FFPA_MIN_TOKENS); HALO_SHAPE_GATE=0 lifts the gate.",
            SDPA_FLEX_SLIDING,
            batch,
            heads,
            seq,
            dim,
            ffpa_min_tokens(),
        )


def _ffpa_global_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scale: float,
) -> torch.Tensor | None:
    """`ffpa-attn`'s varlen causal GQA kernel over the call's documents: one per row where the call carries no mask,
    else the packed boundaries `causal_documents` proves. Returns ``[B, S, H, D]``, or ``None`` for anything that keeps
    the call on the path below."""
    # A call Dynamo is tracing stays below, as the chunked kernel's does: the graph would break, and a custom
    # backward traced through Dynamo can produce zero gradients. A deterministic one keeps SDPA, whose kernels are.
    if (
        not ffpa_attention_enabled()
        or not is_hopper_gpu()
        or torch.compiler.is_compiling()
        or torch.are_deterministic_algorithms_enabled()
    ):
        return None
    tensors = query, key, value
    if not all(t.ndim == 4 and t.layout == torch.strided and t.device == query.device for t in tensors):
        return None
    batch, heads, seq, dim = query.shape
    if not (
        batch
        and heads
        and seq >= _FFPA_MIN_ROW
        and key.shape == value.shape
        and key.shape[0] == batch
        and key.shape[2:] == (seq, dim)
        and key.shape[1]
        and heads % key.shape[1] == 0
    ):
        return None
    # Under autocast the inputs take the autocast dtype, as SDPA's do, and the kernel runs on it. bf16 is the one dtype
    # its output and gradients were checked in.
    packed = to_autocast_dtype(*tensors)
    if any(t.dtype != torch.bfloat16 for t in packed):
        return None
    documents = None
    if attention_mask is not None:
        if attention_mask.device != query.device or attention_mask.shape != (batch, 1, seq, seq):
            return None
        documents = causal_documents(attention_mask)
        if documents is None:  # a padded query, a window or a bidirectional span is not one causal sequence
            return None
    kernel = _ffpa_kernel()
    if kernel is None:
        return None
    if documents is None:
        cu_seqlens, max_len = torch.arange(batch + 1, dtype=torch.int32, device=query.device) * seq, seq
    else:
        cu_seqlens, max_len = documents
    # The kernel takes the packed THD layout, with the native K/V head count: ``enable_gqa`` repeats each one itself.
    q, k, v = (t.transpose(1, 2).reshape(batch * seq, t.shape[1], dim) for t in packed)
    with torch.autocast(query.device.type, enabled=False):
        out = kernel(
            q, k, v, cu_seqlens, cu_seqlens, max_len, max_len, causal=True, softmax_scale=scale, enable_gqa=True
        )
    assert isinstance(out, torch.Tensor)
    return out.view(batch, seq, heads, dim)


@lru_cache(maxsize=1)
def _window_flash_kernel() -> Callable | None:
    """The flash varlen entry whose signature takes a ``window_size``, or ``None`` when no installed build has one.
    FA2 comes first: it is a prebuilt extension with no first-call JIT, and the per-layer profiler's windowed arm
    already runs that call, then this GPU's own arch, whose build a wheel may not ship."""
    for attn_impl in dict.fromkeys(("flash_attention_2", preferred_flash_impl())):
        try:
            kernel = flash_kernel(attn_impl)
        except (ImportError, OSError, RuntimeError):
            continue
        if "window_size" in inspect.signature(kernel).parameters:
            return kernel
    return None


def _token_major(tensor: torch.Tensor) -> torch.Tensor:
    """``[B, H, S, D]`` as the varlen kernels' ``[B*S, H, D]``, which repeats no KV head."""
    return tensor.transpose(1, 2).reshape(-1, tensor.shape[1], tensor.shape[-1])


def _windowed_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cu_seqlens: torch.Tensor,
    window: int,
    scaling: float,
) -> torch.Tensor:
    """The flash varlen entry over the call's packed documents: causal, and each query reads the ``window`` keys up to
    itself, past its document's start no further. Returns ``[B, S, H, D]``."""
    kernel = _window_flash_kernel()
    batch, heads, seq, dim = query.shape
    query, key, value = to_autocast_dtype(query, key, value)
    out = kernel(
        _token_major(query),
        _token_major(key),
        _token_major(value),
        cu_seqlens,
        cu_seqlens,
        seq,
        seq,
        causal=True,
        window_size=(window - 1, 0),
        softmax_scale=scaling,
    )
    return out.reshape(batch, seq, heads, dim)


def sliding_flash_enabled() -> bool:
    """``HALO_SLIDING_FLASH=0`` keeps the windowed layers on FlexAttention, the A/B of the two kernels on one row."""
    return env_flag("HALO_SLIDING_FLASH", True)


def _windowed_flash_is_gemma4_lever(module: torch.nn.Module) -> bool:
    """Whether the windowed flash entry may take ``module``'s sliding calls: it is Gemma 4's lever (its sliding layers
    are 256 wide while the model stays on this dispatch for its 512-wide global ones), so another family's windowed
    calls keep the path the base runs, on every device. A module that declares no config is no family's layer, so the
    entry's own geometry checks stay the decider for it."""
    model_type = getattr(getattr(module, "config", None), "model_type", None)
    return model_type is None or model_type in GEMMA4.model_types


def _windowed_flash_serves(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    window: int,
) -> torch.Tensor | None:
    """``cu_seqlens`` when the windowed flash entry takes this call, ``None`` to keep the present path: an installed
    windowed build outside deterministic mode, half-precision operands, the layer's own widths within the flash limit,
    a row past the window, and a mask that is exactly causal-from-each-document within it."""
    batch, heads, seq, dim = query.shape
    half = torch.get_autocast_dtype(query.device.type) if torch.is_autocast_enabled(query.device.type) else query.dtype
    if not (
        sliding_flash_enabled()
        and not _window_flash_launch_failed
        and _window_flash_kernel() is not None
        and not torch.are_deterministic_algorithms_enabled()
        and half in _FLASH_DTYPES
        and query.dtype == key.dtype == value.dtype
        and attention_mask is not None
        and attention_mask.dtype == torch.bool
        and attention_mask.shape == (batch, 1, seq, key.shape[-2])
        and key.shape[0] == value.shape[0] == batch
        and key.shape[-2] == value.shape[-2] == seq
        and key.shape[-1] == value.shape[-1] == dim
        and key.shape[1] > 0
        and heads % key.shape[1] == 0
        # At or below the window every query SDPA serves already reads the same keys.
        and seq > window
        and layer_widths_fit_flash(dim, value.shape[-1])
    ):
        return None
    return window_documents(attention_mask, window)


def _flex_widths(head_dim: int, v_head_dim: int) -> bool:
    return min(head_dim, v_head_dim) >= FLEX_MIN_HEAD_DIM and head_dim <= FLASH_MAX_HEAD_DIM


def _flex_runs(call: AttentionCall) -> bool:
    return _flex_widths(call.head_dim, call.v_head_dim) and call.softcap is None


def _flex_call(module: torch.nn.Module) -> AttentionCall | None:
    call = attention_call(module)
    return call if call is not None and _flex_runs(call) else None


def _flex_serves(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    window: int | None,
    scaling: float | None,
) -> bool:
    """Whether FlexAttention takes a masked call: more queries than the window and one tile (a single-tile row gives
    the block mask size-1 dims, which Dynamo specializes on), and the heads, widths and scaling of the call the warm-up
    compiles for the module, so no call compiles mid-run."""
    if not (
        attention_mask is not None
        and attention_mask.shape == (query.shape[0], 1, query.shape[-2], key.shape[-2])
        and _flex_widths(query.shape[-1], value.shape[-1])
        and query.shape[-2] > max(window or 0, _TILE)
    ):
        return False
    call = _flex_call(module)
    expected = None if call is None else (call.heads, call.kv_heads, call.head_dim, call.v_head_dim, call.scaling)
    made = (query.shape[1], key.shape[1], query.shape[-1], value.shape[-1], scaling)
    if made == expected:
        return True
    warn_once(
        logger,
        _warned_unwarmed_calls,
        (type(module).__name__, made),
        "%s: a %s call (query / KV heads, query / value widths, scaling) %s is not the call the FlexAttention "
        "warm-up compiles for its module, %s, so it runs SDPA",
        SDPA_FLEX_SLIDING,
        type(module).__name__,
        made,
        expected,
    )
    return False


def _varlen_serves(query: torch.Tensor, key: torch.Tensor, attention_mask: torch.Tensor | None) -> bool:
    return (
        attention_mask is not None
        and query.shape[-2] == key.shape[-2]
        and attention_mask.shape == (query.shape[0], 1, query.shape[-2], key.shape[-2])
        and query.shape[-1] > FLASH_MAX_HEAD_DIM
    )


def flex_sliding_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    sliding_window: int | None = None,
    is_causal: bool | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """Mem-efficient-only causal global calls within the budget on matmul attention, a Gemma 4 windowed sliding call
    on the flash varlen entry, the other masked causal calls on FlexAttention, wide-head global calls on FFPA where
    it is installed, the rest on ``sdpa``. FFPA takes a call only from its token floor and the chunked kernel only
    past the matmul attention's budget (``HALO_SHAPE_GATE``); under either the call runs the path the base runs."""
    boolean_mask = attention_mask is None or attention_mask.dtype == torch.bool
    eligible = (
        query.is_cuda
        and not dropout
        and not kwargs.get("output_attentions", False)
        and boolean_mask
        and getattr(module, "is_causal", False)
        and all(kwargs.get(name) is None for name in _SDPA_ONLY_KWARGS)
    )
    mem_efficient_only = (
        eligible
        and sliding_window is None
        and query.shape[-1] == value.shape[-1]
        # SDPA would run this head on its mem-efficient kernel alone.
        and (query.shape[-1] > FLASH_MAX_HEAD_DIM or not torch.backends.cuda.flash_sdp_enabled())
    )
    scale = query.shape[-1] ** -0.5 if scaling is None else scaling
    # Known from the shape alone, so a call the gate keeps below runs no mask analysis, kernel entry or host sync.
    ffpa_call = (
        eligible
        and sliding_window is None
        and is_causal is not False
        and query.shape[-1] == _FFPA_HEAD_DIM
        and not _ffpa_launch_failed
    )
    if ffpa_call and query.shape[0] * query.shape[-2] >= ffpa_min_tokens():
        out = _ffpa_global_attention(query, key, value, attention_mask, scale)
        if out is not None:
            return out, None
    elif ffpa_call and ffpa_attention_enabled() and is_hopper_gpu():
        _warn_ffpa_kept_below(query)
    if eligible and sliding_window and _windowed_flash_is_gemma4_lever(module):
        cu_seqlens = _windowed_flash_serves(query, key, value, attention_mask, sliding_window)
        if cu_seqlens is not None:
            return _windowed_flash_attention(query, key, value, cu_seqlens, sliding_window, scale), None
    # Under the base's own budget matmul attention runs, as it did: the chunked kernel is for the calls past it.
    chunked_kept = shape_gate_enabled() and mem_efficient_only and _matmul_global_fits(query, key)
    if (
        eligible
        and not chunked_kept
        and _chunked_global_serves(query, key, value, attention_mask, sliding_window, is_causal, module)
    ):
        return _ChunkedGlobalAttention.apply(query, key, value, scale), None
    if mem_efficient_only and _matmul_global_fits(query, key):
        causal = module.is_causal if is_causal is None else is_causal
        return _matmul_global_attention(query, key, value, attention_mask, scale, causal), None
    if eligible and _flex_serves(module, query, key, value, attention_mask, sliding_window, scaling):
        block_masks = row_block_masks(attention_mask)
        if block_masks is not None:
            return _block_sparse_attention(query, key, value, block_masks, scaling), None
    if mem_efficient_only and _varlen_serves(query, key, attention_mask):
        documents = causal_documents(attention_mask)
        if documents is not None:
            return _varlen_causal_attention(query, key, value, documents, scale), None
    return ALL_ATTENTION_FUNCTIONS["sdpa"](
        module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs
    )


def register_flex_sliding_attention() -> str:
    if SDPA_FLEX_SLIDING not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(SDPA_FLEX_SLIDING, flex_sliding_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(SDPA_FLEX_SLIDING, sdpa_mask)
        logger.info(
            f"Registered attention '{SDPA_FLEX_SLIDING}': masked causal layers (sliding windows, packed "
            "documents) on compiled block-sparse FlexAttention, mem-efficient-only global layers on matmul "
            "attention or, on packed rows past its budget, per-document mem-efficient attention, the rest on SDPA."
        )
    return SDPA_FLEX_SLIDING


def flex_sliding_enabled() -> bool:
    return env_flag("HALO_FLEX_SLIDING", True)


def resolve_flex_sliding_attn_implementation(model_config, attn_implementation: str) -> str:
    """Taken where the run resolved to ``sdpa`` on CUDA for a model with sliding-window layers or a head wider than
    flash runs. Plain SDPA stays for a model whose every call carries what these kernels are not given (GptOss's sinks,
    Gemma 2's softcap), a class transformers does not declare backend-compatible (Inkling, whose calls carry a dense
    relative bias) and remote code, whose attention need not dispatch through the registry."""
    if (
        attn_implementation != "sdpa"
        or not torch.cuda.is_available()
        or not flex_sliding_enabled()
        or uses_gpt_oss_sinks(model_config)
        or has_attention_logit_softcap(model_config)
    ):
        return attn_implementation
    model_class = declared_model_class(model_config)
    if (
        model_class is None
        or not model_class.is_backend_compatible()
        or not (has_sliding_window_layers(model_config) or has_head_dim_beyond_flash(model_config))
    ):
        return attn_implementation
    return register_flex_sliding_attention()


def flex_attention_calls(model: torch.nn.Module) -> set[AttentionCall]:
    """The call arguments the compiled kernel's guards key on."""
    return {call for call in attention_calls(model) if _flex_runs(call)}


def ffpa_attention_calls(model: torch.nn.Module) -> set[AttentionCall]:
    """The calls FFPA takes: the 512-wide causal global ones, their key and value of the query's own width, no logit
    softcap."""
    return {
        call
        for call in attention_calls(model)
        if call.window is None
        and call.head_dim == _FFPA_HEAD_DIM
        and call.v_head_dim == call.head_dim
        and call.softcap is None
    }


def _warm_ffpa(call: AttentionCall, device: torch.device, dtype: torch.dtype) -> None:
    """One two-document row past a tile, trained and forward only, so the entry point's JIT builds its kernels and loads
    its library at load rather than inside the first long global step. A kernel that cannot JIT or launch here is off
    for the process: one WARNING, and the run's calls keep the path the base takes."""
    if _ffpa_launch_failed:
        return
    span = _TILE
    seq = 2 * span + 3
    positions = torch.arange(seq, device=device)
    document = positions >= span
    mask = ((positions[None] <= positions[:, None]) & (document[None] == document[:, None]))[None, None]
    scale = call.head_dim**-0.5 if call.scaling is None else call.scaling
    shapes = (
        (1, call.heads, seq, call.head_dim),
        (1, call.kv_heads, seq, call.head_dim),
        (1, call.kv_heads, seq, call.v_head_dim),
    )
    try:
        for records_grad in (True, False):
            query, key, value = (
                torch.zeros(shape, device=device, dtype=dtype, requires_grad=records_grad) for shape in shapes
            )
            out = _ffpa_global_attention(query, key, value, mask, scale)
            if out is None:  # a call this hardware or dtype keeps off FFPA, as the run's own calls will
                return
            if records_grad:
                out.sum().backward()
    except Exception as error:  # a package that imports but cannot JIT or launch
        _decline_ffpa_for_the_process(error)


def warm_flex_sliding_kernels(
    model: torch.nn.Module, *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Compile the training and forward-only graphs of each masked call, run the windowed flash entry over each of
    Gemma 4's sliding calls and FFPA over each 512-wide global one, so no rank builds one mid-run, and record the
    deterministic mode they compiled under. Rank-local; the caller fences it."""
    global _warmed_deterministic
    if effective_attn_implementation(model.config) != SDPA_FLEX_SLIDING:
        return
    calls = flex_attention_calls(model)
    ffpa = ffpa_attention_calls(model) if ffpa_attention_enabled() and is_hopper_gpu() else set()
    if ffpa_attention_enabled() and not is_hopper_gpu() and env_str("HALO_FFPA_TARGET") is not None:
        _warn_ffpa_off_this_arch(model)
    windowed = set() if not sliding_flash_enabled() or _window_flash_kernel() is None else windowed_flash_calls(model)
    if not calls and not windowed and not ffpa:  # no graph for a later mode to miss
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    for call in sorted(calls, key=str):
        span = max(call.window or 0, _TILE)
        seq = 2 * span + 3  # past the window and a tile, off the tile edge (the padded path)
        positions = torch.arange(seq, device=device)
        document = positions >= span  # two documents
        mask = (positions[None] <= positions[:, None]) & (document[None] == document[:, None])
        if call.window:
            mask &= positions[:, None] - positions[None] < call.window
        block_masks = row_block_masks(mask[None, None])
        q_shape, k_shape = (1, call.heads, seq, call.head_dim), (1, call.kv_heads, seq, call.head_dim)
        v_shape = (1, call.kv_heads, seq, call.v_head_dim)
        for records_grad in (True, False):
            q = torch.zeros(q_shape, device=device, dtype=dtype, requires_grad=records_grad)
            k = torch.zeros(k_shape, device=device, dtype=dtype, requires_grad=records_grad)
            v = torch.zeros(v_shape, device=device, dtype=dtype, requires_grad=records_grad)
            out = _block_sparse_attention(q, k, v, block_masks, call.scaling)
            if records_grad:
                out.sum().backward()
    for call in sorted(windowed, key=str):
        _warm_windowed_flash(call, device, dtype)
    for call in sorted(ffpa, key=str):
        _warm_ffpa(call, device, dtype)
    _warmed_deterministic = torch.are_deterministic_algorithms_enabled()
    logger.info(
        f"Compiled the {SDPA_FLEX_SLIDING} FlexAttention kernels of {len(calls)} call(s) (training and forward-only), "
        f"ran the windowed flash entry over {len(windowed)}, and warmed FFPA on {len(ffpa)}"
    )


def windowed_flash_calls(model: torch.nn.Module) -> set[AttentionCall]:
    """A Gemma 4 model's sliding calls whose own geometry the flash limit admits, one warm-up per call; another
    family's model warms none, keeping the path the base runs."""
    if not _windowed_flash_is_gemma4_lever(model):
        return set()
    return {
        call
        for call in attention_calls(model)
        if call.window
        and call.softcap is None
        and call.head_dim == call.v_head_dim
        and layer_widths_fit_flash(call.head_dim, call.v_head_dim)
    }


def _warn_ffpa_off_this_arch(model: torch.nn.Module) -> None:
    """One WARNING on the main process where FFPA is installed but this GPU is not the sm_90 its d512 kernels are built
    for, so a run there that keeps the stock path for its 512-wide global layers says so."""
    if is_global_main_process() and ffpa_attention_calls(model):
        major, minor = torch.cuda.get_device_capability()
        logger.warning(
            f"FFPA is off on this GPU (compute capability {major}.{minor}): its d512 kernels are built for sm_90 only. "
            "The 512-wide global layers keep the stock attention path, and the step time has no FFPA gain."
        )


def _decline_windowed_flash_for_the_process(error: Exception) -> None:
    """Turn the windowed flash entry off for the process after it failed at the warm-up: one WARNING, and every later
    sliding call keeps FlexAttention, the path the base takes, instead of the failure raising through model load."""
    global _window_flash_launch_failed
    _window_flash_launch_failed = True
    logger.warning(
        f"Windowed sliding flash is off for this process: its kernel failed at the load-time warm-up "
        f"({type(error).__name__}: {error}). The sliding layers keep FlexAttention, the base's path, and the step "
        "time has no windowed flash gain."
    )


def _warm_windowed_flash(call: AttentionCall, device: torch.device, dtype: torch.dtype) -> None:
    """One two-document row past the window, trained and forward only, the shapes a run's first long call then hits.
    A build that cannot launch on this GPU (FA2 compiled for another arch) turns the entry off for the process."""
    if _window_flash_launch_failed:
        return
    span = call.window
    seq = 2 * span + 3
    cu_seqlens = torch.tensor([0, span, seq], dtype=torch.int32, device=device)
    scale = call.head_dim**-0.5 if call.scaling is None else call.scaling
    shapes = (
        (1, call.heads, seq, call.head_dim),
        (1, call.kv_heads, seq, call.head_dim),
        (1, call.kv_heads, seq, call.v_head_dim),
    )
    try:
        for records_grad in (True, False):
            query, key, value = (
                torch.zeros(shape, device=device, dtype=dtype, requires_grad=records_grad) for shape in shapes
            )
            out = _windowed_flash_attention(query, key, value, cu_seqlens, span, scale)
            if records_grad:
                out.sum().backward()
    except Exception as error:  # a build with no kernel image for this GPU, or one that refuses the shape
        _decline_windowed_flash_for_the_process(error)


def reject_full_determinism_after_warmup(full_determinism: bool) -> None:
    """Call before ``Trainer.__init__`` turns it on. Dynamo guards on the mode, so each rank would recompile at its own
    first long masked call while its peers wait in the next collective."""
    if full_determinism and _warmed_deterministic is False:
        raise ValueError(
            f"full_determinism: true cannot run with the {SDPA_FLEX_SLIDING} attention this model was built with: "
            "its FlexAttention graphs were compiled at load without deterministic mode, which full_determinism "
            "turns on afterwards, so each rank would recompile them at its own first long masked call while its "
            "peers wait in the next collective (a DeepEP dispatch times out). Set HALO_FLEX_SLIDING=0 to build "
            "the model on plain SDPA, or drop full_determinism."
        )
