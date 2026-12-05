"""Inkling 2's block attention residual for one to four queries as one Triton program per token.
The forward reads a token's stacked states in two passes (norm sums and query dots, then the weighted output) and keeps
three fp32 scalars per slot. The closed form backward reads them in two passes (gradient dots, then every gradient
written once) and takes the query gradient from the same read, with no fp32 stack. ``HALO_INKLING2_ONE_QUERY_READ``
turns it off with a false value, on by default; the eager chain stays the fallback."""

from __future__ import annotations

import functools
from typing import cast

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.runtime.errors import TritonError
from triton.runtime.jit import JITFunction

from halo.env import env_flag
from halo.kernels.block_residual import _MAX_SLOTS, _NORM_EPS, _shape_message

# What a launch raises when the kernel cannot compile, assemble or fit on a card; the patched forward falls back loudly.
KERNEL_FAILURE = TritonError

# Elements of one program's ``[tokens, slots, hidden tile]`` product held at once.
_TILE_ELEMENTS = 4096
_MAX_HIDDEN_TILE = 256
_MIN_HIDDEN_TILE = 32
_MAX_HIDDEN = 8192
# Feature tiles one loop iteration repeats: a divisor of the tile count at most this, so every unrolled body is whole.
_UNROLL = 3
# The forward runs one program per token. The backward holds this many tokens in one program, so the query gradient
# stages one ``[queries, hidden]`` row per group instead of per token.
_FORWARD_TOKENS = 1
_BACKWARD_TOKENS = 1
_NUM_WARPS = 2
# One query reads reduce over the features once per program rather than once per tile; off until a probe shows it faster.
_DEFERRED_REDUCTION = False


@functools.cache
def one_query_read_enabled() -> bool:
    """Whether ``HALO_INKLING2_ONE_QUERY_READ`` routes one query block reads to this kernel."""
    return env_flag("HALO_INKLING2_ONE_QUERY_READ", True)


def read_shape_message(block_states: torch.Tensor, partial: torch.Tensor, query: torch.Tensor) -> str | None:
    """The first reason this kernel cannot take these tensors, or ``None``. A one query read stores its query as
    ``[hidden]``, which is read as one row."""
    if query.dim() == 1:
        query = query.unsqueeze(0)
    message = _shape_message(block_states, partial, query)
    if message is not None:
        return message
    if block_states.shape[-1] > _MAX_HIDDEN:
        return f"a read of {block_states.shape[-1]} features is wider than the {_MAX_HIDDEN} the kernel unrolls"
    return None


def supports_fused_block_residual_read(
    block_states: torch.Tensor, partial_block_states: torch.Tensor, query: torch.Tensor
) -> bool:
    """``True`` when the kernel may take these exact CUDA tensors; any other shape keeps the eager chain."""
    return block_states.is_cuda and read_shape_message(block_states, partial_block_states, query) is None


def _hidden_tile(tokens: int, slots_pad: int, queries: int, hidden: int) -> int:
    """The feature tile that keeps one program's ``[tokens, slots, queries, tile]`` product at ``_TILE_ELEMENTS``, a power
    of two: every query adds a coefficient column the registers must hold."""
    tile = _TILE_ELEMENTS // (tokens * slots_pad * queries)
    tile = min(tile, _MAX_HIDDEN_TILE, cast(int, triton.next_power_of_2(hidden)))
    return max(_MIN_HIDDEN_TILE, 1 << (tile.bit_length() - 1))


def _unroll(tiles: int) -> int:
    """The largest divisor of ``tiles`` not above ``_UNROLL``."""
    return max(factor for factor in range(1, min(_UNROLL, tiles) + 1) if tiles % factor == 0)


@triton.jit
def _load_states(blocks_ptr, partial_ptr, tokens, slot_offs, cols, token_in, blocks, HIDDEN: tl.constexpr):
    """One ``[tokens, slots, features]`` tile in fp32: the finished blocks fill the first ``blocks`` slots and the
    partial state the next. Each load is masked to its own slots, so no byte is read twice."""
    token3 = tokens[:, None, None]
    slot3 = slot_offs[None, :, None]
    col3 = cols[None, None, :]
    live = token_in[:, None, None] & (col3 < HIDDEN)
    from_blocks = tl.load(
        blocks_ptr + (token3 * blocks + slot3) * HIDDEN + col3, mask=live & (slot3 < blocks), other=0.0
    )
    # ``slot3 * 0`` spreads the partial row's address over the slot axis, so pointer and mask share one shape.
    from_partial = tl.load(partial_ptr + token3 * HIDDEN + col3 + slot3 * 0, mask=live & (slot3 == blocks), other=0.0)
    return from_blocks.to(tl.float32) + from_partial.to(tl.float32)


@triton.jit
def _query_column(values, query_offs, which):
    """Column ``which`` of a ``[tokens, slots, queries]`` tensor as ``[tokens, slots]``."""
    return tl.sum(tl.where(query_offs[None, None, :] == which, values, 0.0), axis=2)


@triton.jit(do_not_specialize=["positions", "blocks"])
def _block_residual_read_fwd_kernel(
    blocks_ptr,
    partial_ptr,
    query_ptr,
    out_ptr,
    rstd_ptr,
    weights_ptr,
    dots_ptr,
    positions,
    blocks,
    scale,
    eps,
    HIDDEN: tl.constexpr,
    BLOCK_HIDDEN: tl.constexpr,
    TILES: tl.constexpr,
    UNROLL: tl.constexpr,
    TOKENS: tl.constexpr,
    BLOCK_SLOTS: tl.constexpr,
    QUERIES: tl.constexpr,
    BLOCK_QUERIES: tl.constexpr,
    DEFER: tl.constexpr,
):
    tl.static_assert(not DEFER or QUERIES == 1)
    tokens = tl.program_id(0).to(tl.int64) * TOKENS + tl.arange(0, TOKENS)
    token_in = tokens < positions
    slots = blocks + 1
    slot_offs = tl.arange(0, BLOCK_SLOTS)
    query_offs = tl.arange(0, BLOCK_QUERIES)
    slot_in = slot_offs < slots

    # Pass one: the squared norm of every slot and each slot's dot with every query. With DEFER (one query) the products
    # stay elementwise across the feature loop and the feature axis is reduced once after it, not once per tile.
    if DEFER:
        square_acc = tl.zeros((TOKENS, BLOCK_SLOTS, BLOCK_HIDDEN), dtype=tl.float32)
        dot_acc = tl.zeros((TOKENS, BLOCK_SLOTS, BLOCK_HIDDEN), dtype=tl.float32)
        for tile in tl.range(0, TILES, loop_unroll_factor=UNROLL):
            cols = tile * BLOCK_HIDDEN + tl.arange(0, BLOCK_HIDDEN)
            x = _load_states(blocks_ptr, partial_ptr, tokens, slot_offs, cols, token_in, blocks, HIDDEN)
            query = tl.load(query_ptr + cols, mask=cols < HIDDEN, other=0.0).to(tl.float32)
            square_acc += x * x
            dot_acc += x * query[None, None, :]
        squares = tl.sum(square_acc, axis=2)
        dots = tl.where(query_offs[None, None, :] == 0, tl.sum(dot_acc, axis=2)[:, :, None], 0.0)
    else:
        squares = tl.zeros((TOKENS, BLOCK_SLOTS), dtype=tl.float32)
        dots = tl.zeros((TOKENS, BLOCK_SLOTS, BLOCK_QUERIES), dtype=tl.float32)
        for tile in tl.range(0, TILES, loop_unroll_factor=UNROLL):
            cols = tile * BLOCK_HIDDEN + tl.arange(0, BLOCK_HIDDEN)
            x = _load_states(blocks_ptr, partial_ptr, tokens, slot_offs, cols, token_in, blocks, HIDDEN)
            squares += tl.sum(x * x, axis=2)
            for q in tl.static_range(QUERIES):
                query = tl.load(query_ptr + q * HIDDEN + cols, mask=cols < HIDDEN, other=0.0).to(tl.float32)
                dot = tl.sum(x * query[None, None, :], axis=2)
                dots += tl.where(query_offs[None, None, :] == q, dot[:, :, None], 0.0)

    # The logit is ``scale * rstd * (query . x)``, the norm factor moved out of the dot; a masked slot reads -inf.
    rstd = tl.rsqrt(squares / HIDDEN + eps)
    logits = tl.where(slot_in[None, :, None], dots * (rstd * scale)[:, :, None], float("-inf"))
    maxima = tl.max(logits, axis=1)
    exponentials = tl.exp(logits - maxima[:, None, :])
    weights = exponentials / tl.sum(exponentials, axis=1)[:, None, :]

    live = token_in[:, None] & slot_in[None, :]
    tl.store(rstd_ptr + tokens[:, None] * slots + slot_offs[None, :], rstd, mask=live)
    stat_offs = (tokens[:, None, None] * slots + slot_offs[None, :, None]) * QUERIES + query_offs[None, None, :]
    stat_mask = live[:, :, None] & (query_offs[None, None, :] < QUERIES)
    tl.store(weights_ptr + stat_offs, weights, mask=stat_mask)
    tl.store(dots_ptr + stat_offs, dots, mask=stat_mask)

    # Pass two: ``out = sum_slots (weight * rstd) * x``, one feature tile at a time.
    coefficients = weights * rstd[:, :, None]
    for tile in tl.range(0, TILES, loop_unroll_factor=UNROLL):
        cols = tile * BLOCK_HIDDEN + tl.arange(0, BLOCK_HIDDEN)
        x = _load_states(blocks_ptr, partial_ptr, tokens, slot_offs, cols, token_in, blocks, HIDDEN)
        for q in tl.static_range(QUERIES):
            out = tl.sum(x * _query_column(coefficients, query_offs, q)[:, :, None], axis=1)
            tl.store(
                out_ptr + (tokens[:, None] * QUERIES + q) * HIDDEN + cols[None, :],
                out,
                mask=token_in[:, None] & (cols[None, :] < HIDDEN),
            )


@triton.jit(do_not_specialize=["positions", "blocks"])
def _block_residual_read_bwd_kernel(
    blocks_ptr,
    partial_ptr,
    query_ptr,
    grad_ptr,
    rstd_ptr,
    weights_ptr,
    dots_ptr,
    dblocks_ptr,
    dpartial_ptr,
    dquery_partials_ptr,
    positions,
    blocks,
    scale,
    HIDDEN: tl.constexpr,
    BLOCK_HIDDEN: tl.constexpr,
    TILES: tl.constexpr,
    UNROLL: tl.constexpr,
    TOKENS: tl.constexpr,
    BLOCK_SLOTS: tl.constexpr,
    QUERIES: tl.constexpr,
    BLOCK_QUERIES: tl.constexpr,
    NEEDS_QUERY_GRAD: tl.constexpr,
    DEFER: tl.constexpr,
):
    tl.static_assert(not DEFER or QUERIES == 1)
    group = tl.program_id(0).to(tl.int64)
    tokens = group * TOKENS + tl.arange(0, TOKENS)
    token_in = tokens < positions
    slots = blocks + 1
    slot_offs = tl.arange(0, BLOCK_SLOTS)
    query_offs = tl.arange(0, BLOCK_QUERIES)
    slot_in = slot_offs < slots

    live = token_in[:, None] & slot_in[None, :]
    rstd = tl.load(rstd_ptr + tokens[:, None] * slots + slot_offs[None, :], mask=live, other=0.0)
    stat_offs = (tokens[:, None, None] * slots + slot_offs[None, :, None]) * QUERIES + query_offs[None, None, :]
    stat_mask = live[:, :, None] & (query_offs[None, None, :] < QUERIES)
    weights = tl.load(weights_ptr + stat_offs, mask=stat_mask, other=0.0)
    dots = tl.load(dots_ptr + stat_offs, mask=stat_mask, other=0.0)

    # Pass one: ``e = grad . x`` for every slot and query, the only feature reduction the gradient needs (once after the
    # loop with DEFER, as in the forward).
    if DEFER:
        grad_acc = tl.zeros((TOKENS, BLOCK_SLOTS, BLOCK_HIDDEN), dtype=tl.float32)
        for tile in tl.range(0, TILES, loop_unroll_factor=UNROLL):
            cols = tile * BLOCK_HIDDEN + tl.arange(0, BLOCK_HIDDEN)
            x = _load_states(blocks_ptr, partial_ptr, tokens, slot_offs, cols, token_in, blocks, HIDDEN)
            grad = tl.load(
                grad_ptr + tokens[:, None] * HIDDEN + cols[None, :],
                mask=token_in[:, None] & (cols[None, :] < HIDDEN),
                other=0.0,
            ).to(tl.float32)
            grad_acc += x * grad[:, None, :]
        grad_dots = tl.where(query_offs[None, None, :] == 0, tl.sum(grad_acc, axis=2)[:, :, None], 0.0)
    else:
        grad_dots = tl.zeros((TOKENS, BLOCK_SLOTS, BLOCK_QUERIES), dtype=tl.float32)
        for tile in tl.range(0, TILES, loop_unroll_factor=UNROLL):
            cols = tile * BLOCK_HIDDEN + tl.arange(0, BLOCK_HIDDEN)
            x = _load_states(blocks_ptr, partial_ptr, tokens, slot_offs, cols, token_in, blocks, HIDDEN)
            for q in tl.static_range(QUERIES):
                grad = tl.load(
                    grad_ptr + (tokens[:, None] * QUERIES + q) * HIDDEN + cols[None, :],
                    mask=token_in[:, None] & (cols[None, :] < HIDDEN),
                    other=0.0,
                ).to(tl.float32)
                dot = tl.sum(x * grad[:, None, :], axis=2)
                grad_dots += tl.where(query_offs[None, None, :] == q, dot[:, :, None], 0.0)

    # ``dx = alpha * grad + beta * query + gamma * x`` per slot and query, three scalars each.
    rstd3 = rstd[:, :, None]
    projected = grad_dots * rstd3
    mean_projected = tl.sum(weights * projected, axis=1)
    dlogits = weights * (projected - mean_projected[:, None, :])
    alpha = rstd3 * weights
    beta = scale * rstd3 * dlogits
    gamma = -(rstd * rstd * rstd) / HIDDEN * tl.sum(weights * grad_dots + scale * dlogits * dots, axis=2)

    # Pass two: every gradient written once, and the group's share of the query gradient from the same read.
    for tile in tl.range(0, TILES, loop_unroll_factor=UNROLL):
        cols = tile * BLOCK_HIDDEN + tl.arange(0, BLOCK_HIDDEN)
        col_in = cols < HIDDEN
        x = _load_states(blocks_ptr, partial_ptr, tokens, slot_offs, cols, token_in, blocks, HIDDEN)
        dx = gamma[:, :, None] * x
        for q in tl.static_range(QUERIES):
            grad = tl.load(
                grad_ptr + (tokens[:, None] * QUERIES + q) * HIDDEN + cols[None, :],
                mask=token_in[:, None] & col_in[None, :],
                other=0.0,
            ).to(tl.float32)
            query = tl.load(query_ptr + q * HIDDEN + cols, mask=col_in, other=0.0).to(tl.float32)
            beta_q = _query_column(beta, query_offs, q)
            dx += _query_column(alpha, query_offs, q)[:, :, None] * grad[:, None, :]
            dx += beta_q[:, :, None] * query[None, None, :]
            if NEEDS_QUERY_GRAD:
                share = tl.sum(tl.sum(x * beta_q[:, :, None], axis=1), axis=0)
                tl.store(dquery_partials_ptr + (group * QUERIES + q) * HIDDEN + cols, share, mask=col_in)
        token3 = tokens[:, None, None]
        slot3 = slot_offs[None, :, None]
        col3 = cols[None, None, :]
        row = token_in[:, None, None] & (col3 < HIDDEN)
        tl.store(
            dblocks_ptr + (token3 * blocks + slot3) * HIDDEN + col3,
            dx.to(dblocks_ptr.dtype.element_ty),
            mask=row & (slot3 < blocks),
        )
        tl.store(
            dpartial_ptr + token3 * HIDDEN + col3 + slot3 * 0,
            dx.to(dpartial_ptr.dtype.element_ty),
            mask=row & (slot3 == blocks),
        )


class _FusedBlockResidualRead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, block_states, partial, query):
        blocks = block_states.shape[-2]
        hidden = block_states.shape[-1]
        num_queries = query.shape[0]
        block_states = block_states.contiguous()
        partial = partial.contiguous()
        query = query.contiguous()
        positions = partial.numel() // hidden
        slots = blocks + 1
        slots_pad = cast(int, triton.next_power_of_2(slots))
        device = block_states.device
        out = torch.empty((*block_states.shape[:-2], num_queries, hidden), device=device, dtype=torch.float32)
        rstd = torch.empty((positions, slots), device=device, dtype=torch.float32)
        weights = torch.empty((positions, slots, num_queries), device=device, dtype=torch.float32)
        dots = torch.empty_like(weights)
        defer = _DEFERRED_REDUCTION and num_queries == 1
        forward_tile = _hidden_tile(_FORWARD_TOKENS, slots_pad, num_queries, hidden)
        forward_tiles = triton.cdiv(hidden, forward_tile)
        cast(JITFunction, _block_residual_read_fwd_kernel)[(triton.cdiv(positions, _FORWARD_TOKENS),)](
            block_states,
            partial,
            query,
            out,
            rstd,
            weights,
            dots,
            positions,
            blocks,
            float(hidden**-0.5),
            _NORM_EPS,
            HIDDEN=hidden,
            BLOCK_HIDDEN=forward_tile,
            TILES=forward_tiles,
            UNROLL=_unroll(forward_tiles),
            TOKENS=_FORWARD_TOKENS,
            BLOCK_SLOTS=slots_pad,
            QUERIES=num_queries,
            BLOCK_QUERIES=cast(int, triton.next_power_of_2(num_queries)),
            DEFER=defer,
            num_warps=_NUM_WARPS,
        )
        ctx.defer = defer
        ctx.save_for_backward(block_states, partial, query, rstd, weights, dots)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        block_states, partial, query, rstd, weights, dots = ctx.saved_tensors
        blocks = block_states.shape[-2]
        hidden = block_states.shape[-1]
        num_queries = query.shape[0]
        positions = partial.numel() // hidden
        slots_pad = cast(int, triton.next_power_of_2(blocks + 1))
        groups = triton.cdiv(positions, _BACKWARD_TOKENS)
        backward_tile = _hidden_tile(_BACKWARD_TOKENS, slots_pad, num_queries, hidden)
        backward_tiles = triton.cdiv(hidden, backward_tile)
        needs_query_grad = ctx.needs_input_grad[2]
        dblocks = torch.empty_like(block_states)
        dpartial = torch.empty_like(partial)
        partials = torch.empty(
            (groups, num_queries, hidden) if needs_query_grad else (1,),
            device=block_states.device,
            dtype=torch.float32,
        )
        cast(JITFunction, _block_residual_read_bwd_kernel)[(groups,)](
            block_states,
            partial,
            query,
            grad_out.contiguous(),
            rstd,
            weights,
            dots,
            dblocks,
            dpartial,
            partials,
            positions,
            blocks,
            float(hidden**-0.5),
            HIDDEN=hidden,
            BLOCK_HIDDEN=backward_tile,
            TILES=backward_tiles,
            UNROLL=_unroll(backward_tiles),
            TOKENS=_BACKWARD_TOKENS,
            BLOCK_SLOTS=slots_pad,
            QUERIES=num_queries,
            BLOCK_QUERIES=cast(int, triton.next_power_of_2(num_queries)),
            NEEDS_QUERY_GRAD=needs_query_grad,
            DEFER=ctx.defer,
            num_warps=_NUM_WARPS,
        )
        dquery = partials.sum(0).to(query.dtype) if needs_query_grad else None
        return dblocks, dpartial, dquery


def fused_block_residual_read(
    block_states: torch.Tensor, partial_block_states: torch.Tensor, query: torch.Tensor
) -> torch.Tensor:
    """The block attention residual of one to four queries as one launch per token, in fp32 as ``[..., queries,
    hidden]``.

    With ``s`` the unweighted-normed stacked states, ``w`` the softmax over the slots of ``s @ query.T / sqrt(hidden)``,
    the output is ``w.T @ s``. The backward is the closed form ``dx = alpha * grad + beta * query + gamma * x`` per
    slot, equal to autograd of the eager chain. ``query`` is ``[queries, hidden]`` or one row ``[hidden]``.
    """
    message = read_shape_message(block_states, partial_block_states, query)
    if message is not None:
        raise ValueError(message)
    return _FusedBlockResidualRead.apply(block_states, partial_block_states, query.reshape(-1, query.shape[-1]))


def warm_fused_block_residual_read_kernels(
    device: torch.device, x_dtype: torch.dtype, hidden: int, num_queries: int
) -> None:
    """Compile the forward and backward at every slot tile one width and query count reaches: the slot axis is a
    power of two, so finished-block counts of 0, 1, 3 and 7 stand for the tiles of 1, 2, 4 and 8 slots, and 8 for 16.
    The decoder hands the finished blocks in the run dtype and the partial state in fp32; the position and block counts
    are not specialized, so one compile serves every length."""
    for blocks in (0, 1, 3, 7, _MAX_SLOTS // 2):
        block_states = torch.zeros(2, blocks, hidden, dtype=x_dtype, device=device, requires_grad=True)
        partial = torch.zeros(2, hidden, dtype=torch.float32, device=device, requires_grad=True)
        query = torch.zeros(num_queries, hidden, dtype=torch.float32, device=device, requires_grad=True)
        out = fused_block_residual_read(block_states, partial, query)
        torch.autograd.grad(out.sum(), (block_states, partial, query))


__all__ = [
    "KERNEL_FAILURE",
    "fused_block_residual_read",
    "one_query_read_enabled",
    "read_shape_message",
    "supports_fused_block_residual_read",
    "warm_fused_block_residual_read_kernels",
]
