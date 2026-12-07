"""Fused block attention residual for Inkling 2's ``Inkling2BlockAttentionResidual``: the eager cat, fp32 cast,
unweighted norm, block matmuls and block softmax as one Triton kernel pair per position, with an analytic backward
that returns the block, partial and query gradients. The query gradient sums each chunk of positions in one launch and
the chunks' partials in a second, so no program walks the sequence. Shape and device gates live on
``supports_fused_block_attention_residual``; the eager chain stays the fallback."""

from __future__ import annotations

from typing import cast

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.runtime.jit import JITFunction

# The finished blocks of Inkling-2-Small's 48 layers in blocks of 6 peak at 8, so 9 stacked states; the tile is a power
# of two as ``tl.arange`` takes, and a call's own tile is the power of two over its slots (``_slot_tile``).
_MAX_SLOTS = 16
# One and three queries cover the attention and MLP inputs and the full layer's q/k/v.
_MAX_QUERIES = 4
# One program's hidden columns.
_MAX_BLOCK = 128

# The unweighted norm's epsilon, as ``Inkling2UnweightedRMSNorm`` ships it.
_NORM_EPS = 1e-6

# The positions one program reduces in the query gradient's first stage: short enough that a launch fills the
# multiprocessors with independent programs instead of one program walking the sequence.
_QUERY_CHUNK = 16
# The chunk-partials one program reduces in the second stage's tile.
_QUERY_REDUCE_BLOCK = 32


def _block(hidden: int) -> int:
    return min(_MAX_BLOCK, cast(int, triton.next_power_of_2(hidden)))


def _slot_tile(blocks: int) -> int:
    """The finished blocks and the partial state, padded to a power of two: a masked row adds an exact zero."""
    return cast(int, triton.next_power_of_2(blocks + 1))


def _query_grid(positions: int, hidden: int, num_queries: int) -> tuple[int, int, int]:
    """The query gradient's first-stage launch: one program per query, feature tile and chunk of positions, so the
    contributed positions spread over the multiprocessors instead of one program serializing them."""
    return (
        num_queries,
        cast(int, triton.cdiv(hidden, _block(hidden))),
        cast(int, triton.cdiv(positions, _QUERY_CHUNK)),
    )


def _shape_message(block_states: torch.Tensor, partial: torch.Tensor, query: torch.Tensor) -> str | None:
    """The first reason the fused kernels cannot take these tensors, or ``None`` when every shape sits inside their tiles."""
    if block_states.dim() < 2:
        return f"block states of shape {tuple(block_states.shape)} have no finished-block axis"
    blocks = block_states.shape[-2]
    hidden = block_states.shape[-1]
    if hidden < 1:
        return f"block states of shape {tuple(block_states.shape)} have no features"
    if blocks + 1 > _MAX_SLOTS:
        return f"an attention residual reads at most {_MAX_SLOTS - 1} finished blocks, got {blocks}"
    expected_partial = (*block_states.shape[:-2], hidden)
    if partial.shape != expected_partial:
        return (
            f"partial states of shape {tuple(partial.shape)} do not match the block states' {tuple(expected_partial)}"
        )
    if query.dim() != 2 or query.shape[1] != hidden:
        return f"queries of shape {tuple(query.shape)} do not read {hidden} features"
    if query.shape[0] < 1 or query.shape[0] > _MAX_QUERIES:
        return f"an attention residual reads at most {_MAX_QUERIES} queries, got {query.shape[0]}"
    return None


def _require(block_states: torch.Tensor, partial: torch.Tensor, query: torch.Tensor) -> None:
    message = _shape_message(block_states, partial, query)
    if message is not None:
        raise ValueError(message)


def _shape_supported(block_states: torch.Tensor, partial: torch.Tensor, query: torch.Tensor) -> bool:
    """``True`` when the fused kernels' tiles hold these tensors, without regard to device."""
    return _shape_message(block_states, partial, query) is None


@triton.jit
def _block_residual_fwd_kernel(
    blocks_ptr,
    partial_ptr,
    query_ptr,
    out_ptr,
    rstd_ptr,
    weights_ptr,
    positions,
    hidden,
    blocks,
    num_queries,
    scale,
    eps,
    BLOCK_HIDDEN: tl.constexpr,
    BLOCK_SLOTS: tl.constexpr,
    BLOCK_QUERIES: tl.constexpr,
):
    p = tl.program_id(0).to(tl.int64)
    slots = blocks + 1
    slot_offs = tl.arange(0, BLOCK_SLOTS)
    query_offs = tl.arange(0, BLOCK_QUERIES)
    slot_in = slot_offs < slots
    query_in = query_offs < num_queries
    pbase = p * blocks
    # The finished blocks fill the first ``blocks`` rows of the tile; the last row is the partial state.
    block_mask = slot_offs < blocks

    # Pass one: the unweighted norm, ``rstd = rsqrt(mean(x^2) + eps)`` per stacked state.
    squares = tl.zeros((BLOCK_SLOTS,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_HIDDEN):
        cols = start + tl.arange(0, BLOCK_HIDDEN)
        col_in = cols < hidden
        x_blocks = tl.load(
            blocks_ptr + (pbase + slot_offs[:, None]) * hidden + cols[None, :],
            mask=block_mask[:, None] & col_in[None, :],
            other=0.0,
        ).to(tl.float32)
        partial = tl.load(partial_ptr + p * hidden + cols, mask=col_in, other=0.0).to(tl.float32)
        x = tl.where(slot_offs[:, None] == blocks, partial[None, :], x_blocks)
        squares += tl.sum(x * x, axis=1)
    rstd = tl.rsqrt(squares / hidden + eps)
    tl.store(rstd_ptr + p * slots + slot_offs, rstd, mask=slot_in)

    # Pass two: the scores ``s @ query.T * scale``, summed over the features per position.
    scores = tl.zeros((BLOCK_SLOTS, BLOCK_QUERIES), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_HIDDEN):
        cols = start + tl.arange(0, BLOCK_HIDDEN)
        col_in = cols < hidden
        x_blocks = tl.load(
            blocks_ptr + (pbase + slot_offs[:, None]) * hidden + cols[None, :],
            mask=block_mask[:, None] & col_in[None, :],
            other=0.0,
        ).to(tl.float32)
        partial = tl.load(partial_ptr + p * hidden + cols, mask=col_in, other=0.0).to(tl.float32)
        x = tl.where(slot_offs[:, None] == blocks, partial[None, :], x_blocks)
        s = x * rstd[:, None]
        q = tl.load(
            query_ptr + query_offs[:, None] * hidden + cols[None, :],
            mask=query_in[:, None] & col_in[None, :],
            other=0.0,
        ).to(tl.float32)
        scores += tl.sum(s[:, None, :] * q[None, :, :], axis=2)
    scores = scores * scale

    # Softmax over the stacked states: masked rows read -inf so their share is zero.
    valid_scores = tl.where(slot_in[:, None] & query_in[None, :], scores, float("-inf"))
    maxima = tl.max(valid_scores, axis=0)
    exponentials = tl.exp(valid_scores - maxima[None, :])
    weights = exponentials / tl.sum(exponentials, axis=0)[None, :]
    tl.store(
        weights_ptr + p * slots * num_queries + slot_offs[:, None] * num_queries + query_offs[None, :],
        weights,
        mask=slot_in[:, None] & query_in[None, :],
    )

    # Pass three: the output ``weights.T @ s``, one feature tile per iteration.
    for start in range(0, hidden, BLOCK_HIDDEN):
        cols = start + tl.arange(0, BLOCK_HIDDEN)
        col_in = cols < hidden
        x_blocks = tl.load(
            blocks_ptr + (pbase + slot_offs[:, None]) * hidden + cols[None, :],
            mask=block_mask[:, None] & col_in[None, :],
            other=0.0,
        ).to(tl.float32)
        partial = tl.load(partial_ptr + p * hidden + cols, mask=col_in, other=0.0).to(tl.float32)
        x = tl.where(slot_offs[:, None] == blocks, partial[None, :], x_blocks)
        s = x * rstd[:, None]
        out = tl.sum(weights[:, :, None] * s[:, None, :], axis=0)
        tl.store(
            out_ptr + p * num_queries * hidden + query_offs[:, None] * hidden + cols[None, :],
            out,
            mask=query_in[:, None] & col_in[None, :],
        )


@triton.jit
def _block_residual_bwd_kernel(
    blocks_ptr,
    partial_ptr,
    query_ptr,
    grad_ptr,
    rstd_ptr,
    weights_ptr,
    dscores_ptr,
    dblocks_ptr,
    dpartial_ptr,
    positions,
    hidden,
    blocks,
    num_queries,
    scale,
    eps,
    BLOCK_HIDDEN: tl.constexpr,
    BLOCK_SLOTS: tl.constexpr,
    BLOCK_QUERIES: tl.constexpr,
):
    p = tl.program_id(0).to(tl.int64)
    slots = blocks + 1
    slot_offs = tl.arange(0, BLOCK_SLOTS)
    query_offs = tl.arange(0, BLOCK_QUERIES)
    slot_in = slot_offs < slots
    query_in = query_offs < num_queries
    pbase = p * blocks
    block_mask = slot_offs < blocks

    rstd = tl.load(rstd_ptr + p * slots + slot_offs, mask=slot_in, other=0.0)
    weights = tl.load(
        weights_ptr + p * slots * num_queries + slot_offs[:, None] * num_queries + query_offs[None, :],
        mask=slot_in[:, None] & query_in[None, :],
        other=0.0,
    )

    # ``dweights[b, q] = sum_h s[b, h] * dout[q, h]``, a full-feature reduction first.
    dweights = tl.zeros((BLOCK_SLOTS, BLOCK_QUERIES), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_HIDDEN):
        cols = start + tl.arange(0, BLOCK_HIDDEN)
        col_in = cols < hidden
        x_blocks = tl.load(
            blocks_ptr + (pbase + slot_offs[:, None]) * hidden + cols[None, :],
            mask=block_mask[:, None] & col_in[None, :],
            other=0.0,
        ).to(tl.float32)
        partial = tl.load(partial_ptr + p * hidden + cols, mask=col_in, other=0.0).to(tl.float32)
        x = tl.where(slot_offs[:, None] == blocks, partial[None, :], x_blocks)
        s = x * rstd[:, None]
        grad = tl.load(
            grad_ptr + p * num_queries * hidden + query_offs[:, None] * hidden + cols[None, :],
            mask=query_in[:, None] & col_in[None, :],
            other=0.0,
        ).to(tl.float32)
        dweights += tl.sum(s[:, None, :] * grad[None, :, :], axis=2)

    # Softmax backward: ``dscores = weights * (dweights - sum_blk(weights * dweights))``.
    share = tl.sum(weights * dweights, axis=0)
    dscores = weights * (dweights - share[None, :])
    tl.store(
        dscores_ptr + p * slots * num_queries + slot_offs[:, None] * num_queries + query_offs[None, :],
        dscores,
        mask=slot_in[:, None] & query_in[None, :],
    )

    # ``ds[b, h] = sum_q dscores[b, q] * scale * query[q, h] + sum_q weights[b, q] * dout[q, h]``, then the norm's
    # ``sum_h ds * x`` reduction.
    # Keep queries on the last axis in both passes so Triton does not lower the sums to TF32 dots.
    norm_dot = tl.zeros((BLOCK_SLOTS,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_HIDDEN):
        cols = start + tl.arange(0, BLOCK_HIDDEN)
        col_in = cols < hidden
        x_blocks = tl.load(
            blocks_ptr + (pbase + slot_offs[:, None]) * hidden + cols[None, :],
            mask=block_mask[:, None] & col_in[None, :],
            other=0.0,
        ).to(tl.float32)
        partial = tl.load(partial_ptr + p * hidden + cols, mask=col_in, other=0.0).to(tl.float32)
        x = tl.where(slot_offs[:, None] == blocks, partial[None, :], x_blocks)
        s = x * rstd[:, None]
        grad = tl.load(
            grad_ptr + p * num_queries * hidden + query_offs[:, None] * hidden + cols[None, :],
            mask=query_in[:, None] & col_in[None, :],
            other=0.0,
        ).to(tl.float32)
        q_tile = tl.load(
            query_ptr + query_offs[:, None] * hidden + cols[None, :],
            mask=query_in[:, None] & col_in[None, :],
            other=0.0,
        ).to(tl.float32)
        from_scores = tl.sum((dscores * scale)[:, None, :] * tl.trans(q_tile)[None, :, :], axis=2)
        from_output = tl.sum(weights[:, None, :] * tl.trans(grad)[None, :, :], axis=2)
        ds = from_scores + from_output
        norm_dot += tl.sum(ds * x, axis=1)

    # Feature pass: write the norm's gradient into the block states and the partial state.
    coefficient = rstd * rstd * rstd * norm_dot / hidden
    for start in range(0, hidden, BLOCK_HIDDEN):
        cols = start + tl.arange(0, BLOCK_HIDDEN)
        col_in = cols < hidden
        x_blocks = tl.load(
            blocks_ptr + (pbase + slot_offs[:, None]) * hidden + cols[None, :],
            mask=block_mask[:, None] & col_in[None, :],
            other=0.0,
        ).to(tl.float32)
        partial = tl.load(partial_ptr + p * hidden + cols, mask=col_in, other=0.0).to(tl.float32)
        x = tl.where(slot_offs[:, None] == blocks, partial[None, :], x_blocks)
        s = x * rstd[:, None]
        grad = tl.load(
            grad_ptr + p * num_queries * hidden + query_offs[:, None] * hidden + cols[None, :],
            mask=query_in[:, None] & col_in[None, :],
            other=0.0,
        ).to(tl.float32)
        q_tile = tl.load(
            query_ptr + query_offs[:, None] * hidden + cols[None, :],
            mask=query_in[:, None] & col_in[None, :],
            other=0.0,
        ).to(tl.float32)
        from_scores = tl.sum((dscores * scale)[:, None, :] * tl.trans(q_tile)[None, :, :], axis=2)
        from_output = tl.sum(weights[:, None, :] * tl.trans(grad)[None, :, :], axis=2)
        ds = from_scores + from_output
        dx = rstd[:, None] * ds - x * coefficient[:, None]
        tl.store(
            dblocks_ptr + (pbase + slot_offs[:, None]) * hidden + cols[None, :],
            dx.to(dblocks_ptr.dtype.element_ty),
            mask=block_mask[:, None] & col_in[None, :],
        )
        dpartial = tl.sum(tl.where(slot_offs[:, None] == blocks, dx, 0.0), axis=0)
        tl.store(dpartial_ptr + p * hidden + cols, dpartial.to(dpartial_ptr.dtype.element_ty), mask=col_in)


@triton.jit
def _block_residual_dquery_partial_kernel(
    blocks_ptr,
    partial_ptr,
    rstd_ptr,
    dscores_ptr,
    partials_ptr,
    positions,
    hidden,
    blocks,
    num_queries,
    scale,
    BLOCK_HIDDEN: tl.constexpr,
    BLOCK_SLOTS: tl.constexpr,
    QUERY_CHUNK: tl.constexpr,
):
    slot_offs = tl.arange(0, BLOCK_SLOTS)
    query = tl.program_id(0)
    tile = tl.program_id(1)
    # int64, as the forward and block backward index: ``positions * blocks * hidden`` passes int32 at long packed rows.
    chunk = tl.program_id(2).to(tl.int64)
    cols = tile * BLOCK_HIDDEN + tl.arange(0, BLOCK_HIDDEN)
    col_in = cols < hidden
    slots = blocks + 1
    block_mask = slot_offs < blocks
    first = chunk * QUERY_CHUNK
    last = tl.minimum(first + QUERY_CHUNK, positions)
    acc = tl.zeros((BLOCK_HIDDEN,), dtype=tl.float32)
    correction = tl.zeros((BLOCK_HIDDEN,), dtype=tl.float32)
    for p in range(first, last):
        rstd = tl.load(rstd_ptr + p * slots + slot_offs, mask=slot_offs < slots, other=0.0)
        pbase = p * blocks
        x_blocks = tl.load(
            blocks_ptr + (pbase + slot_offs[:, None]) * hidden + cols[None, :],
            mask=block_mask[:, None] & col_in[None, :],
            other=0.0,
        ).to(tl.float32)
        partial = tl.load(partial_ptr + p * hidden + cols, mask=col_in, other=0.0).to(tl.float32)
        x = tl.where(slot_offs[:, None] == blocks, partial[None, :], x_blocks)
        dscores = tl.load(
            dscores_ptr + (p * slots + slot_offs) * num_queries + query,
            mask=slot_offs < slots,
            other=0.0,
        )
        # Compensate for rounding over the chunk's positions.
        contribution = tl.sum((x * rstd[:, None]) * dscores[:, None], axis=0) - correction
        updated = acc + contribution
        correction = (updated - acc) - contribution
        acc = updated
    acc = acc * scale
    tl.store(partials_ptr + (chunk * num_queries + query) * hidden + cols, acc, mask=col_in)


@triton.jit
def _block_residual_dquery_reduce_kernel(
    partials_ptr,
    dquery_ptr,
    chunks,
    hidden,
    num_queries,
    BLOCK_HIDDEN: tl.constexpr,
    BLOCK_CHUNKS: tl.constexpr,
):
    query = tl.program_id(0)
    tile = tl.program_id(1)
    cols = tile * BLOCK_HIDDEN + tl.arange(0, BLOCK_HIDDEN)
    col_in = cols < hidden
    chunk_offs = tl.arange(0, BLOCK_CHUNKS)
    total = tl.zeros((BLOCK_HIDDEN,), dtype=tl.float32)
    for start in range(0, chunks, BLOCK_CHUNKS):
        rows = start + chunk_offs
        partials = tl.load(
            partials_ptr + (rows[:, None] * num_queries + query) * hidden + cols[None, :],
            mask=(rows < chunks)[:, None] & col_in[None, :],
            other=0.0,
        )
        # A plain fp32 sum of the compensated chunk partials: about twice one compensated chain's error, inside 1e-6.
        total += tl.sum(partials, axis=0)
    tl.store(dquery_ptr + query * hidden + cols, total, mask=col_in)


class _FusedBlockAttentionResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, block_states, partial, query):
        _require(block_states, partial, query)
        blocks = block_states.shape[-2]
        hidden = block_states.shape[-1]
        num_queries = query.shape[0]
        leading = block_states.shape[:-2]
        block_states = block_states.contiguous()
        partial = partial.contiguous()
        query = query.contiguous()
        positions = partial.numel() // hidden
        slots = blocks + 1
        out = torch.empty((*leading, num_queries, hidden), device=block_states.device, dtype=torch.float32)
        rstd = torch.empty((positions, slots), device=block_states.device, dtype=torch.float32)
        weights = torch.empty((positions, slots, num_queries), device=block_states.device, dtype=torch.float32)
        cast(JITFunction, _block_residual_fwd_kernel)[(positions,)](
            block_states,
            partial,
            query,
            out,
            rstd,
            weights,
            positions,
            hidden,
            blocks,
            num_queries,
            float(hidden**-0.5),
            _NORM_EPS,
            BLOCK_HIDDEN=_block(hidden),
            BLOCK_SLOTS=_slot_tile(blocks),
            BLOCK_QUERIES=_MAX_QUERIES,
        )
        ctx.save_for_backward(block_states, partial, query, rstd, weights)
        ctx.blocks = blocks
        ctx.hidden = hidden
        ctx.num_queries = num_queries
        ctx.positions = positions
        return tuple(out.unbind(-2))

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_outputs):
        block_states, partial, query, rstd, weights = ctx.saved_tensors
        blocks = ctx.blocks
        hidden = ctx.hidden
        num_queries = ctx.num_queries
        positions = ctx.positions
        grad_out = torch.stack(list(grad_outputs), dim=-2).contiguous()
        dblocks = torch.empty_like(block_states)
        dpartial = torch.empty_like(partial)
        dscores = torch.empty((positions, blocks + 1, num_queries), device=block_states.device, dtype=torch.float32)
        cast(JITFunction, _block_residual_bwd_kernel)[(positions,)](
            block_states,
            partial,
            query,
            grad_out,
            rstd,
            weights,
            dscores,
            dblocks,
            dpartial,
            positions,
            hidden,
            blocks,
            num_queries,
            float(hidden**-0.5),
            _NORM_EPS,
            BLOCK_HIDDEN=_block(hidden),
            BLOCK_SLOTS=_slot_tile(blocks),
            BLOCK_QUERIES=_MAX_QUERIES,
        )
        dquery = None
        if ctx.needs_input_grad[2]:
            dquery = torch.empty_like(query)
            grid = _query_grid(positions, hidden, num_queries)
            # One chunk writes its sum where the gradient goes: the first stage's index is
            # ``(chunk * num_queries + query) * hidden``, so ``chunk == 0`` lands on ``dquery``'s own row, and the sum of
            # one row is that row. A sequence inside one chunk therefore stages no buffer and launches no reduce.
            single_stage = grid[2] == 1 and dquery.dtype == torch.float32
            partials = (
                dquery
                if single_stage
                else torch.empty((grid[2], num_queries, hidden), device=block_states.device, dtype=torch.float32)
            )
            cast(JITFunction, _block_residual_dquery_partial_kernel)[grid](
                block_states,
                partial,
                rstd,
                dscores,
                partials,
                positions,
                hidden,
                blocks,
                num_queries,
                float(hidden**-0.5),
                BLOCK_HIDDEN=_block(hidden),
                BLOCK_SLOTS=_slot_tile(blocks),
                QUERY_CHUNK=_QUERY_CHUNK,
            )
            if not single_stage:
                cast(JITFunction, _block_residual_dquery_reduce_kernel)[grid[:2]](
                    partials,
                    dquery,
                    grid[2],
                    hidden,
                    num_queries,
                    BLOCK_HIDDEN=_block(hidden),
                    BLOCK_CHUNKS=_QUERY_REDUCE_BLOCK,
                )
        return dblocks, dpartial, dquery


def supports_fused_block_attention_residual(
    block_states: torch.Tensor, partial_block_states: torch.Tensor, query: torch.Tensor
) -> bool:
    """``True`` only when the fused kernels are safe for these exact tensors, so the patched forward may take them in
    place of the eager chain. CUDA only, and every shape must stay inside the kernels' tiles: the finished blocks plus the
    partial state within ``_MAX_SLOTS``, the query count within ``_MAX_QUERIES``, the partial state matching the block
    states' leading shape and the query reading the block states' hidden width. Any other shape returns ``False`` and
    keeps the eager chain, so an unseen shape never raises through the fused path."""
    if not block_states.is_cuda:
        return False
    return _shape_supported(block_states, partial_block_states, query)


def fused_block_attention_residual(
    block_states: torch.Tensor, partial_block_states: torch.Tensor, query: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """The block attention residual of Inkling 2's patch as one launch per position, stored in fp32.

    With ``s`` the fp32 unweighted-normed stacked states, ``w`` the softmax over the finished blocks of
    ``s @ query.T / sqrt(hidden)``, the output is ``w.T @ s``, one tensor per query. The analytic backward returns the
    block states', the partial state's and the query's gradients, equal to upstream's autograd of the eager chain.
    """
    return _FusedBlockAttentionResidual.apply(block_states, partial_block_states, query)


def warm_fused_block_attention_residual_kernels(
    device: torch.device, x_dtype: torch.dtype, hidden: int, blocks: int, num_queries: int
) -> None:
    """Compile the forward, both backward kernels and both query-gradient stages at one width, block count and query
    count."""
    options = {"device": device, "requires_grad": True}
    block_states = torch.zeros(2, blocks, hidden, dtype=x_dtype, **options)
    partial = torch.zeros(2, hidden, dtype=x_dtype, **options)
    query = torch.zeros(num_queries, hidden, dtype=torch.float32, **options)
    out = fused_block_attention_residual(block_states, partial, query)
    torch.autograd.grad(torch.cat(list(out)).sum(), (block_states, partial, query))
