"""Inkling 2's fused block attention residual under Triton's interpreter on CPU, against the eager fp32 chain the GPU
test holds it to: the forward and the block states', partial state's and query's gradients at one and three queries,
no finished block, the full eight-block stack, a non-power-of-two width and a width over 128 (two tiles). Imported only
by a process that set ``TRITON_INTERPRET=1`` before ``halo.kernels.block_residual``."""

from __future__ import annotations

import math
from typing import cast

import torch
from triton.runtime.jit import JITFunction

from halo.kernels import block_residual
from halo.kernels.block_residual import fused_block_attention_residual

# The GPU test's fp32 bound: the only difference is the reduction order over the features and the positions.
_FP32 = 1e-6
# (positions, blocks, hidden, num_queries). The zero-block case runs the partial-only softmax; 129, 130 and 256 span the
# masking and the two BLOCK_HIDDEN tiles of 128; 33 and 129 are odd widths; 2 and 4 queries are unseen query counts; 20
# positions split the query gradient's reduction over more than one chunk, and 40 positions at 130 wide take three chunks
# over two feature tiles.
SHAPES = (
    (2, 3, 64, 3),
    (1, 0, 64, 1),
    (2, 8, 128, 3),
    (4, 2, 130, 3),
    (2, 7, 256, 1),
    (1, 1, 32, 1),
    (2, 3, 129, 4),
    (2, 2, 33, 2),
    (20, 3, 64, 2),
    (40, 3, 130, 2),
)


def _eager(block_states: torch.Tensor, partial: torch.Tensor, query: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The patch's eager chain: cat, fp32 cast, the unweighted norm, the two matmuls and the block softmax."""
    stacked = torch.cat([block_states, partial.unsqueeze(-2)], dim=-2).float()
    hidden = stacked.shape[-1]
    s = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + 1e-6)
    q = query.float().view(-1, hidden)
    weights = (s @ q.T * hidden**-0.5).softmax(dim=-2)
    return (weights.transpose(-1, -2) @ s).unbind(-2)


def _rel_err(actual: torch.Tensor, reference: torch.Tensor) -> float:
    """Relative Frobenius error, but a zero-norm reference (an empty or all-zero gradient) reads as zero error when the
    actual is zero too, so the zero-block case's empty block gradient does not raise. A non-finite actual is an infinite
    error, so a NaN read past a buffer's end fails the bound."""
    if not torch.isfinite(actual).all():
        return math.inf
    numberator = (actual.double() - reference.double()).norm().item()
    denominator = reference.double().norm().item()
    return numberator / denominator if denominator > 0 else (0.0 if numberator == 0 else math.inf)


def _differences(label: str, pairs: tuple[tuple[str, torch.Tensor, torch.Tensor], ...]) -> list[str]:
    return [
        f"{label}: {name} differs from the eager chain by {error:.2e} (bound {_FP32:.0e})"
        for name, actual, reference in pairs
        if (error := _rel_err(actual, reference)) > _FP32
    ]


def _inputs(positions: int, blocks: int, hidden: int, num_queries: int, seed: int) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator().manual_seed(seed)
    return (
        torch.randn(positions, blocks, hidden, generator=generator),
        torch.randn(positions, hidden, generator=generator),
        torch.randn(num_queries, hidden, generator=generator),
    )


def _grads(positions: int, hidden: int, num_queries: int, seed: int) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return [torch.randn(positions, hidden, generator=generator) for _ in range(num_queries)]


def _label(positions: int, blocks: int, hidden: int, num_queries: int) -> str:
    return f"{positions}x{blocks}x{hidden} q{num_queries}"


def _forward_and_gradients(positions: int, blocks: int, hidden: int, num_queries: int) -> tuple[tuple, tuple]:
    block_states, partial, query = _inputs(positions, blocks, hidden, num_queries, 11)
    grads = _grads(positions, hidden, num_queries, 12)

    got_block = block_states.clone().requires_grad_(True)
    got_partial = partial.clone().requires_grad_(True)
    got_query = query.clone().requires_grad_(True)
    got = fused_block_attention_residual(got_block, got_partial, got_query)
    got_grads = torch.autograd.grad(got, (got_block, got_partial, got_query), grads)

    ref_block = block_states.clone().requires_grad_(True)
    ref_partial = partial.clone().requires_grad_(True)
    ref_query = query.clone().requires_grad_(True)
    reference = _eager(ref_block, ref_partial, ref_query)
    ref_grads = torch.autograd.grad(reference, (ref_block, ref_partial, ref_query), grads)

    return (
        (torch.stack(got), *got_grads),
        (torch.stack(reference), *ref_grads),
    )


def forward_findings(positions: int, blocks: int, hidden: int, num_queries: int) -> list[str]:
    """Empty when the fused forward matches the eager chain within ``_FP32``."""
    (got, _, _, _), (reference, _, _, _) = _forward_and_gradients(positions, blocks, hidden, num_queries)
    return _differences(_label(positions, blocks, hidden, num_queries), (("forward", got, reference),))


def gradient_findings(positions: int, blocks: int, hidden: int, num_queries: int) -> list[str]:
    """Empty when the fused block, partial and query gradients match the eager chain's within ``_FP32``."""
    (_, got_block, got_partial, got_query), (_, ref_block, ref_partial, ref_query) = _forward_and_gradients(
        positions, blocks, hidden, num_queries
    )
    return _differences(
        _label(positions, blocks, hidden, num_queries),
        (
            ("block gradient", got_block, ref_block),
            ("partial gradient", got_partial, ref_partial),
            ("query gradient", got_query, ref_query),
        ),
    )


def _query_gradient(blocks, partial, rstd, dscores, positions, hidden, num_queries, scale=1.0) -> torch.Tensor:
    """The query gradient as the backward forms it: one launch over chunks of positions, one over their partials. The
    partials buffer is a view of a NaN-filled one a reduce tile longer, so a reduce that reads past the chunks shows."""
    grid = block_residual._query_grid(positions, hidden, num_queries)
    padded = torch.full((grid[2] + block_residual._QUERY_REDUCE_BLOCK, num_queries, hidden), math.nan)
    partials = padded[: grid[2]]
    gradient = torch.empty(num_queries, hidden)
    cast(JITFunction, block_residual._block_residual_dquery_partial_kernel)[grid](
        blocks,
        partial,
        rstd,
        dscores,
        partials,
        positions,
        hidden,
        blocks.shape[1],
        num_queries,
        scale,
        BLOCK_HIDDEN=block_residual._block(hidden),
        BLOCK_SLOTS=block_residual._MAX_SLOTS,
        QUERY_CHUNK=block_residual._QUERY_CHUNK,
    )
    cast(JITFunction, block_residual._block_residual_dquery_reduce_kernel)[grid[:2]](
        partials,
        gradient,
        grid[2],
        hidden,
        num_queries,
        BLOCK_HIDDEN=block_residual._block(hidden),
        BLOCK_CHUNKS=block_residual._QUERY_REDUCE_BLOCK,
    )
    return gradient


def slot_tile_findings(blocks: int, positions: int = 20, hidden: int = 130, num_queries: int = 3) -> list[str]:
    """Empty when the forward and the three gradients at the call's own slot tile match the old full 16-slot tile within
    ``_FP32``: a masked slot adds an exact zero, only the order of the sum and max tree can move the last bit."""
    right_sized = _forward_and_gradients(positions, blocks, hidden, num_queries)[0]
    original = block_residual._slot_tile
    block_residual._slot_tile = lambda _: block_residual._MAX_SLOTS
    try:
        full = _forward_and_gradients(positions, blocks, hidden, num_queries)[0]
    finally:
        block_residual._slot_tile = original
    names = ("forward", "block gradient", "partial gradient", "query gradient")
    return [
        f"{blocks} blocks: {name} at tile {original(blocks)} differs from tile {block_residual._MAX_SLOTS} by {error:.2e}"
        for name, actual, reference in zip(names, right_sized, full, strict=True)
        if (error := _rel_err(actual, reference)) > _FP32
    ]


def query_accumulation_findings() -> list[str]:
    """Keep contributions below one ULP of the running sum when the large terms cancel."""
    tiny = 2.0**-26
    terms = torch.tensor([1.0, *([tiny] * 8), -1.0])
    positions = terms.numel()
    hidden = 32
    blocks = torch.zeros(positions, 1, hidden)
    partial = torch.ones(positions, hidden)
    rstd = torch.ones(positions, 2)
    dscores = torch.stack((torch.zeros_like(terms), terms), dim=-1).unsqueeze(-1)
    gradient = _query_gradient(blocks, partial, rstd, dscores, positions, hidden, 1)
    expected = torch.full_like(gradient, terms.double().sum().item())
    return _differences("long query sum", (("query gradient", gradient, expected),))


def _nan_tailed(tensor: torch.Tensor, extra: int) -> torch.Tensor:
    """``tensor`` as the head of a buffer ``extra`` rows longer whose tail is NaN."""
    padded = torch.full((tensor.shape[0] + extra, *tensor.shape[1:]), math.nan, dtype=tensor.dtype)
    padded[: tensor.shape[0]] = tensor
    return padded[: tensor.shape[0]]


def query_bounds_findings(positions: int = 20) -> list[str]:
    """At a length that is no multiple of the chunk, every input row past ``positions`` is NaN: the last chunk's clamp
    and the reduce's mask must keep both stages inside their buffers for the gradient to stay finite and exact."""
    hidden, num_queries, chunk = 64, 2, block_residual._QUERY_CHUNK
    generator = torch.Generator().manual_seed(5)
    states = torch.randn(positions, 1, hidden, generator=generator)
    partial = torch.randn(positions, hidden, generator=generator)
    rstd = torch.rand(positions, 2, generator=generator) + 0.5
    dscores = torch.randn(positions, 2, num_queries, generator=generator)
    gradient = _query_gradient(
        _nan_tailed(states, chunk),
        _nan_tailed(partial, chunk),
        _nan_tailed(rstd, chunk),
        _nan_tailed(dscores, chunk),
        positions,
        hidden,
        num_queries,
    )
    stacked = torch.cat([states, partial.unsqueeze(-2)], dim=1)
    expected = torch.einsum("psh,ps,psq->qh", stacked.double(), rstd.double(), dscores.double())
    return _differences("buffer bounds", (("query gradient", gradient, expected),))


def query_summation_findings(positions: int = 4096) -> list[str]:
    """The staged sum against fp64 truth over a whole sequence: the fp32 bound the GPU test holds the gradient to."""
    hidden = 128
    num_queries = 3
    generator = torch.Generator().manual_seed(7)
    states = torch.randn(positions, 1, hidden, generator=generator)
    partial = torch.randn(positions, hidden, generator=generator)
    rstd = torch.rand(positions, 2, generator=generator) + 0.5
    dscores = torch.randn(positions, 2, num_queries, generator=generator)
    gradient = _query_gradient(states, partial, rstd, dscores, positions, hidden, num_queries)
    stacked = torch.cat([states, partial.unsqueeze(-2)], dim=1)
    expected = torch.einsum("psh,ps,psq->qh", stacked.double(), rstd.double(), dscores.double())
    return _differences("long sequence", (("query gradient", gradient, expected),))


def query_single_stage_findings() -> list[str]:
    """A sequence inside one chunk stages no buffer and launches no reduce, and still matches the eager chain.

    The reduce launch is counted by swapping the kernel module attribute the backward reads, so a staged path shows up as
    a finding whether or not the numbers agree. 16 positions is the last length one chunk holds and 17 the first that
    needs two, so both sides of the guard the shortcut is written on are driven.
    """
    launches = []

    class _Counted:
        def __init__(self, kernel):
            self._kernel = kernel

        def __getitem__(self, grid):
            launches.append(grid)
            return self._kernel[grid]

    findings = []
    staged_kernel = block_residual._block_residual_dquery_reduce_kernel
    block_residual._block_residual_dquery_reduce_kernel = _Counted(staged_kernel)
    try:
        for positions, expected_launches in ((8, 0), (16, 0), (17, 1), (40, 1)):
            launches.clear()
            (_, _, _, got_query), (_, _, _, ref_query) = _forward_and_gradients(positions, 3, 64, 2)
            if len(launches) != expected_launches:
                findings.append(
                    f"{positions} positions launched the reduce {len(launches)} times, expected {expected_launches}"
                )
            findings += _differences(f"{positions} positions", (("query gradient", got_query, ref_query),))
    finally:
        block_residual._block_residual_dquery_reduce_kernel = staged_kernel
    return findings


def control_findings() -> list[str]:
    """The comparison on a backward that omits the unweighted norm's mean shift (``dx = rstd * ds`` without the
    ``- x * rstd^3 * mean(ds * x)`` term): the block and partial gradients are each caught by name."""
    positions, blocks, hidden, num_queries = (2, 3, 64, 3)
    block_states, partial, query = _inputs(positions, blocks, hidden, num_queries, 11)
    grads = _grads(positions, hidden, num_queries, 12)

    got_block = block_states.clone().requires_grad_(True)
    got_partial = partial.clone().requires_grad_(True)
    got_query = query.clone().requires_grad_(True)
    got = fused_block_attention_residual(got_block, got_partial, got_query)
    block_grad, partial_grad = torch.autograd.grad(got, (got_block, got_partial), grads)

    # The correct gradient with respect to the normalized states, then scaled by rstd only.
    stacked = torch.cat([block_states, partial.unsqueeze(-2)], dim=-2).float()
    rstd = torch.rsqrt(stacked.square().mean(-1, keepdim=True) + 1e-6)
    s = stacked * rstd
    scale = hidden**-0.5
    weights = (s @ query.float().T * scale).softmax(dim=-2)
    dout = torch.stack(grads, dim=-2)
    dweights = (s.unsqueeze(-2) * dout.unsqueeze(-3)).sum(-1)
    share = (weights * dweights).sum(1, keepdim=True)
    dscores = weights * (dweights - share)
    from_scores = ((dscores * scale).unsqueeze(-1) * query.float()).sum(-2)
    from_output = (weights.unsqueeze(-1) * dout.unsqueeze(-3)).sum(-2)
    wrong = rstd * (from_scores + from_output)
    return _differences(
        "control",
        (
            ("block gradient", block_grad, wrong[:, :blocks]),
            ("partial gradient", partial_grad, wrong[:, blocks]),
        ),
    )
