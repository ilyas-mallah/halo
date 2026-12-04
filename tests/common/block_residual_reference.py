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
# masking and the two BLOCK_HIDDEN tiles of 128; 33 and 129 are odd widths; 2 and 4 queries are unseen query counts.
SHAPES = (
    (2, 3, 64, 3),
    (1, 0, 64, 1),
    (2, 8, 128, 3),
    (4, 2, 130, 3),
    (2, 7, 256, 1),
    (1, 1, 32, 1),
    (2, 3, 129, 4),
    (2, 2, 33, 2),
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
    actual is zero too, so the zero-block case's empty block gradient does not raise."""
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
    gradient = torch.empty(1, hidden)
    cast(JITFunction, block_residual._block_residual_dquery_kernel)[(1, 1)](
        blocks, partial, rstd, dscores, gradient, positions, hidden, 1, 1, 1.0, BLOCK_HIDDEN=hidden, BLOCK_SLOTS=16
    )
    expected = torch.full_like(gradient, terms.double().sum().item())
    return _differences("long query sum", (("query gradient", gradient, expected),))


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
