"""A head's projection, softcap and cross-entropy scored a row chunk at a time, in the rounded cap mode a BF16 head
runs. Rows are independent and each sees the whole vocabulary, so the chunk budget moves no value."""

from __future__ import annotations

import functools
from dataclasses import dataclass

import torch

from halo.kernels.logprobs import LABEL_IGNORE_INDEX, checkpointed_chunks

# Transient BF16 logits a row chunk may hold, the budget the multiplier is screened against.
CHUNK_BUDGET_BYTES = 512 * 1024 * 1024
# The multipliers screened, widest first: the largest whose chunk fits the budget wins, 1 the fused baseline.
CHUNK_MEM_CONSTS = (8, 4, 2, 1)
# Bytes per element of the BF16 logits plane the budget is measured in.
_PLANE_ELEMENT_BYTES = 2


@dataclass(frozen=True)
class ChunkedScores:
    """The summed cross-entropy and its moment over the supervised rows of one call, and the two row counts."""

    loss_sum: torch.Tensor
    entropy_sum: torch.Tensor
    hits: torch.Tensor
    scored: torch.Tensor


def next_power_of_two(value: int) -> int:
    return 1 << (value - 1).bit_length() if value > 1 else 1


def chunk_rows(total_rows: int, hidden_size: int, vocab_size: int, chunk_mem_const: int = 1) -> int:
    """Liger's planner: ``ceil(V / (C·H))`` rows per chunk-worth of hidden state, then the next power of two of the
    row count that cuts ``total_rows`` into that many chunks, never past ``total_rows``."""
    if chunk_mem_const < 1:
        raise ValueError(f"chunk_mem_const must be a positive integer, got {chunk_mem_const!r}")
    if total_rows <= 0:
        return 0
    row_increase = -(-vocab_size // (chunk_mem_const * hidden_size))
    return min(total_rows, next_power_of_two(-(-total_rows // row_increase)))


def resolve_chunk_mem_const(
    total_rows: int, hidden_size: int, vocab_size: int, budget_bytes: int = CHUNK_BUDGET_BYTES
) -> int:
    """The largest screened multiplier whose BF16 chunk fits ``budget_bytes``, the conservative 1 when none does."""
    for chunk_mem_const in CHUNK_MEM_CONSTS:
        rows = chunk_rows(total_rows, hidden_size, vocab_size, chunk_mem_const)
        if rows * vocab_size * _PLANE_ELEMENT_BYTES <= budget_bytes:
            return chunk_mem_const
    return CHUNK_MEM_CONSTS[-1]


def round_bf16(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor`` on the BF16 grid in its own dtype: the cast boundary a BF16 head rounds at every operation."""
    return tensor if tensor.dtype is torch.bfloat16 else tensor.to(torch.bfloat16).to(tensor.dtype)


def rounded_softcap(logits: torch.Tensor, cap: float) -> torch.Tensor:
    """``round_bf16(c · round_bf16(tanh(round_bf16(z / c))))``, the cap chain of a head that caps in the logit dtype."""
    return round_bf16(round_bf16(torch.tanh(round_bf16(logits / cap))) * cap)


def capped_logits(logits: torch.Tensor, cap: float | None, *, rounded: bool) -> torch.Tensor:
    """``logits`` through the cap in fp32; ``rounded`` reproduces a BF16 head's in-dtype chain, else the cap a Liger
    kernel applies, which keeps fp32 throughout."""
    if cap is None:
        return logits.float()
    return rounded_softcap(logits, cap).float() if rounded else cap * torch.tanh(logits.float() / cap)


def _chunk_scores(
    hidden: torch.Tensor, targets: torch.Tensor, weight: torch.Tensor, cap: float | None, rounded: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cross-entropy, its entropy moment, the argmax hits and the supervised count of one row chunk. The moment is
    detached: it is a metric, not part of the objective."""
    capped = capped_logits(hidden @ weight.t(), cap, rounded=rounded)
    supervised = targets != LABEL_IGNORE_INDEX
    picked = targets.masked_fill(~supervised, 0)
    log_z = torch.logsumexp(capped, dim=-1)
    row_loss = log_z - capped.gather(-1, picked.unsqueeze(-1)).squeeze(-1)
    probabilities = torch.exp(capped - log_z.unsqueeze(-1))
    moment = (log_z - (probabilities * capped).sum(-1)).masked_fill(~supervised, 0.0)
    hits = ((capped.argmax(dim=-1) == picked) & supervised).sum()
    return row_loss.masked_fill(~supervised, 0.0).sum(), moment.detach().sum(), hits, supervised.sum()


def softcapped_ce_scores(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    cap: float | None,
    chunk_mem_const: int = 1,
    rounded: bool = True,
) -> ChunkedScores:
    """The fp32 cross-entropy and entropy summed over the supervised rows of ``hidden`` ``[T, H]`` and ``targets``
    ``[T]``, through ``weight`` ``[V, H]`` and the cap, one row chunk at a time. Every chunk is recomputed in backward,
    so no chunk's plane outlives its own step and no ``[T, V]`` plane is built."""
    rows = hidden.size(0)
    rows_per_chunk = chunk_rows(rows, hidden.size(-1), weight.size(0), chunk_mem_const)
    if rows_per_chunk == 0:
        # A rank with no supervised row still owes the backward through whatever produced the hidden states.
        zero = hidden.sum(dtype=torch.float32) * 0.0
        return ChunkedScores(zero, zero.detach(), zero.long(), zero.long())
    score = functools.partial(_chunk_scores, weight=weight, cap=cap, rounded=rounded)
    loss_sum = hidden.new_zeros((), dtype=torch.float32)
    entropy_sum = loss_sum.detach()
    hits = torch.zeros((), dtype=torch.long, device=hidden.device)
    scored = hits.clone()
    for chunk_loss, chunk_moment, chunk_hits, chunk_scored in checkpointed_chunks(
        score, hidden, targets, chunk_rows=rows_per_chunk
    ):
        loss_sum = loss_sum + chunk_loss.view(())
        entropy_sum = entropy_sum + chunk_moment.view(())
        hits = hits + chunk_hits.view(())
        scored = scored + chunk_scored.view(())
    return ChunkedScores(loss_sum, entropy_sum, hits, scored)
