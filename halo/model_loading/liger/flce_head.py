"""A head's projection, softcap and cross-entropy scored by Liger's fused linear cross-entropy kernel: one call over the
whole row plane, which the operator cuts into row chunks sized by a logits byte budget. Each chunk is a head GEMM and a
Triton kernel that caps in fp32, writes the gradient over the logits and returns the loss, so backward recomputes no
chunk and no ``[T, V]`` plane exists."""

from __future__ import annotations

import inspect
import logging
from dataclasses import dataclass

import torch
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.liger.softcap_head import chunk_rows

logger = logging.getLogger(__name__)

# Transient logits a row chunk may hold; past ``LONG_ROWS`` rows the budget halves, as the whole run's other tensors
# leave less room at the long points.
CHUNK_BUDGET_BYTES = 512 * 1024 * 1024
LONG_CHUNK_BUDGET_BYTES = 256 * 1024 * 1024
LONG_ROWS = 5120


@dataclass(frozen=True)
class FlceScores:
    """The summed cross-entropy over the supervised rows of one call, and the argmax hits and supervised rows."""

    loss_sum: torch.Tensor
    hits: torch.Tensor
    scored: torch.Tensor


def chunk_budget_bytes(total_rows: int) -> int:
    return CHUNK_BUDGET_BYTES if total_rows <= LONG_ROWS else LONG_CHUNK_BUDGET_BYTES


def plan_chunk_mem_const(
    total_rows: int, hidden_size: int, vocab_size: int, element_bytes: int, budget_bytes: int | None = None
) -> int:
    """The largest multiplier whose chunk of ``chunk_rows`` logit rows fits ``budget_bytes``, so the fewest chunks, and
    1, the operator's own floor, when none does. A chunk grows with the multiplier until one row increase remains."""
    budget = chunk_budget_bytes(total_rows) if budget_bytes is None else budget_bytes
    best = 1
    for multiplier in range(1, -(-vocab_size // hidden_size) + 1):
        if chunk_rows(total_rows, hidden_size, vocab_size, multiplier) * vocab_size * element_bytes > budget:
            break
        best = multiplier
    return best


def _takes_chunk_budget() -> bool:
    return "chunk_mem_const" in inspect.signature(liger_fused_linear_cross_entropy).parameters


def kernel_serves(hidden: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether the kernel can score this call: CUDA rows of one dtype, a weight gradient the operator would produce
    (it takes none when the rows do not require one), and an operator that takes the chunk budget."""
    if not hidden.is_cuda or hidden.dtype != weight.dtype:
        return False
    if weight.requires_grad and not hidden.requires_grad:
        return False
    if not _takes_chunk_budget():
        logger.warning(
            "Liger's fused linear cross-entropy takes no chunk_mem_const here, so the head keeps its torch loop."
        )
        return False
    return True


def flce_ce_scores(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    cap: float | None,
    chunk_mem_const: int | None = None,
) -> FlceScores:
    """The fp32 cross-entropy summed over the supervised rows of ``hidden`` ``[T, H]`` and ``targets`` ``[T]``, through
    ``weight`` ``[V, H]`` and the cap, with the weight gradient accumulated in fp32 over the chunks and cast once."""
    rows = hidden.size(0)
    if rows == 0:
        # A rank with no row still owes the backward through whatever produced the hidden states.
        zero = hidden.sum(dtype=torch.float32) * 0.0
        return FlceScores(zero, zero.long(), zero.long())
    budget = chunk_mem_const or plan_chunk_mem_const(rows, hidden.size(-1), weight.size(0), hidden.element_size())
    result = liger_fused_linear_cross_entropy(
        hidden,
        weight,
        targets,
        ignore_index=LABEL_IGNORE_INDEX,
        reduction="sum",
        softcap=cap,
        accum_dtype=torch.float32,
        return_predicted_tokens=True,
        chunk_mem_const=budget,
    )
    supervised = targets != LABEL_IGNORE_INDEX
    return FlceScores(result.loss, ((result.predicted_tokens == targets) & supervised).sum(), supervised.sum())
