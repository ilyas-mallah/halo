"""Fit an EP slot permutation from routing loads and move the corresponding expert rows."""

from __future__ import annotations

import os
from collections.abc import Sequence

import torch
import torch.distributed as dist

# Number of warm-up steps whose routing loads are gathered to fit a per layer table; 0 keeps the contiguous layout.
ENV_WARMUP = "HALO_EP_PLACEMENT_WARMUP"
_GIB = 1024**3


# Measured placement head reserved peaks of the gpt-oss-20b-sft-ep8 row, keyed by shape: 24.0 GiB at 1024x1 and
# 123.2 at 8192x2 (the A/B fits), 132.6 at 2048x8 (94.1 percent of the 141 GiB card, the tightest measured fit), and
# the 4096x5 OOM (three of three repeats against a base fit of one of three at 118.7 GiB), whose reserved has no
# reading, so the shape is refused.
_HEAD_MEASURED_GIB = ((1024, 1, 24.0), (8192, 2, 123.2), (2048, 8, 132.6), (4096, 5, None))
# The pessimistic reserved bound an unmeasured shape takes, keyed by tokens per rank and ascending: 24.0 GiB at 1,024
# and 132.6 up to 16,384 (the largest measured fit). A point past the last fit has no reserved upper bound and refuses.
_HEAD_TOKEN_BOUND_GIB = ((1024, 24.0), (16384, 132.6))


def _head_bound(width: int, rows: int) -> float | None:
    """The head reserved a point is held to, in GiB. A measured shape stands at its own reserved or OOM; an
    unmeasured shape takes the pessimistic bound of the nearest measured anchor at or above its tokens, and a point
    past the last measured fit has no reserved upper bound, so the plan refuses it."""
    for known_width, known_rows, peak in _HEAD_MEASURED_GIB:
        if (known_width, known_rows) == (width, rows):
            return peak
    tokens = width * rows
    for known, peak in _HEAD_TOKEN_BOUND_GIB:
        if tokens <= known:
            return peak
    return None


def placement_memory_plan(
    width: int, rows: int, total: int, peak_reserved: int, external: int, exchange: int
) -> tuple[bool, int, int]:
    """Return admission, predicted device pressure and its limit in bytes for GPT-OSS 20B EP8."""
    limit = total * 95 // 100
    if min(width, rows, total) <= 0:
        return False, 0, limit
    # Head term: the measured reserved bound at the point's shape. A past reserved peak lifts it from below; reserve
    # slack reached 18.1 GiB. The measured fits peak at 132.6 of 141 GiB (94.1 percent), so the 95 percent line keeps
    # that whole margin on the card and refuses every point at or past the measured OOM.
    bound = _head_bound(width, rows)
    if bound is None:
        return False, total, limit
    predicted = max(int(bound * _GIB), peak_reserved) + external + exchange
    return predicted < limit, predicted, limit


def placement_warmup_steps() -> int:
    """The warm-up window ``HALO_EP_PLACEMENT_WARMUP`` names; 0 or unset means the lever is off."""
    return max(0, int(os.environ.get(ENV_WARMUP, "0")))


def place_greedily(loads: Sequence[float], ep_size: int) -> tuple[int, ...]:
    """``slot -> original expert id``: the busiest expert goes to the lightest rank, one expert a rank each round so
    every rank stays within one of the others, and a rank's experts keep their original id order inside its block of
    slots. The contiguous layout is the same loads split into blocks of id, so both busiest-over-mean figures come off
    one measurement. ``loads`` is one nonnegative per expert."""
    num_experts = len(loads)
    if num_experts % ep_size != 0:
        raise ValueError(f"expert count ({num_experts}) must divide by ep_size ({ep_size})")
    per = num_experts // ep_size
    held, carried = [[] for _ in range(ep_size)], [0.0] * ep_size
    todo = sorted(range(num_experts), key=loads.__getitem__, reverse=True)
    while todo:
        for rank in sorted(range(ep_size), key=carried.__getitem__):
            if len(held[rank]) < per and todo:
                expert = todo.pop(0)
                held[rank].append(expert)
                carried[rank] += loads[expert]
    return tuple(expert for rank in held for expert in sorted(rank))


class ExpertPlacement:
    """One block's row, resolved for this rank: the routed id to slot map, and the container rows its slots hold."""

    def __init__(self, row: tuple[int, ...], ep_size: int):
        if sorted(row) != list(range(len(row))) or len(row) % ep_size:
            raise ValueError("Expert placement must permute all expert IDs across equal rank blocks.")
        self.ep_size = ep_size
        self.experts_per_rank = len(row) // ep_size
        self._row = torch.tensor(row, dtype=torch.long, device="cpu")
        # Routed (original) id -> placement slot, so the router's id space never moves.
        self._slots = self._row.argsort()

    def slot_ids(self, ids: torch.Tensor) -> torch.Tensor:
        """The placement slots of the routed ``ids``: the one gather a layer's forward pays."""
        return self._slots.to(ids.device)[ids]

    def local_rows(self, first_slot: int) -> tuple[int, ...]:
        """The original ids the slots from ``first_slot`` on hold, in slot order: this rank's experts."""
        return tuple(self._row[first_slot : first_slot + self.experts_per_rank].tolist())

    def inverse(self) -> ExpertPlacement:
        return ExpertPlacement(tuple(self._slots.tolist()), self.ep_size)

    def exchange(self, tensor: torch.Tensor, start: int, group: dist.ProcessGroup | None) -> torch.Tensor:
        """Gather the rows this rank needs with an expert-axis all-to-all."""
        width = self.experts_per_rank
        local = self._row[start : start + width]
        if self.ep_size == 1:
            return tensor.index_select(0, local.to(tensor.device))
        send_mask = (self._row >= start) & (self._row < start + width)
        send = tensor.index_select(0, (self._row[send_mask] - start).to(tensor.device))
        source_ranks = local // width
        received = torch.empty_like(send)
        dist.all_to_all_single(
            received,
            send,
            source_ranks.bincount(minlength=self.ep_size).tolist(),
            send_mask.view(self.ep_size, width).sum(dim=1).tolist(),
            group=group,
        )
        return received.index_select(0, source_ranks.argsort(stable=True).argsort().to(tensor.device))
