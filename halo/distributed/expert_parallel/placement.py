"""Fit an EP slot permutation from routing loads and move the corresponding expert rows."""

from __future__ import annotations

import os
from collections.abc import Sequence
from math import ceil

import torch
import torch.distributed as dist

# Number of warm-up steps whose routing loads are gathered to fit a per layer table; 0 keeps the contiguous layout.
ENV_WARMUP = "HALO_EP_PLACEMENT_WARMUP"
_GIB = 1024**3


def placement_memory_plan(
    width: int, rows: int, total: int, peak_reserved: int, external: int, exchange: int
) -> tuple[bool, int, int]:
    """Return admission, predicted device pressure and its limit in bytes for GPT-OSS 20B EP8."""
    limit = total * 95 // 100
    if min(width, rows, total) <= 0:
        return False, 0, limit
    # Stock A/B peaks: 23.8 and 98.6 GiB at 1024 and 16384 tokens per rank. Reserve slack reached 18.1 GiB.
    tokens = width * rows
    stock = max(38 * _GIB + tokens * 5 * 1024**2, peak_reserved)
    # Placement added 11.2 GiB allocated at 16384 tokens per rank. Bank exchange is independent of tokens.
    predicted = stock + external + tokens * ceil(11.2 * _GIB / 16384) + exchange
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
