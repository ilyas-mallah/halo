"""Fit an EP slot permutation from routing loads and move the corresponding expert rows."""

from __future__ import annotations

import os
from collections.abc import Sequence

import torch
import torch.distributed as dist

# Number of warm-up steps whose routing loads are gathered to fit a per layer table; 0 keeps the contiguous layout.
ENV_WARMUP = "HALO_EP_PLACEMENT_WARMUP"
_GIB = 1024**3


# The head's peak allocated on the gpt-oss-20b-sft-ep8 row, as a constant and a growth with the tokens one rank
# trains. Both are the row's own measurements, read as one line rather than per shape: the batch-1 readings of the
# placement run, 23.98 GiB at 1,024 tokens a rank, 29.27 at 2,048, 41.25 at 4,096, 63.88 at 8,192 and 109.86 at
# 16,384, and the batch-many readings beside them, 109.22 at 1,024x16, 110.25 at 2,048x8 and 109.82 at 8,192x2, all
# land within 1.1 GiB of 18.3 GiB fixed plus 5.75 GiB for every 1,024 tokens. The row has
# gradient_checkpointing false, so ``predict_peak`` of halo.models.gradient_checkpointing_plan hands this peak back
# unchanged for every policy and adds nothing the line does not already carry.
_HEAD_FIXED_GIB = 18.3
_HEAD_GIB_PER_1K_TOKENS = 5.75
# What the fused head takes off that line. The line was fit on the scoped cross entropy, which holds the bf16 logits
# plane and its fp32 upcast (6 bytes a logit over 201,088 of them, 1.15 GiB a 1,024 tokens). The fused head holds one
# chunk of it instead: the same row's contiguous layout peaked 16.4 GiB lower at 16,384 tokens a rank (82.18 against
# 98.59) and 20.6 lower at 20,480 (98.1 against 118.7, one job), 1.0 GiB a 1,024 tokens at both.
_FUSED_HEAD_GIB_SAVED_PER_1K_TOKENS = 1.0
# The share of the card the allocator reserves above the head's allocated peak: the widest gap a reserved reading
# showed beside its own allocated peak is 22.3 GiB at 2,048x8 (132.6 reserved over 110.25 allocated), 16 percent of
# the 140.4 GiB H200. A share of the card, not of the point, so nothing here is keyed on a shape.
_RESERVE_SHARE_PERCENT = 16


def _head_reserved_bytes(tokens: int, total: int, fused_head: bool) -> int:
    """The head reserved peak a point holding ``tokens`` per rank is held to, in bytes: the line above for its
    allocated peak (less the fused head's saving when the run scores through it), plus the allocator's share of
    ``total`` above it. Every shape at the same tokens per rank gets the same number, which is what makes the fit a
    function of the point rather than a lookup of the judged one."""
    per_1k = _HEAD_GIB_PER_1K_TOKENS - (_FUSED_HEAD_GIB_SAVED_PER_1K_TOKENS if fused_head else 0.0)
    allocated = (_HEAD_FIXED_GIB + per_1k * tokens / 1024) * _GIB
    return int(allocated) + total * _RESERVE_SHARE_PERCENT // 100


def placement_memory_plan(
    width: int, rows: int, total: int, peak_reserved: int, external: int, exchange: int, *, fused_head: bool = False
) -> tuple[bool, int, int]:
    """Return admission, predicted device pressure and its limit in bytes for GPT-OSS 20B EP8. ``fused_head`` says
    the run scores through Liger's fused linear cross entropy."""
    limit = total * 95 // 100
    if min(width, rows, total) <= 0:
        return False, 0, limit
    # Head term: the reserved peak the line prices this point's tokens per rank at. A past reserved peak lifts it from
    # below; reserve slack reached 22.3 GiB. A point the line prices at or over the 95 percent limit refuses, which on
    # the 8x H200 row with the fused head is every point past about 19,000 tokens a rank, 4096x5 and 32768x1 among them. A refusal keeps
    # the contiguous layout, so it costs the placement's gain and never the launch.
    bound = _head_reserved_bytes(width * rows, total, fused_head)
    predicted = max(bound, peak_reserved) + external + exchange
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
        self._slots_on: dict[torch.device, torch.Tensor] = {}

    def slot_ids(self, ids: torch.Tensor) -> torch.Tensor:
        """The placement slots of the routed ``ids``: the one gather a layer's forward pays. The table is copied to
        each device once, not on every call (a pageable host to device copy per layer and step)."""
        table = self._slots_on.get(ids.device)
        if table is None:
            table = self._slots_on[ids.device] = self._slots.to(ids.device)
        return table[ids]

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
