"""Fit an EP slot permutation from routing loads, move the matching expert rows, and plan the memory it costs."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.distributed as dist

from halo.env import env_flag, env_int

# Number of warm-up steps whose routing loads are gathered to fit a per layer table; 0 keeps the contiguous layout.
ENV_WARMUP = "HALO_EP_PLACEMENT_WARMUP"
# Off unless set: at the fit step, one extra forward without gradients on that step's own batch before the move and one
# after, so the log carries the loss both ways. A placement moves no weight a forward reads, so the two agree.
ENV_PROBE = "HALO_EP_PLACEMENT_PROBE"
# The share of the card a placed rank may be predicted to hold; the gpt-oss row's tightest measured fit was 94.1.
CAPACITY_PERCENT = 95


def placement_warmup_steps() -> int:
    """The warm-up window ``HALO_EP_PLACEMENT_WARMUP`` names; 0, unset or malformed means the lever is off."""
    return max(0, env_int(ENV_WARMUP, 0))


def placement_probe_enabled() -> bool:
    return env_flag(ENV_PROBE, False)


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


def place_keeping_rows(loads: Sequence[float], ep_size: int) -> tuple[int, ...]:
    """``slot -> original expert id`` with every expert kept in its own local row: expert ``e`` lands in row
    ``e % per_rank`` of some rank, so a rank holds one expert of each such class. The optimizer's stochastic rounding
    keys an element's noise by its offset in the local shard, so an expert that keeps its row keeps its noise and a
    placement changes no rounding. Within a class the heaviest expert goes to the rank that has carried the least, the
    next heaviest to the next, and the classes with the widest spread go first, so what a wide class leaves unbalanced
    the narrow ones even out. Ties go to the lower index."""
    num_experts = len(loads)
    if num_experts % ep_size != 0:
        raise ValueError(f"expert count ({num_experts}) must divide by ep_size ({ep_size})")
    per = num_experts // ep_size

    def spread(row: int) -> float:
        members = [loads[row + per * rank] for rank in range(ep_size)]
        return max(members) - min(members)

    carried = [0.0] * ep_size
    placed = [0] * num_experts
    for row in sorted(range(per), key=lambda row: (-spread(row), row)):
        members = sorted(range(ep_size), key=lambda rank: (-loads[row + per * rank], rank))
        ranks = sorted(range(ep_size), key=lambda rank: (carried[rank], rank))
        for member, rank in zip(members, ranks, strict=True):
            placed[rank * per + row] = row + per * member
            carried[rank] += loads[row + per * member]
    return tuple(placed)


def match_blocks_to_ranks(row: tuple[int, ...], loads: Sequence[float], carried: list[float]) -> tuple[int, ...]:
    """``row`` with its rank blocks handed to ranks by the load carried from earlier layers: the heaviest block to the
    rank that has carried the least; a block moves whole, so every expert keeps its local row. A layer's busiest block is unchanged, so its compute is too; a rank saves the
    activations of every layer, so this keeps its sum over layers flat where a fixed order of blocks piles the busy
    ones on rank 0. ``carried`` (one running total a rank) is updated in place. Ties go to the lower index."""
    ep_size = len(carried)
    per = len(row) // ep_size
    blocks = [row[index * per : (index + 1) * per] for index in range(ep_size)]
    block_loads = [sum(loads[expert] for expert in block) for block in blocks]
    heaviest_first = sorted(range(ep_size), key=lambda index: (-block_loads[index], index))
    least_carried = sorted(range(ep_size), key=lambda rank: (carried[rank], rank))
    placed: list[tuple[int, ...]] = [()] * ep_size
    for index, rank in zip(heaviest_first, least_carried, strict=True):
        placed[rank] = blocks[index]
        carried[rank] += block_loads[index]
    return tuple(expert for block in placed for expert in block)


def block_totals(row: Sequence[int], loads: Sequence[float], ep_size: int) -> list[float]:
    """The load each rank holds under ``row`` (``slot -> expert id``); the contiguous layout is ``range(len(row))``."""
    per = len(row) // ep_size
    return [sum(loads[expert] for expert in row[rank * per : (rank + 1) * per]) for rank in range(ep_size)]


@dataclass(frozen=True)
class MemoryReading:
    """What one rank measures at the fit step, in bytes, and what the run declared."""

    total: int  # device capacity
    peak_reserved: int  # torch's reserved peak: the footprint of the warm-up steps, allocator slack included
    external: int  # device memory held outside torch's allocator (context, NCCL, DeepEP buffers)
    static: int  # this rank's weights, gradients and optimizer state
    exchange: int  # the one time move's transient: four copies of the largest tensor it sends
    tokens_seen: int  # the most tokens one forward of the warm-up steps carried
    tokens_declared: int  # what a forward may carry, from the declared row length and batch; 0 when unknown


def placement_memory_plan(reading: MemoryReading, stock_load: float, placed_load: float) -> tuple[bool, int, int, str]:
    """``(admitted, predicted bytes, limit bytes, why not)``. The hot rank's footprint already sits in the measured
    reserved peak, so the plan adds only what placement changes: the activations follow the load a rank carries summed
    over its layers (``placed_load`` over ``stock_load``), the forward may carry more tokens than the warm-up saw, and
    the move holds a few copies of one bank. Everything past ``static`` is taken as load proportional, which
    over counts, and it is read off the reserved peak because a training loop that resets the allocated peak every step
    leaves nothing to read at the fit. No input names a model or a benchmark row."""
    limit = reading.total * CAPACITY_PERCENT // 100
    if min(reading.total, reading.peak_reserved) <= 0:
        return False, 0, limit, "no device memory reading"
    if reading.tokens_declared <= 0:
        return (
            False,
            0,
            limit,
            "the declared forward size is unknown, so a longer input than the warm-up saw is unbounded",
        )
    if reading.tokens_seen <= 0:
        return False, 0, limit, "the warm-up carried no tokens"
    if stock_load <= 0 or placed_load < 0:
        return False, 0, limit, "no routing load was recorded"
    scale = max(1.0, reading.tokens_declared / reading.tokens_seen)
    growth = max(0.0, placed_load / stock_load - 1.0)
    activation = max(0, reading.peak_reserved - reading.static)
    predicted = (
        reading.peak_reserved + int(activation * (scale * (1.0 + growth) - 1.0)) + reading.external + reading.exchange
    )
    if predicted >= limit:
        return False, predicted, limit, f"predicted {predicted} bytes reaches the limit of {limit} bytes"
    return True, predicted, limit, ""


class ExpertPlacement:
    """One layer's row, resolved for this rank: the routed id to slot map, and the container rows its slots hold."""

    def __init__(self, row: tuple[int, ...], ep_size: int):
        if sorted(row) != list(range(len(row))) or len(row) % ep_size:
            raise ValueError("Expert placement must permute all expert IDs across equal rank blocks.")
        self.ep_size = ep_size
        self.experts_per_rank = len(row) // ep_size
        self._row = torch.tensor(row, dtype=torch.long, device="cpu")
        # Routed (original) id -> placement slot, so the router's id space never moves. The last entry maps -1 to -1.
        self._slots = self._row.argsort()
        self._table = torch.cat((self._slots, self._slots.new_full((1,), -1)))
        self._device_tables: dict[torch.device, torch.Tensor] = {}

    def slot_ids(self, ids: torch.Tensor) -> torch.Tensor:
        """The placement slots of the routed ``ids``: the one gather a layer's forward pays. A ``-1`` stays ``-1``."""
        table = self._device_tables.get(ids.device)
        if table is None:
            table = self._device_tables[ids.device] = self._table.to(ids.device)
        return table[ids]

    def canonical_order(self) -> torch.Tensor:
        """For each expert id, the slot that holds it: indexes a tensor gathered in slot order into id order."""
        return self._slots

    def local_rows(self, first_slot: int) -> tuple[int, ...]:
        """The original ids the slots from ``first_slot`` on hold, in slot order: this rank's experts."""
        return tuple(self._row[first_slot : first_slot + self.experts_per_rank].tolist())

    def row(self) -> tuple[int, ...]:
        return tuple(self._row.tolist())

    def inverse(self) -> ExpertPlacement:
        return ExpertPlacement(tuple(self._slots.tolist()), self.ep_size)

    def exchange(self, tensor: torch.Tensor, start: int, group: dist.ProcessGroup | None) -> torch.Tensor:
        """The rows this rank's slots hold, gathered from the ranks that hold them now with one expert-axis all to
        all. ``tensor`` is this rank's block of rows ``[start, start + experts_per_rank)`` of the layout the call
        moves away from; the result is its block of the layout this placement names."""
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
