"""Fit an EP slot permutation from routing loads and move the corresponding expert rows."""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence

import torch
import torch.distributed as dist

# Number of warm-up steps whose routing loads are gathered to fit a per layer table; 0 keeps the contiguous layout.
ENV_WARMUP = "HALO_EP_PLACEMENT_WARMUP"
# Which fit lays the table: "lpt" (default, ``place_lpt`` with the rank load carried through the layers) or "greedy" (the
# per layer ``place_greedily`` the earlier head shipped), so one tree runs both arms of an A/B.
ENV_FIT = "HALO_EP_PLACEMENT_FIT"
# Extra GiB per 1,024 tokens subtracted from the gate's head line on top of the measured credits below (0 unless set).
ENV_GATE_CREDIT = "HALO_EP_PLACEMENT_GATE_CREDIT_GIB_PER_1K"
# ``HALO_EP_RECOMPUTE_EXPERT_ACT``: "auto" (default) turns the expert activation recompute on at the placement step only
# where the gate would otherwise refuse or hold a thin margin, "1" always, "0" never.
ENV_RECOMPUTE_EXPERT_ACT = "HALO_EP_RECOMPUTE_EXPERT_ACT"
# Under ``auto``, the GiB a point's predicted pressure must sit under the limit before the recompute stays off.
ENV_RECOMPUTE_AUTO_MARGIN = "HALO_EP_RECOMPUTE_AUTO_MARGIN_GIB"
_RECOMPUTE_AUTO_MARGIN_GIB = 5.0
# "1" copies the slot table to each device once; unset or 0 copies it on every ``slot_ids`` call, as the head does.
ENV_SLOT_CACHE = "HALO_EP_SLOT_TABLE_CACHE"
_GIB = 1024**3
logger = logging.getLogger(__name__)
_warned_modes: set[str] = set()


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
# What the line above gives back per 1,024 tokens, read off the Modal 8x H200 pair at 8192x2 (16,384 tokens a rank, 16
# units of 1,024), peak allocated GiB: the greedy table 93.6, the LPT table 83.4, LPT with the expert activation
# recompute 75.3 (``/modal-final/20261205-062834-gptoss-lab-pair/summary.json``, launches 04, 08, 10).
# The line was fit on greedy tables, so LPT gives back (93.6 - 83.4) / 16 and the recompute a further (83.4 - 75.3) / 16.
# The gate takes 80 percent of each, so a point has to clear the line with the other fifth in hand.
_CREDIT_SAFETY = 0.8
_LPT_PLACEMENT_SAVED_GIB_PER_1K_TOKENS = _CREDIT_SAFETY * (93.6 - 83.4) / 16
_RECOMPUTE_SAVED_GIB_PER_1K_TOKENS = _CREDIT_SAFETY * (83.4 - 75.3) / 16


def _head_reserved_bytes(
    tokens: int, total: int, fused_head: bool, *, lpt: bool = False, recompute: bool = False, held_bytes: int = 0
) -> int:
    """The head reserved peak a point holding ``tokens`` per rank is held to, in bytes: the line above for its
    allocated peak (less the fused head's saving when the run scores through it, the LPT table's when ``lpt`` and the
    expert activation recompute's when ``recompute``), plus ``held_bytes`` the layers keep that the line never held
    (the quack hybrid path's interleaved weights, priced whole with no safety credit), plus the allocator's share of
    ``total`` above it. Every shape at
    the same tokens per rank gets the same number, which is what makes the fit a function of the point rather than a
    lookup of the judged one."""
    per_1k = _HEAD_GIB_PER_1K_TOKENS - (_FUSED_HEAD_GIB_SAVED_PER_1K_TOKENS if fused_head else 0.0)
    per_1k -= _LPT_PLACEMENT_SAVED_GIB_PER_1K_TOKENS if lpt else 0.0
    per_1k -= _RECOMPUTE_SAVED_GIB_PER_1K_TOKENS if recompute else 0.0
    per_1k -= max(0.0, float(os.environ.get(ENV_GATE_CREDIT, "0")))
    allocated = (_HEAD_FIXED_GIB + per_1k * tokens / 1024) * _GIB
    return int(allocated) + max(0, held_bytes) + total * _RESERVE_SHARE_PERCENT // 100


def placement_memory_plan(
    width: int,
    rows: int,
    total: int,
    peak_reserved: int,
    external: int,
    exchange: int,
    *,
    fused_head: bool = False,
    lpt: bool = False,
    recompute: bool = False,
    held_bytes: int = 0,
) -> tuple[bool, int, int]:
    """Return admission, predicted device pressure and its limit in bytes for GPT-OSS 20B EP8. ``fused_head`` says
    the run scores through Liger's fused linear cross entropy, ``lpt`` that the table is fitted by ``place_lpt``,
    ``recompute`` that the layers recompute the expert GLU output in backward and ``held_bytes`` what the active quack
    hybrid layers hold for backward on top of the head (:meth:`EPGptOssMoELayer.expert_quack_saved_bytes`)."""
    limit = total * 95 // 100
    if min(width, rows, total) <= 0:
        return False, 0, limit
    # Head term: the reserved peak the line prices this point's tokens per rank at. A past reserved peak lifts it from
    # below; reserve slack reached 22.3 GiB. A point the line prices at or over the 95 percent limit refuses, which on
    # the 8x H200 row with the fused head is every point past about 19,000 tokens a rank, 4096x5 and 32768x1 among them. A refusal keeps
    # the contiguous layout, so it costs the placement's gain and never the launch.
    bound = _head_reserved_bytes(width * rows, total, fused_head, lpt=lpt, recompute=recompute, held_bytes=held_bytes)
    predicted = max(bound, peak_reserved) + external + exchange
    return predicted < limit, predicted, limit


def placement_warmup_steps() -> int:
    """The warm-up window ``HALO_EP_PLACEMENT_WARMUP`` names; 0 or unset means the lever is off."""
    return max(0, int(os.environ.get(ENV_WARMUP, "0")))


def plan_has_room(plan: tuple[bool, int, int], margin_bytes: int) -> bool:
    """Whether a ``placement_memory_plan`` result admits the point with ``margin_bytes`` to spare under its limit."""
    admitted, predicted, limit = plan
    return admitted and predicted + margin_bytes < limit


def recompute_auto_margin_bytes() -> int:
    """The room ``HALO_EP_RECOMPUTE_AUTO_MARGIN_GIB`` asks of a plan before ``auto`` leaves the recompute off."""
    return int(max(0.0, float(os.environ.get(ENV_RECOMPUTE_AUTO_MARGIN, str(_RECOMPUTE_AUTO_MARGIN_GIB)))) * _GIB)


def recompute_expert_act_mode() -> str:
    """``HALO_EP_RECOMPUTE_EXPERT_ACT`` as ``auto`` (unset or ``auto``), ``on`` (1, true, yes, on) or ``off``. A value
    it does not know warns once and reads as ``auto``."""
    raw = os.environ.get(ENV_RECOMPUTE_EXPERT_ACT, "").strip().lower()
    if raw in ("", "auto"):
        return "auto"
    if raw in ("1", "true", "yes", "on"):
        return "on"
    if raw in ("0", "false", "no", "off"):
        return "off"
    if raw not in _warned_modes:
        _warned_modes.add(raw)
        logger.warning("Ignoring invalid %s=%r (expected auto, 1 or 0); using auto.", ENV_RECOMPUTE_EXPERT_ACT, raw)
    return "auto"


def placement_fit() -> str:
    """The fit ``HALO_EP_PLACEMENT_FIT`` names: ``lpt`` unless it says ``greedy``."""
    fit = os.environ.get(ENV_FIT, "lpt").strip().lower()
    if fit not in ("lpt", "greedy"):
        raise ValueError(f"{ENV_FIT} must be 'lpt' or 'greedy', got {fit!r}")
    return fit


def rank_loads(row: Sequence[int], loads: Sequence[float], ep_size: int) -> list[float]:
    """Each rank's summed load under ``row`` (``slot -> expert``): the pairs it computes in a layer, and what its
    saved activations of that layer scale with."""
    per = len(row) // ep_size
    return [sum(loads[expert] for expert in row[rank * per : (rank + 1) * per]) for rank in range(ep_size)]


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


def place_lpt(loads: Sequence[float], ep_size: int, carried: Sequence[float] | None = None) -> tuple[int, ...]:
    """``slot -> original expert id``, in two steps that fix the two costs separately. The layer's step time is its
    busiest rank, so the experts are first cut into ``ep_size`` groups of equal count with the least busiest group
    (longest processing time first, then pair swaps out of the busiest group). The activations a rank saves are the sum
    of its layers, and a group may sit on any rank, so the groups are then matched to the ranks heaviest group to the
    rank with the least ``carried`` load (the sum of the layers placed before), which keeps the rank totals flat. Every
    tie breaks on the lower index, so ranks that all-reduced the same ``loads`` compute the same table."""
    num_experts = len(loads)
    if num_experts % ep_size != 0:
        raise ValueError(f"expert count ({num_experts}) must divide by ep_size ({ep_size})")
    per = num_experts // ep_size
    carried = [0.0] * ep_size if carried is None else list(carried)
    if len(carried) != ep_size:
        raise ValueError(f"carried load must hold one value per rank ({ep_size}), got {len(carried)}")
    groups, weight = [[] for _ in range(ep_size)], [0.0] * ep_size
    for expert in sorted(range(num_experts), key=lambda e: (-loads[e], e)):
        group = min((g for g in range(ep_size) if len(groups[g]) < per), key=lambda g: (weight[g], g))
        groups[group].append(expert)
        weight[group] += loads[expert]
    # Each swap lowers the sum of squared group weights, so the pass ends; the cap only bounds the work.
    for _ in range(4 * num_experts):
        busiest = max(range(ep_size), key=lambda g: (weight[g], -g))
        best = None
        for other in range(ep_size):
            for i, hot in enumerate(groups[busiest]):
                for j, cold in enumerate(groups[other]):
                    shift = loads[hot] - loads[cold]
                    if other != busiest and shift > 0 and weight[other] + shift < weight[busiest]:
                        peak = max(weight[busiest] - shift, weight[other] + shift)
                        if best is None or peak < best[0]:
                            best = (peak, other, i, j, shift)
        if best is None:
            break
        _, other, i, j, shift = best
        groups[busiest][i], groups[other][j] = groups[other][j], groups[busiest][i]
        weight[busiest] -= shift
        weight[other] += shift
    ranks = sorted(range(ep_size), key=lambda r: (carried[r], r))
    heaviest = sorted(range(ep_size), key=lambda g: (-weight[g], g))
    held = [None] * ep_size
    for rank, group in zip(ranks, heaviest, strict=True):
        held[rank] = groups[group]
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
        if os.environ.get(ENV_SLOT_CACHE) != "1":
            return self._slots.to(ids.device)[ids]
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
