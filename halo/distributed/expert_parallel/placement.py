"""Fixed per layer expert placement across EP ranks: the table file, its checks, and the id and row maps a layer
applies. Slot ``s`` runs on rank ``s // experts_per_rank``, so a row moves which experts a rank holds while the
topology, the router's own id space and the wire width stay as they are."""

from __future__ import annotations

import json
import logging
import os

import torch

logger = logging.getLogger(__name__)

# Names a JSON table; unset keeps the contiguous expert to rank layout, which is the default.
ENV_TABLE = "HALO_EP_EXPERT_PLACEMENT"
TABLE_FORMAT = "halo-ep-expert-placement-v1"


class ExpertPlacement:
    """One block's row, resolved for this rank: the routed id to slot map, and the container rows its slots hold."""

    def __init__(self, row: tuple[int, ...], ep_size: int):
        self.experts_per_rank = len(row) // ep_size
        self._row = torch.tensor(row, dtype=torch.long)
        # Routed (original) id -> placement slot, so the router's id space never moves.
        self._slots = torch.empty(len(row), dtype=torch.long)
        self._slots[self._row] = torch.arange(len(row))

    def slot_ids(self, ids: torch.Tensor) -> torch.Tensor:
        """The placement slots of the routed ``ids``: the one gather a layer's forward pays."""
        return self._slots.to(ids.device)[ids]

    def local_rows(self, first_slot: int) -> tuple[int, ...]:
        """The original ids the slots from ``first_slot`` on hold, in slot order: this rank's experts."""
        return tuple(self._row[first_slot : first_slot + self.experts_per_rank].tolist())


class ExpertPlacementTable:
    """A parsed table: ``row[slot]`` is the original expert id that slot holds, one row per MoE block path."""

    def __init__(self, rows: dict[str, tuple[int, ...]], num_experts: int, ep_size: int, unlisted_contiguous=False):
        self.num_experts = num_experts
        self.ep_size = ep_size
        # A block the table omits runs contiguous and says so: a head beside the tower is a layout, not a mistake.
        self.unlisted_contiguous = unlisted_contiguous
        self._rows = {key: self._checked_row(key, row) for key, row in rows.items()}
        # Longest first, since a checkpoint key carries the block path and its tensor below it.
        self._keys = tuple(sorted(self._rows, key=len, reverse=True))

    def __len__(self) -> int:
        return len(self._rows)

    @classmethod
    def from_env(cls) -> ExpertPlacementTable | None:
        """The table ``HALO_EP_EXPERT_PLACEMENT`` names, or None when the switch is off."""
        path = os.environ.get(ENV_TABLE, "").strip()
        if not path:
            return None
        return cls.from_file(path)

    @classmethod
    def from_file(cls, path: str) -> ExpertPlacementTable:
        with open(path) as handle:
            data = json.load(handle)
        if data.get("format") != TABLE_FORMAT:
            raise ValueError(
                f"Expert placement table {path!r}: format is {data.get('format')!r}, expected {TABLE_FORMAT!r}."
            )
        num_experts, ep_size = int(data["num_experts"]), int(data["ep_size"])
        if not data["layers"]:
            raise ValueError(f"Expert placement table {path!r} holds no layer rows.")
        return cls(data["layers"], num_experts, ep_size, bool(data.get("unlisted_contiguous", False)))

    def _checked_row(self, key: str, row) -> tuple[int, ...]:
        """Refuse a row that is not a permutation of every expert id: a duplicate or a gap loses an expert."""
        row = tuple(int(expert) for expert in row)
        if sorted(row) != list(range(self.num_experts)):
            raise ValueError(
                f"Expert placement row {key!r} is not a permutation of 0..{self.num_experts - 1} "
                f"({len(row)} ids, {len(set(row))} distinct)."
            )
        return row

    def check(self, num_experts: int, ep_size: int) -> None:
        """Refuse a table fitted for another expert count or EP width, once the run's own numbers are final."""
        if num_experts != self.num_experts or ep_size != self.ep_size:
            raise ValueError(
                f"Expert placement table was fitted for {self.num_experts} experts at ep_size {self.ep_size}, "
                f"this run has {num_experts} at {ep_size}. Regenerate the table or unset {ENV_TABLE}."
            )

    def resolve(self, key: str | None) -> ExpertPlacement | None:
        """The placement for the block at ``key``, an exact path or the longest one that prefixes it; None for a block
        the table omits, which raises unless the table allows it, since one placed block beside contiguous ones is a
        layout nobody measured."""
        row = self._row_for(key)
        if row is not None:
            return ExpertPlacement(row, self.ep_size)
        if key is None:
            raise ValueError("Expert placement: a block was built with no layer key, so the table cannot place it.")
        if not self.unlisted_contiguous:
            raise ValueError(
                f"Expert placement table has no row for MoE block {key!r}, so it would run the contiguous layout "
                f"beside placed ones. Add its path to the table, or set 'unlisted_contiguous' to true."
            )
        logger.warning(f"Expert placement: block {key!r} is not in the table, running the contiguous layout.")
        return None

    def _row_for(self, key: str | None) -> tuple[int, ...] | None:
        """The row of ``key`` itself, else of the longest table path it sits under, else None."""
        if key is None:
            return None
        if key in self._rows:
            return self._rows[key]
        return next((self._rows[candidate] for candidate in self._keys if key.startswith(f"{candidate}.")), None)
