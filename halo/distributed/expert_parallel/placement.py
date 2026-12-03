"""Fixed per layer expert placement across EP ranks: the table file, its checks, and the id and row maps a layer
applies. Slot ``s`` runs on rank ``s // experts_per_rank``, so a row moves which experts a rank holds while the
topology, the router's own id space and the wire width stay as they are."""

from __future__ import annotations

import json
import logging
import os
import re

import torch

logger = logging.getLogger(__name__)

# Names a JSON table; unset keeps the contiguous expert to rank layout, which is the default.
ENV_TABLE = "HALO_EP_EXPERT_PLACEMENT"
TABLE_FORMAT = "halo-ep-expert-placement-v2"
# The block index of a module path or a tensor key below it: ``model.layers.7.mixer`` and ``backbone.layers.7.mixer``
# are both block 7, so a table never depends on which prefix the checkpoint or the model spells.
_BLOCK_INDEX = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


def block_index(path: str) -> int | None:
    """The index after the first ``layers.`` segment of ``path``, None when the path has no such segment."""
    match = _BLOCK_INDEX.search(path)
    return int(match.group(1)) if match else None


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
    """A parsed table: ``row[slot]`` is the original expert id that slot holds, one row per MoE block index."""

    def __init__(self, rows: dict[int, tuple[int, ...]], num_experts: int, ep_size: int, unlisted_contiguous=False):
        self.num_experts = num_experts
        self.ep_size = ep_size
        # A block the table omits runs contiguous and says so: a head beside the tower is a layout, not a mistake.
        self.unlisted_contiguous = unlisted_contiguous
        self._rows = {index: self._checked_row(index, row) for index, row in rows.items()}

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
        rows = {cls._block_index_of_key(path, key): row for key, row in data["layers"].items()}
        return cls(rows, num_experts, ep_size, bool(data.get("unlisted_contiguous", False)))

    @staticmethod
    def _block_index_of_key(path: str, key: str) -> int:
        """A table key is a plain block index; a module path names a prefix the model may spell another way."""
        if not key.isdecimal():
            raise ValueError(
                f"Expert placement table {path!r}: layer key {key!r} is not a block index. Key each row by the "
                f"integer after 'layers.' (for example \"7\" for model.layers.7.mixer), never by a module path."
            )
        return int(key)

    def _checked_row(self, key: int, row) -> tuple[int, ...]:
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
        """The placement for the block whose module path, or tensor key below it, is ``key``; None for a block the
        table omits, which raises unless the table allows it, since one placed block beside contiguous ones is a
        layout nobody measured."""
        if key is None:
            raise ValueError("Expert placement: a block was built with no layer key, so the table cannot place it.")
        index = block_index(key)
        if index is None:
            raise ValueError(
                f"Expert placement: {key!r} has no 'layers.<index>' segment, so the table cannot tell which block "
                f"it is. Name the block by its layer index or unset {ENV_TABLE}."
            )
        row = self._rows.get(index)
        if row is not None:
            return ExpertPlacement(row, self.ep_size)
        if not self.unlisted_contiguous:
            raise ValueError(
                f"Expert placement table has no row for MoE block {index} ({key!r}), so it would run the "
                f"contiguous layout beside placed ones. Add its index to the table, or set 'unlisted_contiguous' "
                f"to true."
            )
        logger.warning(
            f"Expert placement: block {index} ({key!r}) is not in the table, running the contiguous layout."
        )
        return None
