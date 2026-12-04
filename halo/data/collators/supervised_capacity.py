"""The supervised positions of each row at one fixed count, for a head that projects those positions alone. A head fed
the rows a batch happens to train sees a shape that follows the batch; padding every row's selection to the run's
largest count with ignored targets gives it one shape."""

from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from halo.kernels.logprobs import LABEL_IGNORE_INDEX

SUPERVISED_POSITIONS_KEY = "supervised_positions"
SUPERVISED_TARGETS_KEY = "supervised_targets"


def count_shifted_supervised(labels: Sequence[int] | np.ndarray) -> int:
    """The trained next-token targets of one row: its labels past the first that are not the ignore index."""
    return int(np.count_nonzero(np.asarray(labels)[1:] != LABEL_IGNORE_INDEX))


def resolve_supervised_capacity(label_rows: Iterable[Sequence[int] | np.ndarray]) -> int:
    """The largest trained-target count one of ``label_rows`` holds. A row keeps its own count in any batch that holds
    it, where a collator pads and re-masks nothing."""
    return max((count_shifted_supervised(row) for row in label_rows), default=0)


def find_capacity_selection(labels: torch.Tensor, capacity: int) -> tuple[torch.Tensor, torch.Tensor] | None:
    """``(positions, targets)``, each ``[B, capacity]``, for ``labels`` ``[B, S]``: per row the positions whose next
    token is trained, in order, then positions with no target to fill the capacity, and each position's next token
    (the ignore index where untrained). Every row's positions are distinct. ``None`` where a row holds more than
    ``capacity`` trained targets, which would drop trained rows, or the row is shorter than ``capacity``."""
    next_tokens = F.pad(labels, (0, 1), value=LABEL_IGNORE_INDEX)[..., 1:]
    untrained = next_tokens == LABEL_IGNORE_INDEX
    if not 0 < capacity <= labels.shape[1] or int((~untrained).sum(dim=1).max()) > capacity:
        return None
    positions = torch.argsort(untrained.to(torch.int8), dim=1, stable=True)[:, :capacity]
    return positions, next_tokens.gather(1, positions)


class SupervisedCapacityCollator:
    """Hands each batch of the collator it wraps the selection of its supervised positions at ``capacity``. A batch
    that selection cannot cover carries none, so its head takes every position."""

    def __init__(self, collator: Callable[[list[Any]], dict[str, Any]], capacity: int):
        self.collator = collator
        self.capacity = capacity

    def __call__(self, examples: list[Any]) -> dict[str, Any]:
        batch = self.collator(examples)
        labels = batch.get("labels")
        if labels is None or labels.ndim != 2:
            return batch
        selection = find_capacity_selection(labels, self.capacity)
        if selection is not None:
            batch[SUPERVISED_POSITIONS_KEY], batch[SUPERVISED_TARGETS_KEY] = selection
        return batch
