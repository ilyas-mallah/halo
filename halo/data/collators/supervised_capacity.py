"""The supervised positions of each row at one fixed count, for a head that projects those positions alone. A head fed
the rows a batch happens to train sees a shape that follows the batch; padding every row's selection to a fixed count
with ignored targets gives it one shape."""

import torch
import torch.nn.functional as F

from halo.kernels.logprobs import LABEL_IGNORE_INDEX

SUPERVISED_POSITIONS_KEY = "supervised_positions"
SUPERVISED_TARGETS_KEY = "supervised_targets"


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
