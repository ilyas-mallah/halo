"""Row slices of one optimizer step: the views of a batch a micro-batch loop runs one after another, each backward over
the whole step's loss-token count, so the summed loss and gradient are the unsplit step's."""

from collections.abc import Mapping
from typing import Any

import torch


class UnsplittableBatchError(ValueError):
    """The batch holds an entry that does not slice by row."""


def split_batch_rows(inputs: Mapping[str, Any], rows: int) -> list[dict[str, Any]]:
    """Consecutive slices of ``rows`` rows (the last takes the rest) of every entry, each a fresh dict over views of the
    batch. Raises :class:`UnsplittableBatchError` on an entry that is not a tensor led by the batch's row count."""
    batch_rows = inputs["input_ids"].shape[0]
    for name, value in inputs.items():
        if not isinstance(value, torch.Tensor) or value.dim() == 0 or value.shape[0] != batch_rows:
            raise UnsplittableBatchError(f"{name!r} does not slice by the batch's {batch_rows} rows")
    return [
        {name: value[start : start + rows] for name, value in inputs.items()} for start in range(0, batch_rows, rows)
    ]
