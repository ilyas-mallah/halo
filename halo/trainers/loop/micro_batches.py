"""Row slices of one optimizer step: the views of a batch a micro-batch loop runs one after another, each backward over
the whole step's loss-token count, so the summed loss and gradient are the unsplit step's."""

from collections.abc import Mapping
from typing import Any

import torch

from halo.kernels.logprobs import LABEL_IGNORE_INDEX


class UnsplittableBatchError(ValueError):
    """The batch holds an entry that does not slice by row."""


def slice_token_weights(inputs: Mapping[str, Any], rows: int) -> list[float]:
    """The share of the step's supervised tokens each slice of ``rows`` rows holds, in slice order: a slice's token mean
    times its share sums to the whole step's token mean. Raises :class:`UnsplittableBatchError` on a batch without
    labels or with no supervised token."""
    targets = inputs.get("shift_labels")
    if targets is None and inputs.get("labels") is not None:
        targets = inputs["labels"][..., 1:]
    if not isinstance(targets, torch.Tensor):
        raise UnsplittableBatchError("the batch carries no labels to count its supervised tokens by")
    per_row = (targets != LABEL_IGNORE_INDEX).flatten(1).sum(dim=1).tolist()
    total = sum(per_row)
    if total == 0:
        raise UnsplittableBatchError("the step holds no supervised token")
    return [sum(per_row[start : start + rows]) / total for start in range(0, len(per_row), rows)]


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
