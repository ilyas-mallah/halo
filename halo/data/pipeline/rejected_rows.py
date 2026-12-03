"""The rows a row map emits for a dropped row, the predicate dropping them, and the report of what a filter dropped."""

import logging
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, DatasetDict

from halo.data.conversation import TEXT_PART_TYPES
from halo.runtime.ranks import is_local_main_process

logger = logging.getLogger(__name__)

# The dropped share of a corpus past which the drop is a likely config bug, reported as a WARNING.
_HIGH_REJECTION_WARN_FRACTION = 0.5
# The fields of a content part that hold what a template writes as text.
_PART_TEXT_FIELDS = ("text", "thinking")
_VALIDITY_BATCH_ROWS = 10_000  # rows per Arrow batch of :func:`has_only_valid_rows`


class RejectedRows(ValueError):
    """Rows hold one the filter before the pack drops, which moves every later pack window."""


def build_rejection_row(tokenizer=None, **tokenizer_kwargs) -> dict[str, list]:
    """The typed row a tokenizing map emits for a dropped row, each column a one-element list of the real type. Never
    ``None`` or ``[]``: a worker whose first batch is all rejected would infer a ``null`` column and fail casting the
    real batches. :func:`is_valid_example` drops it on the ``[0]`` attention mask."""
    if tokenizer is None:
        return {"input_ids": [0], "attention_mask": [0]}
    sample = tokenizer("sample", **tokenizer_kwargs)
    return {key: [0] if key == "attention_mask" else (list(values[:1]) or [0]) for key, values in sample.items()}


def _is_text_part(part: Any) -> bool:
    """A content part a template writes as text: its text a str, missing, or itself a list of such parts, as a
    ``thinking`` part holds its chunks. A dict with no type is one only when it holds a text field."""
    if not isinstance(part, dict) or part.get("type") not in TEXT_PART_TYPES:
        return False
    if part.get("type") is None and not any(field in part for field in _PART_TEXT_FIELDS):
        return False
    return all(
        text is None
        or isinstance(text, str)
        or (isinstance(text, list) and all(_is_text_part(chunk) for chunk in text))
        for text in map(part.get, _PART_TEXT_FIELDS)
    )


def _blank_text(content: Any) -> Any:
    """``content`` with its text emptied, in its own shape, a missing one left missing: ``""`` does not fit a column
    typed as a list of parts. Any other part stays content-bearing, so is refused."""
    if content is None:
        return None
    if not isinstance(content, list):
        return ""
    refused = [
        part.get("type") if isinstance(part, dict) else type(part).__name__
        for part in content
        if not _is_text_part(part)
    ]
    if refused:
        raise ValueError(
            f"Only text content can be blanked, and parts of type {refused} hold something else. A row over "
            "max_prompt_length is dropped through a blank copy of its conversation, in which a text or thinking part "
            "keeps its shape around empty text. Shorten the row, raise max_prompt_length, or leave the row out of the "
            "dataset."
        )
    return [
        {**part, **{field: _blank_text(part[field]) for field in _PART_TEXT_FIELDS if part.get(field) is not None}}
        for part in content
    ]


def blank_conversation(messages: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """``messages`` with all text blanked, or one blank user turn. Keys and shapes stay, matching the Arrow struct."""
    if not messages:
        return [{"role": "user", "content": ""}]
    return [{**message, "content": _blank_text(message.get("content"))} for message in messages]


def is_content_bearing(value: Any) -> bool:
    """Not ``None``, a blank string or an empty list; a message or text-part list only when some text is non-blank,
    a ``thinking`` part's included."""
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        if not value:
            return False
        if all(isinstance(item, dict) and ("role" in item or "content" in item) for item in value):
            return any(is_content_bearing(item.get("content")) for item in value)
        if all(_is_text_part(item) for item in value):
            return any(is_content_bearing(item.get(field)) for item in value for field in _PART_TEXT_FIELDS)
    return True


def is_valid_example(row: dict[str, Any], filter_field: str = "input_ids") -> bool:
    """A content-bearing ``filter_field`` and an ``attention_mask``, where present, that is not all zero."""
    if not is_content_bearing(row.get(filter_field)):
        return False
    mask = row.get("attention_mask")
    return mask is None or any(mask)


def _lists_with_content(array: pa.Array, *, any_nonzero: bool) -> bool:
    """Whether every row of an integer-list column is non-empty and, with ``any_nonzero``, holds a nonzero value."""
    kind = array.type
    if not (pa.types.is_list(kind) or pa.types.is_large_list(kind)) or not pa.types.is_integer(kind.value_type):
        return False
    values = array.flatten()
    if array.null_count or values.null_count or int(pc.min(pc.list_value_length(array)).as_py()) == 0:  # type: ignore[attr-defined]
        return False
    if not any_nonzero:
        return True
    starts = array.offsets.to_numpy()[:-1] - array.offsets[0].as_py()
    return bool(np.logical_or.reduceat(values.to_numpy() != 0, starts).all())


def has_only_valid_rows(dataset: Dataset, filter_field: str = "input_ids") -> bool:
    """True when :func:`is_valid_example` keeps every row, decided from the Arrow columns with no per row Python call.
    False means a row may fail or a column has a shape this check does not read: the filter then decides."""
    columns = [filter_field, *(["attention_mask"] if "attention_mask" in dataset.column_names else [])]
    if len(dataset) == 0 or not set(columns) <= set(dataset.column_names):
        return False
    tables: Any = dataset.select_columns(columns).with_format("arrow").iter(batch_size=_VALIDITY_BATCH_ROWS)
    return all(
        _lists_with_content(t[c].combine_chunks(), any_nonzero=c == "attention_mask") for t in tables for c in columns
    )


def dataset_total_size(dataset: Dataset | DatasetDict) -> int:
    if isinstance(dataset, Dataset):
        return len(dataset)
    return sum(len(ds) for ds in dataset.values())


def report_rejected_rows(original_size: int, kept_size: int, context: str) -> None:
    """A WARNING past :data:`_HIGH_REJECTION_WARN_FRACTION`, as a vanishing corpus is a config bug; INFO below."""
    if not is_local_main_process():
        return
    rejected = original_size - kept_size
    fraction = rejected / original_size if original_size > 0 else 0.0
    message = f"Filtered out {rejected}/{original_size} examples ({100 * fraction:.1f}%) rejected during {context}"
    if fraction >= _HIGH_REJECTION_WARN_FRACTION:
        logger.warning(
            f"{message}. A rejection rate this high usually means a config bug — an "
            f"assistant_message_template that never matches the rendered turns, a wrong "
            f"conversation/text field, or a max_length below the typical sequence length."
        )
    else:
        logger.info(message)
