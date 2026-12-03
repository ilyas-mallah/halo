"""Text row processors: the per-row chat render and the batched raw-text encode a coordinated map runs over a text
corpus."""

import functools
import itertools
from collections.abc import Callable
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast

from halo.data.chat_render import (
    render_chat_template,
    render_conversation,
    tokenize_rendered,
    tokenize_training_conversation,
)
from halo.data.conversation import (
    TEMPLATE_COLUMN_KNOBS,
    chat_template_kwargs,
    reject_image_content,
    resolve_json_value,
)
from halo.data.pipeline.native_bpe import build_native_bpe
from halo.data.pipeline.rejected_rows import build_rejection_row
from halo.models.introspection.context_window import is_bounded_length

_TEXT_RENDER_KNOBS = (
    "conversation_field",
    "system_prompt",
    "model_supports_system_role",
    "interleaved_thinking",
    *TEMPLATE_COLUMN_KNOBS,
)


def text_render_kwargs(args) -> dict[str, Any]:
    """One dict for a text renderer and its map-cache key, so the key cannot miss a knob the render reads."""
    return {name: getattr(args, name) for name in _TEXT_RENDER_KNOBS}


def render_row_conversation(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
) -> str:
    """``add_generation_prompt`` drops the final message: on the generation-eval path the trailing assistant turn is
    the reference answer to regenerate."""
    conversation = resolve_json_value(row[conversation_field])
    if add_generation_prompt:
        conversation = conversation[:-1]

    return render_conversation(
        tokenizer,
        conversation,
        row,
        conversation_field=conversation_field,
        system_prompt=system_prompt,
        model_supports_system_role=model_supports_system_role,
        add_generation_prompt=add_generation_prompt,
        interleaved_thinking=interleaved_thinking,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )


def tokenize_training_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    conversation_field: str,
    **render_kwargs,
):
    """One row's whole conversation as an untruncated training row (:func:`tokenize_training_conversation`)."""
    return tokenize_training_conversation(
        tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )


def prepare_generative_row(row, tokenizer, max_length, tools_field=None, reasoning_effort_field=None):
    """``row["prompt"]`` messages to a tokenized, padded generation prompt, capped at a bounded ``max_length``."""
    reject_image_content(row["prompt"], "prompt field 'prompt'")
    constructed_prompt = render_chat_template(
        tokenizer,
        row["prompt"],
        add_generation_prompt=True,
        **chat_template_kwargs(
            row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
        ),
    )
    # An unset cap means no cap: HF resolves `truncation=True, max_length=None` to the model_max_length.
    return tokenize_rendered(
        tokenizer,
        constructed_prompt,
        for_generation=True,
        truncation=is_bounded_length(max_length),
        padding=True,
        max_length=max_length,
    )


def build_chat_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    *,
    eos_token_ids: frozenset[int],
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """A row map that chat-templates and tokenizes; a row over ``max_length`` becomes the typed rejection row.
    ``eos_token_ids`` are the model's terminators, which decide whether a training row's last turn is closed."""
    none_example = build_rejection_row(tokenizer, truncation=True, padding=False, max_length=max_length)
    knobs = {
        "conversation_field": conversation_field,
        "system_prompt": system_prompt,
        "model_supports_system_role": model_supports_system_role,
        "interleaved_thinking": interleaved_thinking,
        "tools_field": tools_field,
        "reasoning_effort_field": reasoning_effort_field,
    }
    # Partials: the map's cache key reads a partial's bound arguments and skips a dict a closure captures.
    render_prompt = functools.partial(
        render_row_conversation, tokenizer=tokenizer, add_generation_prompt=True, **knobs
    )
    tokenize_row = functools.partial(tokenize_training_row, tokenizer=tokenizer, eos_token_ids=eos_token_ids, **knobs)

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        if add_generation_prompt:
            # Generation prompts must not end with a tokenizer-appended turn terminator (Zaya-style).
            tokenized = tokenize_rendered(
                tokenizer, render_prompt(row), for_generation=True, truncation=False, padding=False
            )
        else:
            tokenized = tokenize_row(row)
        if len(tokenized["input_ids"]) > max_length:
            return none_example.copy()
        return tokenized

    return process_row


def build_text_encoder(tokenizer: PreTrainedTokenizer) -> Callable[[list[str]], list[list[int]]]:
    """Texts to token ids, no special tokens and no truncation. A fast tokenizer at default settings encodes through
    the Rust ``encode_batch_fast``, which skips the offsets the ids never read. Everything else is called text by text:
    a slow tokenizer, the gigatoken proxy, a preset padding or truncation, the special-token splitting the wrapper syncs
    from ``split_special_tokens`` before each encode, and a subclass that overrides ``__call__``."""
    backend = _default_backend(tokenizer)
    if backend is None:
        return lambda texts: [
            tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"] for text in texts
        ]
    return lambda texts: [encoding.ids for encoding in backend.encode_batch_fast(texts, add_special_tokens=False)]


def _default_backend(tokenizer: PreTrainedTokenizer):
    """The Rust tokenizer of a fast tokenizer left at default settings, else None."""
    backend = tokenizer.backend_tokenizer if issubclass(type(tokenizer), PreTrainedTokenizerFast) else None
    default_settings = (
        backend is not None
        and backend.padding is None
        and backend.truncation is None
        and not backend.encode_special_tokens
        and not tokenizer.split_special_tokens
        and type(tokenizer).__call__ is PreTrainedTokenizerFast.__call__
    )
    return backend if default_settings else None


def _build_token_columns(rows: list[list[int]], usable: list[bool], *, with_mask: bool = True) -> pa.Table:
    """``input_ids`` of ``rows`` as an Arrow list built from one flat array, without a Python list per row, and an
    all-ones ``attention_mask`` (zeros on the ``usable`` rows that are off) unless ``with_mask`` is off. The mask is stored a byte a
    value, since every reader only asks whether a value is zero. The ids keep the 32 bit width the base's row dicts
    stored, which is the width the artifact is read back at."""
    lengths = np.fromiter(map(len, rows), dtype=np.int64, count=len(rows))
    total = int(lengths.sum())
    ids = np.fromiter(itertools.chain.from_iterable(rows), dtype=np.int64, count=total)
    # A vocabulary that needs the wide type keeps it; every ordinary one stores the narrow ids of the base.
    narrow = not total or ids.max() < 2**31
    return _token_columns(lengths, ids.astype(np.int32) if narrow else ids, usable, with_mask)


def _token_columns(lengths: np.ndarray, ids: np.ndarray, usable: list[bool], with_mask: bool) -> pa.Table:
    offsets = pa.array(np.concatenate(([0], np.cumsum(lengths)))).cast(pa.int32())
    columns = {"input_ids": pa.ListArray.from_arrays(offsets, pa.array(ids))}
    if with_mask:
        total = len(ids)
        mask = np.ones(total, dtype=np.int8)
        mask[np.repeat(~np.asarray(usable, dtype=bool), lengths)] = 0
        columns["attention_mask"] = pa.ListArray.from_arrays(offsets, pa.array(mask))
    return pa.table(columns)


def build_text_batch_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
    with_mask: bool = True,
    serialized: str | None = None,
) -> Callable[[dict[str, list | pa.Array]], pa.Table]:
    """Batched map for raw-text (pretraining) documents: a trailing EOS per document so packing keeps boundaries, the
    typed rejection row for empty text. ``truncate=False`` when packing leaves the overflow to the strategy
    (``bfd_split`` keeps it, ``bfd`` drops it). The table it returns replaces the row and holds no other column, so a
    source column does not survive a map that returns it, ``remove_columns`` or not.

    ``with_mask=False`` builds no ``attention_mask`` column, for a caller that packs the rows and drops that column
    anyway: a rejected row is then an empty id list, which the row predicate drops as it drops a document the
    tokenizer found nothing in, and every other row of a usable document holds at least its EOS. ``serialized``
    is the backend's ``to_str()`` when the caller has it already."""
    eos_id = tokenizer.eos_token_id
    encode = build_text_encoder(tokenizer)
    add_eos = append_eos and eos_id is not None
    # Reserve the last slot for EOS before appending, so an at/over-max_length doc keeps its EOS.
    cap = max_length - 1 if add_eos else max_length
    rejection_ids = build_rejection_row()["input_ids"] if with_mask else []
    backend = _default_backend(tokenizer)
    native = build_native_bpe(backend, serialized=serialized) if backend is not None and cap >= 0 else None

    def process_batch(batch: dict[str, list | pa.Array]) -> pa.Table:
        # A missing text column rejects every row of the batch, which the bake reports by naming the field setting.
        texts = batch.get(text_field, [None] * len(next(iter(batch.values()))))
        texts = pc.if_else(pc.equal(texts, ""), None, texts) if (arrow := hasattr(texts, "to_pylist")) else texts
        usable = texts.is_valid().to_pylist() if arrow else [isinstance(t, str) and bool(t) for t in texts]
        if native is not None:
            encoded = native.encode(
                texts if arrow else [text if keep else None for text, keep in zip(texts, usable, strict=True)],
                cap=cap if truncate else None,
                eos=eos_id if add_eos else None,
                rejection=rejection_ids[0] if rejection_ids else None,
            )
            if encoded is not None:
                return _token_columns(*encoded, usable, with_mask)
        texts = texts.to_pylist() if arrow else texts
        encoded = iter(encode([text for text, keep in zip(texts, usable, strict=True) if keep]))
        rows = []
        for keep in usable:
            if not keep:
                rows.append(rejection_ids)
                continue
            ids = next(encoded)
            if truncate and len(ids) > cap:
                ids = ids[:cap]
            rows.append([*ids, eos_id] if add_eos else ids)
        return _build_token_columns(rows, usable, with_mask=with_mask)

    return process_batch
