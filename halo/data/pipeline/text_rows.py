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
from halo.data.pipeline.native_bpe import NativeBpe, build_native_bpe, encoder_facts
from halo.data.pipeline.rejected_rows import RejectedRows, build_rejection_row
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
    a slow tokenizer, a tokenizer proxy, a preset padding or truncation, the special-token splitting the wrapper syncs
    from ``split_special_tokens`` before each encode, and a subclass that overrides a step of its call."""
    backend = _default_backend(tokenizer)
    if backend is None:
        return lambda texts: [tokenizer(t, add_special_tokens=False, truncation=False)["input_ids"] for t in texts]
    return lambda texts: [encoding.ids for encoding in backend.encode_batch_fast(texts, add_special_tokens=False)]


_CALL_STEPS = ("__call__", "_call_one", "encode_plus", "batch_encode_plus", "_encode_plus", "_batch_encode_plus")


def _default_backend(tokenizer: PreTrainedTokenizer):
    """The Rust tokenizer of a fast tokenizer at default settings whose class changes no step of its call, else None."""
    backend = tokenizer.backend_tokenizer if isinstance(tokenizer, PreTrainedTokenizerFast) else None
    default_settings = (
        backend is not None
        and backend.padding is None
        and backend.truncation is None
        and not backend.encode_special_tokens
        and not tokenizer.split_special_tokens
        and all(getattr(type(tokenizer), s, None) is getattr(PreTrainedTokenizerFast, s, None) for s in _CALL_STEPS)
    )
    return backend if default_settings else None


def text_encoder_facts(tokenizer: PreTrainedTokenizer, serialized: str | None) -> dict | None:
    """The facts ``native_bpe.saved_encoder`` saves for ``tokenizer``, None when it encodes the stock way."""
    return encoder_facts(_default_backend(tokenizer), serialized, tokenizer.eos_token_id)


def _build_token_columns(rows: list[list[int]], usable: list[bool], *, with_mask: bool = True) -> pa.Table:
    """``input_ids`` of ``rows`` as an Arrow list from one flat array. The ids keep the 32 bit width the base's row
    dicts stored, and a vocabulary that needs the wide type keeps it."""
    lengths = np.fromiter(map(len, rows), dtype=np.int64, count=len(rows))
    ids = np.fromiter(itertools.chain.from_iterable(rows), dtype=np.int64, count=int(lengths.sum()))
    narrow = not len(ids) or ids.max() < 2**31  # a vocabulary that needs the wide type keeps it
    return _token_columns(lengths, ids.astype(np.int32) if narrow else ids, usable, with_mask)


def _token_columns(lengths: np.ndarray, ids: np.ndarray, usable: list[bool], with_mask: bool) -> pa.Table:
    offsets = pa.array(np.concatenate(([0], np.cumsum(lengths)))).cast(pa.int32())
    columns = {"input_ids": pa.ListArray.from_arrays(offsets, pa.array(ids))}
    if with_mask:
        mask = np.ones(len(ids), dtype=np.int8)
        mask[np.repeat(~np.asarray(usable, dtype=bool), lengths)] = 0
        columns["attention_mask"] = pa.ListArray.from_arrays(offsets, pa.array(mask))
    return pa.table(columns)


def _native_text_encoder(
    tokenizer: PreTrainedTokenizer | None,
    max_length: int,
    append_eos: bool,
    serialized: str | None,
    saved: tuple[NativeBpe, int | None] | None = None,
) -> tuple[NativeBpe | None, int, int | None]:
    """The encoder, token cap and EOS id of a text map: built from ``tokenizer``, or ``saved`` (encoder and EOS id)."""
    native, eos_id = saved or (None, tokenizer.eos_token_id)
    eos = eos_id if append_eos and isinstance(eos_id, int) else None
    # Reserve the last slot for EOS before appending, so an at/over-max_length doc keeps its EOS.
    cap = max_length - (eos is not None)
    backend = None if saved else _default_backend(tokenizer)
    source = getattr(tokenizer, "name_or_path", None)  # tables a build ahead read from its file, checked on use
    if cap < 0:
        native = None
    elif backend is not None:
        native = build_native_bpe(backend, text=serialized, source=source)
    return native, cap, eos


def tokenize_text_arrow(
    column: pa.ChunkedArray,
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    append_eos: bool,
    pack_sequences: bool,
    workers: int,
) -> tuple[pa.Table, str] | None:
    """The token columns of ``column`` and the backend serialization the encoder's tables were checked against, or
    None, announced, for the stock path."""
    native, cap, eos = _native_text_encoder(tokenizer, max_length, append_eos, None)
    if native is None:
        return None
    table = native.encode_arrow(column, None if pack_sequences else cap, eos, workers, with_mask=not pack_sequences)
    return None if table is None or native.serialized is None else (table, native.serialized)


def build_text_batch_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
    with_mask: bool = True,
    serialized: str | None = None,
    saved: tuple | None = None,
    refuse_rejected: bool = False,
) -> Callable[[dict[str, list | pa.Array]], pa.Table]:
    """Batched map for raw-text (pretraining) documents: a trailing EOS per document so packing keeps boundaries, the
    typed rejection row for empty text. ``truncate=False`` when packing leaves the overflow to the strategy
    (``bfd_split`` keeps it, ``bfd`` drops it). The table it returns replaces the row and holds no other column, so a
    source column does not survive a map that returns it, ``remove_columns`` or not.

    ``with_mask=False`` builds no ``attention_mask`` column, for a caller that packs the rows and drops that column
    anyway: a rejected row is then an empty id list, which the row predicate drops as it drops a document the
    tokenizer found nothing in, and every other row of a usable document holds at least its EOS. ``serialized``
    is the backend's ``to_str()`` when the caller has it already. ``saved`` is the encoder and EOS id of
    ``native_bpe.saved_encoder``: no tokenizer is read then, and a batch that encoder does not take raises.
    ``refuse_rejected`` raises :class:`RejectedRows` on a batch with a rejected text, before it is encoded."""
    native, cap, eos = _native_text_encoder(tokenizer, max_length, append_eos, serialized, saved)
    encode = None if saved else build_text_encoder(tokenizer)
    rejection_ids = build_rejection_row()["input_ids"] if with_mask else []
    limits = cap if truncate else None, eos, rejection_ids[0] if rejection_ids else None

    def process_batch(batch: dict[str, list | pa.Array]) -> pa.Table:
        # A missing text column rejects every row of the batch, which the bake reports by naming the field setting.
        texts = batch.get(text_field, [None] * len(next(iter(batch.values()))))
        texts = pc.if_else(pc.equal(texts, ""), None, texts) if (arrow := hasattr(texts, "to_pylist")) else texts
        usable = texts.is_valid().to_pylist() if arrow else [isinstance(t, str) and bool(t) for t in texts]
        if refuse_rejected and not all(usable):
            raise RejectedRows("a null or empty text is rejected before the pack")
        if native is not None:
            encoded = native.encode(
                texts if arrow else [t if keep else None for t, keep in zip(texts, usable, strict=True)], *limits
            )
            if encoded is not None:
                return _token_columns(*encoded, usable, with_mask)
        if encode is None:
            raise ValueError("a batch the saved encoder does not take: the map runs again with the tokenizer")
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
            rows.append([*ids, eos] if eos is not None else ids)
        return _build_token_columns(rows, usable, with_mask=with_mask)

    return process_batch
