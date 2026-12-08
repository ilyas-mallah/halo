#!/usr/bin/env python
"""The compiled byte level encoder gives the stock tokenizer's ids on the real Mistral Small 4 tokenizer, at the inputs
the data stack meets at its edges: the empty string, every one-byte text, and a prompt at the 512 token cap of the offline
GRPO row, one token either side of it. Needs the tokenizer file offline (``HF_HUB_CACHE`` or ``HF_HOME``), else skips."""

import os
from pathlib import Path

import pytest
from transformers import AutoTokenizer

from halo.data.chat_render import lacks_emitted_bos
from halo.data.pipeline import native_bpe
from halo.data.pipeline.prompt_completion import tokenize_prompt_completions
from halo.data.pipeline.text_rows import build_text_batch_processor

MISTRAL = "models--mistralai--Mistral-Small-4-119B-2603"
# The revision the offline row pins; every revision of the repository ships the same tokenizer.json.
PINNED = "a11f36bebf709121056b1dbcc943d1c6afbe494d"
PROMPT_CAP = 512


def _snapshot() -> Path | None:
    roots = [os.environ.get("HF_HUB_CACHE"), os.path.join(os.environ.get("HF_HOME", "~/.cache/huggingface"), "hub")]
    for root in filter(None, roots):
        snapshots = Path(root).expanduser() / MISTRAL / "snapshots"
        found = sorted(snapshots.glob("*/tokenizer.json"), key=lambda path: path.parent.name != PINNED)
        if found:
            return found[0].parent
    return None


pytestmark = pytest.mark.skipif(_snapshot() is None, reason="the Mistral Small 4 tokenizer is not in the offline hub")


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(_snapshot())


@pytest.fixture(scope="module")
def native(tokenizer):
    """The encoder a launch loads: the committed library when this tree ships one for the installed tokenizers."""
    with pytest.MonkeyPatch.context() as patch:
        patch.delenv(native_bpe.SHIPPED_ENV, raising=False)
        patch.delenv(native_bpe.LIBRARY_ENV, raising=False)
        encoder = native_bpe.build_native_bpe(tokenizer.backend_tokenizer)
    if encoder is None:
        pytest.skip("no native library on this host (no committed one for these tokenizers, no compiler)")
    return encoder


def _stock(tokenizer, texts) -> list[list[int]]:
    return [tokenizer(text, add_special_tokens=False)["input_ids"] for text in texts]


def _native(encoder, texts, **limits) -> list[list[int]]:
    lengths, ids = encoder.encode(texts, limits.get("cap"), limits.get("eos"), None)
    rows, at = [], 0
    for length in lengths.tolist():
        rows.append(ids[at : at + length].tolist())
        at += length
    return rows


ONE_BYTE_TEXTS = [chr(byte) for byte in range(128)]
EDGE_TEXTS = ["", " ", "\n", "\r\n", "  ", "é", "€", "\U0001f600", "a" * 3, "0", "00", "\x00", "\x7f"]


def test_the_empty_string_and_every_one_byte_text_give_the_stock_ids(tokenizer, native):
    texts = [*EDGE_TEXTS, *ONE_BYTE_TEXTS]
    stock = _stock(tokenizer, texts)
    assert stock[0] == [] and all(len(ids) >= 1 for ids in stock[1:]), "the premise: only the empty text is empty"
    assert _native(native, texts) == stock
    # And one text at a time, which is how a lone empty or one-byte prompt reaches the encoder.
    assert [_native(native, [text])[0] for text in texts] == stock


def _text_of_tokens(tokenizer, base_ids: list[int], target: int) -> str:
    """A text the tokenizer encodes into exactly ``target`` tokens: a decoded prefix of a long natural text."""
    for length in range(target - 4, target + 5):
        text = tokenizer.decode(base_ids[:length], skip_special_tokens=True)
        if len(_stock(tokenizer, [text])[0]) == target:
            return text
    raise AssertionError(f"no prefix of the base text encodes to {target} tokens")


@pytest.fixture(scope="module")
def boundary_texts(tokenizer):
    sentence = (
        "Natural language processing models read text as tokens, and a prompt that runs past the cap loses its "
        "beginning, so the end of the question is always kept: 12, 345 and 6.78 items cost $9.99 in 2024! "
    )
    base_ids = _stock(tokenizer, [sentence * 30])[0]
    assert len(base_ids) > 2 * PROMPT_CAP + 40
    return {
        target: _text_of_tokens(tokenizer, base_ids, target)
        for target in (1, PROMPT_CAP - 2, PROMPT_CAP - 1, PROMPT_CAP, PROMPT_CAP + 1, PROMPT_CAP + 2, 2 * PROMPT_CAP)
    }


def test_a_prompt_at_the_512_token_cap_keeps_its_end_as_the_stock_path_does(tokenizer, native, boundary_texts):
    """``max_prompt_length`` 512 with ``keep_end``: the stock row function against the encoder's ids cut the same way."""
    eos = frozenset({tokenizer.eos_token_id})
    for target, text in boundary_texts.items():
        (ids,) = _native(native, [text])
        assert len(ids) == target
        prompt_ids, completions = tokenize_prompt_completions(
            text,
            ["yes"],
            tokenizer,
            max_prompt_length=PROMPT_CAP,
            max_completion_length=16,
            truncation_mode="keep_end",
            joint_boundary=False,
            eos_token_ids=eos,
        )
        expected = [tokenizer.bos_token_id, *ids] if lacks_emitted_bos(ids, tokenizer) else ids
        assert prompt_ids == expected[-PROMPT_CAP:], target
        assert len(prompt_ids) == min(len(expected), PROMPT_CAP)
        assert prompt_ids[-1] == ids[-1], "the end of the prompt is the end kept"
        assert completions[0][-1] in eos and completions[0][:-1] == _stock(tokenizer, ["yes"])[0]
    assert len(_stock(tokenizer, [boundary_texts[PROMPT_CAP]])[0]) == PROMPT_CAP


@pytest.mark.parametrize("cap", [PROMPT_CAP - 1, PROMPT_CAP, PROMPT_CAP + 1])
def test_the_encoders_cap_cuts_where_the_stock_ids_are_cut(tokenizer, native, boundary_texts, cap):
    texts = [*boundary_texts.values(), *EDGE_TEXTS]
    stock = _stock(tokenizer, texts)
    assert _native(native, texts, cap=cap) == [ids[:cap] for ids in stock]
    assert _native(native, texts, cap=cap, eos=tokenizer.eos_token_id) == [
        [*ids[:cap], tokenizer.eos_token_id] for ids in stock
    ]


@pytest.mark.parametrize("truncate", [True, False])
def test_the_text_map_gives_the_stock_rows_at_the_cap_on_the_mistral_tokenizer(
    tokenizer, native, boundary_texts, monkeypatch, truncate
):
    """The tokenization row's map at max length 512: the boundary prompts, the empty text and one-byte texts, as the stock
    path and the encoder build them, Arrow schema included."""
    batch = {"text": [*boundary_texts.values(), *EDGE_TEXTS[1:], *ONE_BYTE_TEXTS[:40], "", None]}
    monkeypatch.setenv(native_bpe.LIBRARY_ENV, "0")
    stock = build_text_batch_processor(tokenizer, PROMPT_CAP, truncate=truncate)(batch)
    monkeypatch.delenv(native_bpe.LIBRARY_ENV)
    monkeypatch.delenv(native_bpe.SHIPPED_ENV, raising=False)
    calls = []
    encode = native_bpe.NativeBpe.encode
    monkeypatch.setattr(
        native_bpe.NativeBpe, "encode", lambda self, *args, **kw: calls.append(1) or encode(self, *args, **kw)
    )
    result = build_text_batch_processor(tokenizer, PROMPT_CAP, truncate=truncate)(batch)
    assert calls, "the map took the encoder"
    assert result.to_pydict() == stock.to_pydict()
    assert result.schema == stock.schema


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
