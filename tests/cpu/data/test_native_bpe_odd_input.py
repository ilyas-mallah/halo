"""The compiled encoder (the Qwen3 letter runs carve) on the odd inputs a hidden tokenization point may hold: an empty
string, a batch of nothing, a row of only added tokens, one character, a lone surrogate, canonically equal text in
its composed and decomposed forms, a Hangul jamo sequence, and an 8 MB single line. Every row returns the stock
tokenizer's ids, or the encoder refuses the batch to the stock path and says so; none raises past the caller."""

import shutil
import unicodedata

import numpy as np
import pytest
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline import native_bpe
from halo.data.pipeline.text_rows import build_text_batch_processor
from halo.data.preprocessed import tokenization  # noqa: F401  (the text map's module, imported as the kit does)
from tests.cpu.data.test_native_bpe import _ADDED, _QWEN, _tokenizer

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs a C compiler")

EIGHT_MB = 8 * 1024 * 1024
ODD_ROWS = [
    "",
    " ",
    "\n",
    "a",
    "\u00e9",
    "\u0301",
    "e\u0301",
    "a\u0323\u0300",
    "a\u0300\u0323",
    "\uac01",
    "\u1100\u1161\u11a8",
    "\ud7a3",
    "".join(_ADDED),
    "".join(_ADDED[:2]) * 50,
    "<|start|>",
    "\x00",
    "\U0010ffff",
    "\U0001f600",
    "x" * 383 + "\u00e9",
]


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    return native_bpe.build_native_bpe_library(tmp_path_factory.mktemp("native_bpe_odd"))


def _stock_ids(backend, rows):
    return [encoding.ids for encoding in backend.encode_batch_fast(rows, add_special_tokens=False)]


def _assert_stock_ids(native, backend, rows):
    got = native.encode(rows, cap=None, eos=None, rejection=None)
    if got is None:
        return False  # refused to the stock path, announced by the encoder
    lengths, ids = got
    stock = _stock_ids(backend, rows)
    assert lengths.tolist() == [len(row) for row in stock]
    assert ids.tolist() == [token for row in stock for token in row]
    return True


@pytest.mark.parametrize("row", ODD_ROWS, ids=lambda row: repr(row)[:24])
def test_one_odd_row_gets_the_stock_ids(library, row):
    backend = _tokenizer(_QWEN, True)
    native = native_bpe.build_native_bpe(backend, str(library))
    assert native is not None
    assert _assert_stock_ids(native, backend, [row])


def test_every_odd_row_in_one_batch_and_a_batch_of_nothing(library):
    backend = _tokenizer(_QWEN, True)
    native = native_bpe.build_native_bpe(backend, str(library))
    assert _assert_stock_ids(native, backend, ODD_ROWS)
    lengths, ids = native.encode([], cap=None, eos=None, rejection=None)
    assert len(lengths) == 0 and len(ids) == 0


@pytest.mark.parametrize("composed", ["\u00e9", "\u00f1\u00fc", "\u00c5", "\uac01", "\u01d6", "\u1e0d\u0307"])
def test_composed_and_decomposed_text_encode_alike(library, composed):
    """The NFC normalizer is part of the tokenizer: both forms give the one id sequence the stock tokenizer gives."""
    backend = _tokenizer(_QWEN, True)
    native = native_bpe.build_native_bpe(backend, str(library))
    forms = [unicodedata.normalize(form, f"x {composed} y") for form in ("NFC", "NFD", "NFKD")]
    assert _assert_stock_ids(native, backend, forms)
    lengths, ids = native.encode(forms[:2], cap=None, eos=None, rejection=None)
    rows = np.split(ids, np.cumsum(lengths)[:-1])
    assert rows[0].tolist() == rows[1].tolist()


def test_a_lone_surrogate_leaves_the_encoder_for_the_stock_path_and_raises_as_stock_does(library, monkeypatch):
    backend = _tokenizer(_QWEN, True)
    native = native_bpe.build_native_bpe(backend, str(library))
    for bad in ("\ud800", "\udfff", "a \ud800 b", "ok\udc00"):
        assert native.encode([bad], cap=None, eos=None, rejection=None) is None
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="</s>")
    monkeypatch.setenv(native_bpe.LIBRARY_ENV, "0")
    stock_map = build_text_batch_processor(tokenizer, 16, truncate=True, with_mask=True)
    monkeypatch.setenv(native_bpe.LIBRARY_ENV, str(library))
    native_map = build_text_batch_processor(tokenizer, 16, truncate=True, with_mask=True)
    for bad in ("\ud800", "fine", "\udfff x"):
        with pytest.raises(TypeError) as stock_error:
            stock_map({"text": [bad if bad != "fine" else "ok", "x\ud800"]})
        with pytest.raises(TypeError) as native_error:
            native_map({"text": [bad if bad != "fine" else "ok", "x\ud800"]})
        assert str(native_error.value) == str(stock_error.value)


def test_a_single_line_of_eight_megabytes_gets_the_stock_ids(library):
    backend = _tokenizer(_QWEN, True)
    native = native_bpe.build_native_bpe(backend, str(library))
    words = "The quick brown fox, it's 2024: naïve café 中文字符 é 😀 "
    line = (words * (EIGHT_MB // len(words.encode()) + 1)).encode()[:EIGHT_MB].decode("utf-8", errors="ignore")
    assert "\n" not in line and len(line.encode()) >= EIGHT_MB - 4
    assert _assert_stock_ids(native, backend, [line])


def test_eight_megabytes_of_one_piece_goes_stock_for_that_row_and_cuts_at_the_cap(library):
    """One piece past the encoder's scratch (384 bytes) is that row's stock encode; a cap still bounds the row."""
    backend = _tokenizer(_QWEN, True)
    native = native_bpe.build_native_bpe(backend, str(library))
    piece = "ab" * (1 << 17)
    assert _assert_stock_ids(native, backend, ["short", piece, "short"])
    lengths, ids = native.encode([piece], cap=16, eos=None, rejection=None)
    assert lengths.tolist() == [16] and ids.tolist() == backend.encode(piece, add_special_tokens=False).ids[:16]


def test_the_text_map_over_odd_rows_gives_the_stock_rows(library, monkeypatch):
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=_tokenizer(_QWEN, True), eos_token="</s>")
    batch = {"text": [*ODD_ROWS, None, ""]}
    monkeypatch.setenv(native_bpe.LIBRARY_ENV, "0")
    stock = build_text_batch_processor(tokenizer, 16, truncate=True, with_mask=True)(batch)
    monkeypatch.setenv(native_bpe.LIBRARY_ENV, str(library))
    native = build_text_batch_processor(tokenizer, 16, truncate=True, with_mask=True)(batch)
    assert native.to_pydict() == stock.to_pydict() and native.schema == stock.schema


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
