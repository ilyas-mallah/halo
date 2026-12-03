#!/usr/bin/env python
"""The compiled byte level encoder gives the stock tokenizer's ids on both split grammars it covers, with and without
the whole word lookup, around added tokens, and leaves every other configuration to the stock path."""

import ctypes
import json
import os
import pickle
import shutil
import subprocess
import sys
import unicodedata

import numpy as np
import pyarrow as pa
import pytest
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline import compiled_library, native_bpe
from halo.data.pipeline.text_rows import build_text_batch_processor

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs a C compiler")

_CORPUS = [
    "The quick brown fox jumps over the lazy dog. It's 2024, we'll see 12345 items!",
    "HelloWORLD McDonald's DON'T they're I've naïve café ǅungla İstanbul ΣΊΣΥΦΟΣ кириллица",
    "中文字符 日本語のテキスト 한국어 ไทย हिन्दी العربية 😀👍🏽 \t\n\r\n  spaces   and\ttabs",
    "é ä ½ Ⅻ ٣٤٥ x² H₂O http://example.com/a?b=c <html></div> ===== ----- ____",
] * 20
_ADDED = ["<|start|>", "<|end|>", "[INST]", "<s>", "</s>", "<|im|>", "<"]
_TEXTS = [
    "",
    " ",
    "a",
    "'s",
    "Hello WORLD, it's McDonald'S and DON'T we'll x'ſ",
    "HelloWORLD camelCaseWord ALLCAPS123 ǅungla ʰello ﬁne",
    "1234567 3.14 ٣٤٥ Ⅻ ½ ²³ १२३ 99 bottles",
    "  leading and trailing  ",
    "a\n\nb \n c\t\n\r\nd   e　f g\u0085h\x0bi\x0c",
    "é ́abc  ́ ä́ naïve",
    "😀👍🏽👨‍👩‍👧🇳🇱 中文字符 日本語 한국어 ไทย हिन्दी العربية עברית",
    "?!\n/ ...// \r\n/ <html></div> A.B.C. e.g.",
    "<|start|>user<|end|> [INST] hi [/INST] <s>x</s> <|start <|im|><<",
    "<|start|>\u0301x <s>e\u0301 \u212b \u1100\u1161 'tis 'S 'Re don'T",
    "x" * 3000,
    "ab" * 700 + " " * 300 + "=" * 600,
    "日" * 400 + "\n" * 60,
    "\U0010ffff￿\U000e0001͸\x00\x7f",
]
_O200K, _TEKKEN, _QWEN = (
    next(p for p, settings in native_bpe._GRAMMARS.items() if settings == wanted)
    for wanted in ((0, 1, 3), (0, 0, 1), (1, 1, 1))
)
_NFC = {"type": "NFC"}


def _tokenizer(pattern: str, ignore_merges: bool, normalizer=None) -> Tokenizer:
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), "isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=700, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False
    )
    backend.train_from_iterator(_CORPUS, trainer)
    backend.add_special_tokens(_ADDED)
    spec = json.loads(backend.to_str())
    spec["model"]["ignore_merges"] = ignore_merges
    spec["normalizer"] = normalizer
    return Tokenizer.from_str(json.dumps(spec))


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    return native_bpe.build_native_bpe_library(tmp_path_factory.mktemp("native_bpe"))


@pytest.mark.parametrize("pattern", [_O200K, _TEKKEN, _QWEN], ids=["o200k", "tekken", "qwen"])
@pytest.mark.parametrize("ignore_merges", [True, False])
@pytest.mark.parametrize("normalizer", [None, _NFC], ids=["raw", "nfc"])
def test_native_ids_match_the_stock_tokenizer(library, pattern, ignore_merges, normalizer):
    """Under NFC the rows the normalizer changes (decomposed accents) take the stock call, the rest the scanner."""
    backend = _tokenizer(pattern, ignore_merges, normalizer)
    native = native_bpe.build_native_bpe(backend, str(library))
    assert native is not None
    lengths, ids = native.encode(_TEXTS, cap=None, eos=None, rejection=None)
    stock = [encoding.ids for encoding in backend.encode_batch_fast(_TEXTS, add_special_tokens=False)]
    assert lengths.tolist() == [len(row) for row in stock]
    assert ids.tolist() == [token for row in stock for token in row]


def _nfc_stop() -> np.ndarray:
    stop = native_bpe.unicode_classes(None) & native_bpe._NFC_STOP_BIT != 0
    stop[0xD800:0xE000] = False
    return stop


def test_code_points_outside_the_nfc_stop_set_are_nfc_on_their_own():
    """Each one after a newline, which composes with nothing, so one crate call checks them all."""
    clean = np.flatnonzero(~_nfc_stop())
    clean = clean[(clean >= 0x80) & ((clean < 0xD800) | (clean >= 0xE000))]
    text = "".join("\n" + chr(cp) for cp in clean)
    assert normalizers.NFC().normalize_str(text) == text


def test_every_second_character_of_a_canonical_pair_stops():
    stop = _nfc_stop()
    for cp in range(0x80, 0x110000):
        parts = unicodedata.decomposition(chr(cp)).split()
        if len(parts) == 2 and not parts[0].startswith("<"):
            assert stop[int(parts[1], 16)], hex(cp)


def test_the_nfc_scan_marks_rows_with_a_stop_code_point(library):
    native = native_bpe.build_native_bpe(_tokenizer(_QWEN, True, _NFC), str(library))
    texts = [*_TEXTS, None, "cafe\u0301", "caf\u00e9", "\uac00\u11a8", "\uac00", "\U00011935\U00011930"]
    stop = _nfc_stop()
    expected = [i for i, t in enumerate(texts) if t and any(stop[ord(c)] for c in t)]
    assert native._nfc_candidates(pa.array(texts, pa.string())) == expected
    rows = [t for t in texts if t is not None]
    stock = [e.ids for e in native.backend.encode_batch_fast(rows, add_special_tokens=False)]
    assert native.encode(rows, cap=None, eos=None, rejection=None)[1].tolist() == [t for row in stock for t in row]


def test_other_configurations_stay_on_the_stock_path(library, monkeypatch):
    assert native_bpe.build_native_bpe(_tokenizer(_O200K, True, normalizer={"type": "NFKC"}), str(library)) is None
    assert native_bpe.build_native_bpe(_tokenizer(r"\p{L}+|\s+|[^\s\p{L}]+", True), str(library)) is None
    monkeypatch.setenv(native_bpe.LIBRARY_ENV, "0")
    assert native_bpe.build_native_bpe(_tokenizer(_O200K, True)) is None


def test_a_failed_build_says_so_and_leaves_the_stock_path(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv(native_bpe.LIBRARY_ENV, raising=False)
    monkeypatch.setenv("HALO_SCRATCH", str(tmp_path))
    monkeypatch.setenv("CC", str(tmp_path / "no-such-compiler"))
    assert native_bpe.build_native_bpe(_tokenizer(_O200K, True)) is None
    assert "fell back to the STOCK path" in capsys.readouterr().err


def test_the_prebuild_exits_nonzero_on_a_stock_fallback(tmp_path):
    command = [sys.executable, "-m", "halo.data.pipeline.prebuild", str(tmp_path)]
    env = {**os.environ, "CC": str(tmp_path / "no-such-compiler")}
    assert subprocess.run(command, env=env, capture_output=True, cwd=compiled_library._REPO).returncode == 1
    assert subprocess.run(command, capture_output=True, cwd=compiled_library._REPO).returncode == 0
    unset = {k: v for k, v in os.environ.items() if k != "HALO_SCRATCH"}
    assert subprocess.run(command[:-1], env=unset, capture_output=True, cwd=compiled_library._REPO).returncode != 0


def test_the_prebuild_saves_the_tables_a_launch_looks_up(tmp_path):
    folder = tmp_path / "tokenizer"
    PreTrainedTokenizerFast(tokenizer_object=_tokenizer(_O200K, True)).save_pretrained(folder)
    command = [sys.executable, "-m", "halo.data.pipeline.prebuild", str(tmp_path / "s"), "--tokenizer", str(folder)]
    assert subprocess.run(command, capture_output=True, cwd=compiled_library._REPO).returncode == 0
    (saved,) = (tmp_path / "s").glob("native_bpe-*/tables-*.npz")
    library = next(saved.parent.glob("*.so"))
    backend = PreTrainedTokenizerFast.from_pretrained(folder).backend_tokenizer
    assert native_bpe._saved_tables(backend, library) is not None
    assert list(saved.parent.glob("tables-*.npz")) == [saved]


def test_batches_the_encoder_cannot_take_go_the_stock_way(library, monkeypatch, capsys):
    """A chunked array (Arrow splits a batch over 2 GiB), a negative cap and any failure inside the call."""
    native = native_bpe.build_native_bpe(_tokenizer(_O200K, True), str(library))
    assert native.encode(_TEXTS, cap=-1, eos=None, rejection=None)[0].tolist() == [0] * len(_TEXTS)
    make_array = pa.array
    with monkeypatch.context() as patch:
        patch.setattr(native_bpe.pa, "array", lambda texts, kind: pa.chunked_array([make_array(texts, kind)]))
        assert native.encode(_TEXTS, cap=None, eos=None, rejection=None) is None
    compiled_library.report_unavailable.cache_clear()
    with monkeypatch.context() as patch:
        patch.setattr(native.lib, "native_bpe_encode", lambda *args: 1 / 0)
        assert native.encode(_TEXTS, cap=None, eos=None, rejection=None) is None
    assert "ZeroDivisionError" in capsys.readouterr().err


def test_a_library_that_does_not_load_says_so(tmp_path, capsys):
    broken = tmp_path / "native_bpe.so"
    broken.write_bytes(b"not a library")
    compiled_library.report_unavailable.cache_clear()
    assert native_bpe.build_native_bpe(_tokenizer(_O200K, True), str(broken)) is None
    assert "fell back to the STOCK path" in capsys.readouterr().err


def test_an_unwritable_scratch_runs_stock_and_says_so(monkeypatch, tmp_path, capsys):
    locked = tmp_path / "locked"
    locked.mkdir(mode=0o500)
    monkeypatch.delenv(native_bpe.LIBRARY_ENV, raising=False)
    monkeypatch.setenv("HALO_SCRATCH", str(locked))
    assert native_bpe.build_native_bpe(_tokenizer(_TEKKEN, True)) is None
    assert "fell back to the STOCK path" in capsys.readouterr().err


def test_a_scratch_inside_the_repo_runs_stock_and_says_so(monkeypatch, capsys):
    monkeypatch.delenv(native_bpe.LIBRARY_ENV, raising=False)
    monkeypatch.setenv("HALO_SCRATCH", str(compiled_library._REPO / "x"))
    compiled_library.report_unavailable.cache_clear()
    assert native_bpe.build_native_bpe(_tokenizer(_O200K, True)) is None
    assert capsys.readouterr().err.count("fell back to the STOCK path") == 1


def test_a_partial_build_is_built_again(tmp_path):
    first = native_bpe.build_native_bpe_library(tmp_path)
    native_bpe._classes_file(first).unlink()
    assert native_bpe.build_native_bpe_library(tmp_path) == first
    assert native_bpe._classes_file(first).is_file()
    classes = native_bpe._classes_file(first).read_bytes()
    native_bpe._classes_file(first).write_bytes(bytes(len(classes)))  # other bytes under the same name
    assert native_bpe.build_native_bpe_library(tmp_path) == first
    assert native_bpe._classes_file(first).read_bytes() == classes


def test_a_library_that_builds_but_does_not_load_is_stock(monkeypatch, tmp_path, capsys):
    fake = tmp_path / "cc"
    fake.write_text('#!/bin/sh\nwhile [ "$1" != -o ]; do shift; done\necho junk > "$2"\n')
    fake.chmod(0o755)
    monkeypatch.setenv("CC", str(fake))
    compiled_library.report_unavailable.cache_clear()
    assert native_bpe.build_native_bpe_library(tmp_path / "s") is None
    assert "fell back to the STOCK path" in capsys.readouterr().err
    assert list((tmp_path / "s").iterdir()) == []


def test_a_library_on_a_noexec_mount_loads_through_memfd(library, monkeypatch):
    real = ctypes.CDLL

    def noexec(name, *args, **kw):
        if name == str(library):
            raise OSError("failed to map segment from shared object")
        return real(name, *args, **kw)

    monkeypatch.setattr(compiled_library.ctypes, "CDLL", noexec)
    assert native_bpe.load_library(library).native_bpe_open


def test_a_relative_scratch_builds_in_the_temp_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("HALO_SCRATCH", "halo-scratch")
    monkeypatch.setattr(compiled_library.tempfile, "gettempdir", lambda: str(tmp_path))
    assert native_bpe.build_native_bpe_library().parents[1] == tmp_path / "halo-compiled"


def test_a_damaged_saved_table_is_built_again(library, capsys):
    backend = _tokenizer(_TEKKEN, False)
    expected = native_bpe.build_native_bpe(backend, str(library)).encode(_TEXTS, None, None, None)[1].tolist()
    for saved in library.parent.glob("tables-*.npz"):
        saved.write_bytes(b"")
    native = native_bpe.build_native_bpe(backend, str(library))
    assert native.encode(_TEXTS, None, None, None)[1].tolist() == expected
    assert "rebuilds the damaged table" in capsys.readouterr().err


def test_the_added_order_has_an_entry_per_added_token():
    """The C side copies one order entry per added token, single byte ones included."""
    tokens = [{"content": text, "id": i} for i, text in enumerate(_ADDED)]
    text, offsets, ids, buckets, order, single = native_bpe._added_tables(tokens)
    assert len(order) == len(ids) == len(_ADDED)


def test_bytes_that_are_not_utf8_stay_inside_the_row(library):
    """A truncated or invalid sequence at the end of an exactly sized buffer is read as one byte."""
    native = native_bpe.build_native_bpe(_tokenizer(_QWEN, True), str(library))
    for raw in (b"a\xf0", b"a\xff", b"a\xe2\x96", b"\xc0\x80x"):
        text = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        offsets = (ctypes.c_int32 * 2)(0, len(raw))
        lengths = np.empty(1, dtype=np.int32)
        out = np.empty(len(raw) + 1, dtype=np.int32)
        total = native.lib.native_bpe_encode(
            native.model,
            ctypes.addressof(offsets),
            ctypes.addressof(text),
            None,
            1,
            1 << 30,
            -1,
            -1,
            lengths.ctypes.data,
            out.ctypes.data,
        )
        assert 0 < total == lengths[0] <= len(raw)


def test_a_failed_scratch_allocation_encodes_the_batch_the_stock_way(library, monkeypatch):
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=_tokenizer(_O200K, True), eos_token="</s>")
    batch = {"text": list(_TEXTS[1:])}
    monkeypatch.setenv(native_bpe.LIBRARY_ENV, "0")
    stock = build_text_batch_processor(tokenizer, 16, truncate=True, with_mask=True)(batch)
    monkeypatch.setenv(native_bpe.LIBRARY_ENV, str(library))
    real = native_bpe._load(str(library))

    class NoMemory:
        def __getattr__(self, name):
            return getattr(real, name)

        def native_bpe_encode(self, *args):
            return -1

    monkeypatch.setattr(native_bpe, "_load", lambda path: NoMemory())
    assert (
        build_text_batch_processor(tokenizer, 16, truncate=True, with_mask=True)(batch).to_pydict()
        == stock.to_pydict()
    )


def test_saved_tables_give_the_same_ids(library):
    backend = _tokenizer(_QWEN, True, _NFC)
    built = native_bpe.build_native_bpe(backend, str(library))
    loaded = native_bpe.build_native_bpe(backend, str(library))
    assert list(library.parent.glob("tables-*.npz"))
    assert [a.tolist() for a in loaded.encode(_TEXTS, None, None, None)] == [
        a.tolist() for a in built.encode(_TEXTS, None, None, None)
    ]


def test_the_source_is_warning_free_iso_c11():
    """The build itself does not stop on warnings, so a compiler that warns differently still builds."""
    command = ["gcc", "-std=c11", "-pedantic", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", str(native_bpe._SOURCE)]
    assert subprocess.run(command, capture_output=True, text=True).stderr == ""


def test_the_build_is_named_by_its_source_and_reused(library):
    assert native_bpe.build_native_bpe_library(library.parents[1]) == library


def test_a_pickled_encoder_rebuilds_with_the_same_ids(library):
    native = native_bpe.build_native_bpe(_tokenizer(_TEKKEN, True), str(library))
    copy = pickle.loads(pickle.dumps(native))
    assert (
        copy.encode(_TEXTS, cap=None, eos=None, rejection=None)[1].tolist()
        == native.encode(_TEXTS, cap=None, eos=None, rejection=None)[1].tolist()
    )


@pytest.mark.parametrize("truncate", [True, False])
@pytest.mark.parametrize("with_mask", [True, False])
def test_the_text_map_gives_the_stock_rows(library, monkeypatch, truncate, with_mask):
    """Truncation, the EOS slot and rejected rows match, and a text Arrow cannot hold (a lone surrogate) goes to the
    stock call, which refuses it the same way."""
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=_tokenizer(_O200K, True), eos_token="</s>")
    batch = {"text": [*_TEXTS[1:], "", None]}
    surrogate = {"text": ["bad \ud800 text"]}
    monkeypatch.setenv(native_bpe.LIBRARY_ENV, "0")
    stock_map = build_text_batch_processor(tokenizer, 16, truncate=truncate, with_mask=with_mask)
    monkeypatch.setenv(native_bpe.LIBRARY_ENV, str(library))
    native_map = build_text_batch_processor(tokenizer, 16, truncate=truncate, with_mask=with_mask)
    stock, native = stock_map(batch), native_map(batch)
    assert native.to_pydict() == stock.to_pydict()
    assert native.schema == stock.schema
    with pytest.raises(TypeError) as stock_error:
        stock_map(surrogate)
    with pytest.raises(TypeError) as native_error:
        native_map(surrogate)
    assert str(native_error.value) == str(stock_error.value)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
