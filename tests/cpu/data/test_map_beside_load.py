#!/usr/bin/env python
"""A text map over saved encoder facts starts before its tokenizer has loaded and gives the rows of the map that
loads first; facts the loaded tokenizer does not give are refused and the map runs again with the tokenizer, as it
does for a row NFC changes."""

import copy
import json
import pickle
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import load_dataset
from tokenizers import normalizers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline import native_bpe, native_bpe_tables, parquet_pages
from halo.data.pipeline.coordinated_map import scratch_dataset_maps
from halo.data.preprocessed import tokenization
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.prepare_dataset_tool import load_tokenizer
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.model_loading.tokenizer_backend import DeferredTokenizer
from tests.cpu.data.test_native_bpe import _NFC, _QWEN, _TEXTS, _tokenizer

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs a C compiler")


def test_a_deferred_tokenizer_loads_at_first_use_and_is_that_tokenizer(tmp_path):
    PreTrainedTokenizerFast(tokenizer_object=_tokenizer(_QWEN, True)).save_pretrained(tmp_path)
    loads = []
    tokenizer = DeferredTokenizer(lambda: loads.append(1) or PreTrainedTokenizerFast.from_pretrained(tmp_path))
    assert type(tokenizer) is DeferredTokenizer and not loads
    assert len(tokenizer) > 256 and loads == [1]
    assert type(tokenizer) is PreTrainedTokenizerFast and (ids := tokenizer("ab cd")["input_ids"])
    for use in (lambda t: t, lambda t: pickle.loads(pickle.dumps(t)), copy.deepcopy):
        fresh = DeferredTokenizer(lambda: PreTrainedTokenizerFast.from_pretrained(tmp_path))
        assert use(fresh)("ab cd")["input_ids"] == ids and type(fresh) is PreTrainedTokenizerFast
    asked = DeferredTokenizer(lambda: PreTrainedTokenizerFast.from_pretrained(tmp_path))
    assert isinstance(asked, PreTrainedTokenizerFast) and not isinstance(asked, str)
    assert asked("ab cd")["input_ids"] == ids and type(asked) is PreTrainedTokenizerFast and loads == [1]


_DECOMPOSED = "cafe" + chr(0x301) + " au lait"


@pytest.fixture
def bake(request, tmp_path, monkeypatch):
    """(run, calls): ``run()`` tokenizes one Parquet file with a tokenizer loaded as the tool loads it, and ``calls``
    lists for each page map whether it ran beside the load and whether its rows were kept. A parameter gives the
    tokenizer's normalizer and more texts for the file, which holds no other row that normalizer changes.
    ``run.stock()`` gives the rows of the stock read's map."""
    normalizer, extra = getattr(request, "param", (_NFC, ()))
    nfc = normalizers.NFC().normalize_str
    monkeypatch.delenv(native_bpe.LIBRARY_ENV, raising=False)
    monkeypatch.setenv("HALO_SCRATCH", str(tmp_path / "scratch"))
    folder = tmp_path / "tokenizer"
    backend = _tokenizer(_QWEN, True, normalizer)
    PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<|end|>").save_pretrained(folder)
    # A piece over the encoder's 384 byte cap goes to the stock rows, which a saved encoder has no tokenizer for.
    texts = [t for t in _TEXTS if len(t.encode()) <= 384 and (normalizer is None or nfc(t) == t)] * 40 + list(extra)
    pq.write_table(pa.table({"text": texts}), path := str(tmp_path / "in.parquet"), data_page_size=4096)
    config = PreprocessingConfig(model_name_or_path=str(folder), mode="text", pack_sequences=True, max_length=64)
    calls, tokenize = [], parquet_pages.ParquetPages.tokenize

    def traced(self, *args, beside=None, **kwargs):
        rows = tokenize(self, *args, beside=beside, **kwargs)
        calls.append((beside is not None, rows is not None))
        return rows

    monkeypatch.setattr(parquet_pages.ParquetPages, "tokenize", traced)
    runs = iter(range(100))

    def run():
        with scratch_dataset_maps(str(tmp_path / f"maps-{next(runs)}")):
            tokenizer = load_tokenizer(config)
            rows = tokenize_dataset(parquet_pages.open_parquet_pages(path)["train"], tokenizer, config)
            return rows["input_ids"], tokenizer

    def stock():
        with scratch_dataset_maps(str(tmp_path / "maps-stock")):
            rows = load_dataset("parquet", data_files=path, split="train", cache_dir=str(tmp_path / "hf"))
            return tokenize_dataset(rows, load_tokenizer(config), config)["input_ids"]

    run.stock = stock
    return run, calls


def test_the_map_beside_the_load_gives_the_rows_of_the_map_that_loads_first(bake):
    run, calls = bake
    first, _ = run()
    assert calls == [(False, True)]  # nothing saved yet: the tokenizer loads, then the map runs
    second, tokenizer = run()
    assert calls[1:] == [(True, True)] and second == first
    assert isinstance(tokenizer, PreTrainedTokenizerFast)  # loaded beside the map, to check the saved facts


def test_the_encoder_sources_key_the_map_beside_the_load_and_the_saved_facts(bake, monkeypatch):
    run, calls = bake
    names, name = [], parquet_pages.map_cache_file_name
    monkeypatch.setattr(parquet_pages, "map_cache_file_name", lambda *a, **k: names.append(name(*a, **k)) or names[-1])
    for _ in range(3):
        run()
    monkeypatch.setattr(tokenization, "SEMANTICS", "an edited encoder")
    run()
    assert calls == [(False, True), (True, True), (True, True), (True, True)]
    beside = [Path(name).name for name in names[1:]]
    assert beside[0] == beside[1] != beside[2]
    monkeypatch.setattr(native_bpe, "SEMANTICS", "an edited encoder")
    run()
    assert calls[4:] == [(False, True)]  # facts saved under other sources are not read


def test_saved_facts_the_loaded_tokenizer_does_not_give_are_refused(bake, tmp_path):
    run, calls = bake
    first, _ = run()
    (saved,) = (tmp_path / "scratch").glob("halo-compiled/native_bpe-*/tokenizer-*.json")
    facts = json.loads(saved.read_text())
    saved.write_text(json.dumps({**facts, "eos": facts["eos"] + 1}))
    second, _ = run()
    assert calls[1:] == [(True, False), (False, True)] and second == first
    assert json.loads(saved.read_text()) == facts  # the map that loaded first saved the facts again


def test_a_batch_the_saved_encoder_does_not_take_runs_again_with_the_tokenizer(bake, monkeypatch):
    run, calls = bake
    first, _ = run()
    monkeypatch.setattr(native_bpe.NativeBpe, "encode", lambda self, *args, **kwargs: None)
    second, _ = run()
    assert calls[1:] == [(True, False), (False, True)] and second == first


@pytest.mark.parametrize("bake", [(_NFC, ())], indirect=True)
def test_an_nfc_tokenizer_maps_beside_its_load(bake):
    run, calls = bake
    first, _ = run()
    second, _ = run()
    assert calls == [(False, True), (True, True)] and second == first == run.stock()


@pytest.mark.parametrize("bake", [(_NFC, (_DECOMPOSED,))], indirect=True)
def test_a_row_nfc_changes_runs_again_with_the_tokenizer(bake):
    run, calls = bake
    first, _ = run()
    second, _ = run()
    assert normalizers.NFC().normalize_str(_DECOMPOSED) != _DECOMPOSED, "control: NFC changes the row"
    assert calls[1:] == [(True, False), (False, True)] and second == first == run.stock()


_LONG = "a" * 2000 + " and a tail"


@pytest.mark.parametrize("bake", [(_NFC, (_LONG,))], indirect=True)
def test_a_piece_over_the_cap_runs_again_with_the_tokenizer(bake):
    run, calls = bake
    first, _ = run()
    second, _ = run()
    encoder = native_bpe.build_native_bpe(_tokenizer(_QWEN, True))
    assert encoder.encode([_LONG], None, None, None) is not None, "control: with its tokenizer the row goes stock"
    saved = native_bpe.NativeBpe(encoder.library, None, encoder.tables, "saved")
    assert saved.encode([_LONG], None, None, None) is None, "control: a saved encoder has no tokenizer for it"
    assert calls[1:] == [(True, False), (False, True)] and second == first == run.stock()


def test_a_saved_nfc_encoder_takes_the_rows_nfc_keeps(tmp_path, monkeypatch):
    monkeypatch.delenv(native_bpe.LIBRARY_ENV, raising=False)
    monkeypatch.setenv("HALO_SCRATCH", str(tmp_path))
    backend = _tokenizer(_QWEN, True, _NFC)
    PreTrainedTokenizerFast(tokenizer_object=backend).save_pretrained(tmp_path / "t")
    loaded = native_bpe.build_native_bpe(backend)
    facts = {"tables": native_bpe_tables.tables_name(backend.to_str()), "eos": None}
    native_bpe.save_encoder_facts(tmp_path / "t" / "tokenizer.json", facts)
    saved, _ = native_bpe.saved_encoder(tmp_path / "t" / "tokenizer.json")
    kept = ["plain words", "caf" + chr(0xE9) + " composed"]
    lengths, ids = saved.encode(kept, None, None, None)
    stock = backend.encode_batch(kept, add_special_tokens=False)
    assert [len(e.ids) for e in stock] == lengths.tolist() and [i for e in stock for i in e.ids] == ids.tolist()
    assert saved.encode([*kept, _DECOMPOSED], None, None, None) is None
    assert saved.encode(kept, None, None, None, special=True) is None
    assert loaded.encode([*kept, _DECOMPOSED], None, None, None) is not None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
