#!/usr/bin/env python
"""The pack inside the page map gives the rows of the tokenize and pack stages in turn: every worker holds whole pack
windows, a page a range cuts gives only its rows, and a rejected row leaves the split to the stages. It also runs
on a saved encoder beside the tokenizer's load."""

import shutil
from typing import get_args

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, load_dataset
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline import native_bpe, parquet_pages, text_rows
from halo.data.pipeline.coordinated_map import (
    PACK_BATCH_ROWS,
    coordinated_pack,
    pack_whole_windows,
    scratch_dataset_maps,
)
from halo.data.pipeline.rejected_rows import RejectedRows
from halo.data.pipeline.text_rows import build_text_batch_processor
from halo.data.preprocessed import tokenization
from halo.data.preprocessed.metadata import PreprocessingConfig, _PackingStrategy
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.preprocessed.prepare_dataset_tool import load_tokenizer
from halo.data.preprocessed.tokenization import tokenize_dataset, tokenize_packed
from tests.cpu.data.test_native_bpe import _QWEN, _TEXTS, _tokenizer

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs a C compiler")

_WORDS = ["alpha", "beta", "gamma", "delta", "<unk>"]
_ROWS = 3 * PACK_BATCH_ROWS + 500
_SEQ_LENGTH = 32


def _write(path, empty_row=None) -> str:
    """Documents of 1 to 70 words in small pages and row groups, so every worker's range cuts a page."""
    rng = np.random.default_rng(0)
    texts = [" ".join(rng.choice(_WORDS[:4], size=1 + int(rng.integers(70)))) for _ in range(_ROWS)]
    if empty_row is not None:
        texts[empty_row] = ""
    pq.write_table(pa.table({"id": range(_ROWS), "text": texts}), path, row_group_size=700, data_page_size=4096)
    return str(path)


def _stock(path, tmp_path) -> Dataset:
    return load_dataset("parquet", data_files=path, split="train", cache_dir=str(tmp_path / "hf"))


def _fast_tokenizer() -> PreTrainedTokenizerFast:
    backend = Tokenizer(models.WordLevel({word: i for i, word in enumerate(_WORDS)}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", eos_token="<unk>")


def _config(strategy: str, workers: int, length: int = _SEQ_LENGTH) -> PreprocessingConfig:
    return PreprocessingConfig(
        model_name_or_path="local",
        mode="text",
        max_length=length,
        append_eos=False,
        pack_sequences=True,
        packing_strategy=strategy,
        num_proc=workers,
    )


def _rows(dataset: Dataset) -> dict[str, list]:
    return dataset.with_format(None)[:]


def _utf8_ids(batch):
    texts = batch["text"]
    assert isinstance(texts, pa.StringArray) and texts.offset == 0
    return pa.table({"input_ids": [list(text.encode()) for text in texts.to_pylist()]})


def _row_count(rows: pa.Table) -> pa.Table:
    return pa.table({"rows": [len(rows)]})


def test_every_worker_holds_whole_windows_and_a_cut_page_gives_only_its_rows(tmp_path):
    path = _write(tmp_path / "in.parquet")
    with scratch_dataset_maps(str(tmp_path / "maps")):
        pages = parquet_pages.ParquetPages(path, path)
        held = pages.tokenize(
            _utf8_ids,
            "text",
            desc="t",
            num_proc=3,
            cache_key_extras={"case": "count"},
            window=PACK_BATCH_ROWS,
            finish=_row_count,
        )["rows"]
        assert len(held) == 3 and sum(held) == _ROWS
        assert all(count and count % PACK_BATCH_ROWS == 0 for count in held[:-1])

        ids = pages.tokenize(
            _utf8_ids, "text", desc="t", num_proc=3, cache_key_extras={"case": "rows"}, window=PACK_BATCH_ROWS
        )
        assert ids["input_ids"] == [list(text.encode()) for text in _stock(path, tmp_path)["text"]]


def test_a_window_past_the_rows_gives_one_worker_every_row(tmp_path):
    path = _write(tmp_path / "in.parquet")
    with scratch_dataset_maps(str(tmp_path / "maps")):
        held = parquet_pages.ParquetPages(path, path).tokenize(
            _utf8_ids, "text", desc="t", num_proc=3, cache_key_extras={}, window=2 * _ROWS, finish=_row_count
        )
        assert held["rows"] == [_ROWS]


@pytest.mark.parametrize("workers", [1, 3])
@pytest.mark.parametrize("strategy", get_args(_PackingStrategy))
def test_the_packed_rows_are_those_of_the_tokenize_and_pack_stages(strategy, workers, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("HALO_DATASET_NUM_PROC", str(workers))
    path, config = _write(tmp_path / "in.parquet"), _config(strategy, workers)

    packed = tokenize_packed(parquet_pages.ParquetPages(path, path), _fast_tokenizer(), config)
    tokenized = tokenize_dataset(_stock(path, tmp_path), _fast_tokenizer(), config)
    staged = coordinated_pack(tokenized, seq_length=_SEQ_LENGTH, strategy=strategy, num_proc=workers)

    assert packed is not None
    assert len(staged) != len(tokenized) == _ROWS, "control: the pack changes the rows"
    assert _rows(packed) == _rows(staged)
    assert packed.features == staged.features
    assert packed.format == staged.format


def test_the_strategy_and_the_length_key_the_map(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    path = _write(tmp_path / "in.parquet")
    packed = {}
    with scratch_dataset_maps(str(tmp_path / "maps")):
        for strategy, length in (("bfd", _SEQ_LENGTH), ("wrapped", _SEQ_LENGTH), ("bfd", 2 * _SEQ_LENGTH)):
            config = _config(strategy, 2, length)
            rows = tokenize_packed(parquet_pages.ParquetPages(path, path), _fast_tokenizer(), config)
            packed[strategy, length] = _rows(rows)["input_ids"]
    assert len({len(rows) for rows in packed.values()}) == 3  # no map read another one's rows back


def test_the_pack_inside_the_map_runs_beside_the_tokenizers_load(tmp_path, monkeypatch):
    monkeypatch.delenv(native_bpe.LIBRARY_ENV, raising=False)
    monkeypatch.setenv("HALO_SCRATCH", str(tmp_path / "scratch"))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    folder = tmp_path / "tokenizer"
    PreTrainedTokenizerFast(tokenizer_object=_tokenizer(_QWEN, True), eos_token="<|end|>").save_pretrained(folder)
    # A saved encoder takes no stock row: none holds a piece over the cap, and NFC leaves each row as it is.
    texts = [t for t in _TEXTS if t and len(t.encode()) <= 384 and normalizers.NFC().normalize_str(t) == t]
    texts *= 2 * PACK_BATCH_ROWS // len(texts) + 1
    pq.write_table(pa.table({"text": texts}), path := str(tmp_path / "in.parquet"), data_page_size=4096)
    config = PreprocessingConfig(
        model_name_or_path=str(folder), mode="text", pack_sequences=True, max_length=64, num_proc=2
    )
    beside, tokenize = [], parquet_pages.ParquetPages.tokenize

    def traced(self, *args, **kwargs):
        beside.append("beside" in kwargs)
        return tokenize(self, *args, **kwargs)

    monkeypatch.setattr(parquet_pages.ParquetPages, "tokenize", traced)

    def run():
        with scratch_dataset_maps(str(tmp_path / f"maps-{len(beside)}")):
            return _rows(tokenize_packed(parquet_pages.ParquetPages(path, path), load_tokenizer(config), config))

    first, second = run(), run()
    assert beside == [False, True]  # nothing saved at first, then the map starts before the tokenizer loads
    tokenized = tokenize_dataset(_stock(path, tmp_path), load_tokenizer(config), config)
    staged = coordinated_pack(tokenized, seq_length=64, strategy=config.packing_strategy, num_proc=2)
    assert len(staged) != len(tokenized) > 2 * PACK_BATCH_ROWS, "control: the pack changes the rows"
    assert first == second == _rows(staged)


@pytest.mark.parametrize("workers", [1, 3])
def test_a_rejected_row_leaves_the_split_to_the_stages(workers, tmp_path, monkeypatch):
    """An empty document is dropped before the pack, which moves every later window: the bake still stores the rows of
    the stock read's bake."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("HALO_DATASET_NUM_PROC", str(workers))
    path, config = _write(tmp_path / "in.parquet", empty_row=PACK_BATCH_ROWS + 234), _config("bfd", workers)

    assert tokenize_packed(parquet_pages.ParquetPages(path, path), _fast_tokenizer(), config) is None
    baked = preprocess_dataset(parquet_pages.open_parquet_pages(path), _fast_tokenizer(), config)["train"]
    stock = preprocess_dataset(_stock(path, tmp_path), _fast_tokenizer(), config)["train"]
    assert _rows(baked) == _rows(stock)
    assert sum(len(lengths) for lengths in stock["seq_lengths"]) == _ROWS - 1


@pytest.mark.parametrize("rejected", ["", None])
def test_the_fused_maps_processor_refuses_a_rejected_text_before_it_encodes(rejected, monkeypatch):
    monkeypatch.setattr(text_rows, "build_text_encoder", lambda tokenizer: lambda texts: pytest.fail("encoded"))
    process = build_text_batch_processor(_fast_tokenizer(), max_length=_SEQ_LENGTH, refuse_rejected=True)
    with pytest.raises(RejectedRows):
        process({"text": pa.array(["alpha beta", rejected, "gamma"], pa.string())})


@pytest.mark.parametrize("rows", [1, PACK_BATCH_ROWS + 1])
def test_a_file_of_few_rows_packs_as_the_stages(rows, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("HALO_DATASET_NUM_PROC", "16")
    config = _config("bfd", 16)
    texts = [f"alpha beta gamma delta {_WORDS[row % 4]}" for row in range(rows)]
    pq.write_table(pa.table({"text": texts}), path := str(tmp_path / "in.parquet"), data_page_size=4096)

    packed = tokenize_packed(parquet_pages.ParquetPages(path, path), _fast_tokenizer(), config)
    tokenized = tokenize_dataset(_stock(path, tmp_path), _fast_tokenizer(), config)
    staged = coordinated_pack(tokenized, seq_length=_SEQ_LENGTH, strategy="bfd", num_proc=16)

    assert packed is not None and _rows(packed) == _rows(staged)


def test_the_encoder_sources_key_the_packed_map(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    path, config = _write(tmp_path / "in.parquet"), _config("bfd", 2)
    names, name = [], parquet_pages.map_cache_file_name
    monkeypatch.setattr(parquet_pages, "map_cache_file_name", lambda *a, **k: names.append(name(*a, **k)) or names[-1])
    with scratch_dataset_maps(str(tmp_path / "maps")):
        for sources in (tokenization.SEMANTICS, tokenization.SEMANTICS, "an edited encoder"):
            monkeypatch.setattr(tokenization, "SEMANTICS", sources)
            assert tokenize_packed(parquet_pages.ParquetPages(path, path), _fast_tokenizer(), config) is not None
    assert names[0] == names[1] != names[2]


def test_a_bake_of_a_clean_file_stores_the_stock_bakes_rows(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("HALO_DATASET_NUM_PROC", "3")
    path, config = _write(tmp_path / "in.parquet"), _config("bfd", 3)

    baked = preprocess_dataset(parquet_pages.open_parquet_pages(path), _fast_tokenizer(), config)["train"]
    stock = preprocess_dataset(_stock(path, tmp_path), _fast_tokenizer(), config)["train"]
    assert _rows(baked) == _rows(stock)
    assert baked.features == stock.features


def test_another_input_or_an_unpacked_bake_is_left_before_any_work(tmp_path):
    path = _write(tmp_path / "in.parquet")
    untouched = object()  # a tokenizer the fused pack would have to read
    assert tokenize_packed(Dataset.from_dict({"text": ["alpha"]}), untouched, _config("bfd", 1)) is None
    unpacked = PreprocessingConfig(model_name_or_path="local", mode="text", max_length=_SEQ_LENGTH)
    assert tokenize_packed(parquet_pages.ParquetPages(path, path), untouched, unpacked) is None


@pytest.mark.parametrize("strategy", get_args(_PackingStrategy))
def test_whole_windows_pack_as_the_pack_stage_and_refuse_a_rejected_row(strategy, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    rng = np.random.default_rng(1)
    ids = [rng.integers(1, 1000, 1 + int(rng.integers(70))).tolist() for _ in range(2 * PACK_BATCH_ROWS + 300)]
    documents = Dataset.from_dict({"input_ids": ids})

    packed = pack_whole_windows(documents.with_format("arrow")[:], _SEQ_LENGTH, strategy)
    staged = coordinated_pack(documents, _SEQ_LENGTH, strategy, num_proc=1)
    assert packed.to_pydict() == _rows(staged)

    with pytest.raises(RejectedRows):
        pack_whole_windows(pa.table({"input_ids": [[1, 2], [], [3]]}), _SEQ_LENGTH, strategy)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
