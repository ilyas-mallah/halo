#!/usr/bin/env python
"""The one pass pack and write (:func:`halo.data.pipeline.direct_artifact.pack_into_artifact`) leaves the artifact the
stock pack and ``save_to_disk`` leave: the same rows in the same order, the same schema message, the same sidecars
less the fingerprint, and a stream of the window batches that pyarrow's own writer would write byte for byte."""

from __future__ import annotations

import copy
import json
import logging
import os
import time

import numpy as np
import pyarrow as pa
import pytest
from datasets import Dataset, DatasetDict, load_from_disk

from halo.data.pipeline import coordinated_map, direct_artifact
from halo.data.pipeline.coordinated_map import _TRL_PACKERS, PACK_BATCH_ROWS, _pack_window, coordinated_pack
from halo.data.pipeline.direct_artifact import DATA_FILE, DirectArtifactRefused, pack_into_artifact
from halo.data.preprocessed import preparation
from halo.data.preprocessed.metadata import PreprocessingConfig
from tests.common.models import QWEN3_0_6B
from tests.common.tokenizers import load_cached_tokenizer

_SEQ_LENGTH = 64


def _real_pack(table, seq_length):
    """The pack the bake runs for bfd: gathered where that layout applies, TRL's otherwise."""
    return _pack_window(table, seq_length, "bfd")


def _patch_pack(monkeypatch, packer) -> None:
    monkeypatch.setattr(direct_artifact, "_pack_window", lambda table, seq_length, strategy: packer(table, seq_length))


def _documents(count: int, seed: int = 0, empty_every: int | None = None, width: pa.DataType | None = None) -> Dataset:
    """Tokenized rows as the encoder leaves them: ``input_ids`` and ``attention_mask``, some rows empty."""
    width = width or pa.int32()
    generator = np.random.default_rng(seed)
    lengths = generator.integers(1, 90, size=count)
    if empty_every:
        lengths[::empty_every] = 0
    ids = [generator.integers(0, 50_000, size=int(n)).tolist() for n in lengths]
    return Dataset(
        pa.table(
            {
                "input_ids": pa.array(ids, type=pa.list_(width)),
                "attention_mask": pa.array([[1] * len(row) for row in ids], type=pa.list_(pa.int8())),
            }
        )
    )


def _stock(documents: Dataset, directory, strategy: str, num_proc: int) -> Dataset:
    packed = coordinated_pack(documents, _SEQ_LENGTH, strategy=strategy, split="train", num_proc=num_proc)
    DatasetDict({"train": packed}).save_to_disk(str(directory))
    return load_from_disk(str(directory))["train"]


def _first_message(path) -> bytes:
    with open(path, "rb") as handle:
        head = handle.read(8)
        size = int.from_bytes(head[4:8], "little")
        return head + handle.read(size)


def _sidecars(directory) -> dict:
    train = directory / "train"
    state = json.loads((train / "state.json").read_text())
    state.pop("_fingerprint")
    return {
        "dict": json.loads((directory / "dataset_dict.json").read_text()),
        "state": state,
        "info": json.loads((train / "dataset_info.json").read_text()),
    }


@pytest.fixture(autouse=True)
def _isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "datasets-cache"))
    monkeypatch.setattr(coordinated_map, "_scratch_cache_dir", None)


@pytest.mark.parametrize("strategy", sorted(_TRL_PACKERS))
@pytest.mark.parametrize(
    ("count", "num_proc", "width"),
    [
        (2_503, 1, pa.int32()),
        (2_503, 3, pa.int32()),
        (7_000, 16, pa.int32()),
        (999, 4, pa.int64()),
        (1, 4, pa.int32()),
        (1_000, 2, pa.int64()),
        (3_001, 2, pa.int32()),
        (30_000, 13, pa.int32()),
    ],
)
def test_rows_schema_and_sidecars_equal_the_stock_pack_and_save(tmp_path, strategy, count, num_proc, width):
    documents = _documents(count, seed=count, width=width)
    stock = _stock(documents, tmp_path / "stock", strategy, num_proc)
    direct = pack_into_artifact(
        documents,
        str(tmp_path / "direct"),
        seq_length=_SEQ_LENGTH,
        strategy=strategy,
        split="train",
        num_proc=num_proc,
    )
    loaded = load_from_disk(str(tmp_path / "direct"))["train"]
    assert loaded.data.table.equals(stock.data.table), "packed rows differ from the stock pack"
    assert len(direct) == len(stock) == len(loaded)
    assert _first_message(tmp_path / "direct" / "train" / DATA_FILE) == _first_message(
        tmp_path / "stock" / "train" / DATA_FILE
    ), "the schema message (its HF feature metadata) differs"
    assert _sidecars(tmp_path / "direct") == _sidecars(tmp_path / "stock")
    assert sorted(os.listdir(tmp_path / "direct" / "train")) == sorted(os.listdir(tmp_path / "stock" / "train"))


def test_the_file_is_the_stream_pyarrow_writes_over_the_window_batches(tmp_path):
    documents = _documents(3_333, seed=5)
    pack_into_artifact(
        documents, str(tmp_path / "direct"), seq_length=_SEQ_LENGTH, strategy="bfd", split="train", num_proc=4
    )
    written = (tmp_path / "direct" / "train" / DATA_FILE).read_bytes()
    packer = _real_pack
    view = documents.remove_columns("attention_mask").with_format("arrow")
    windows = [packer(view[start : start + PACK_BATCH_ROWS], _SEQ_LENGTH) for start in range(0, 3_333, 1000)]
    sink = pa.BufferOutputStream()
    schema = pa.ipc.open_stream(pa.BufferReader(written)).schema
    with pa.ipc.new_stream(sink, schema) as writer:
        for window in windows:
            for batch in window.combine_chunks().to_batches():
                writer.write_batch(batch)
    assert written == sink.getvalue().to_pybytes(), "the one pass stream is not the stream pyarrow writes"
    assert [b.num_rows for b in pa.ipc.open_stream(pa.BufferReader(written))] == [w.num_rows for w in windows]


def test_a_window_that_packs_to_no_row_leaves_no_message(tmp_path, monkeypatch):
    documents = _documents(2_600, seed=4)
    view = documents.remove_columns("attention_mask").with_format("arrow")
    real = _real_pack
    second = view[1000:1001]["input_ids"][0].as_py()

    def packer(table, seq_length):
        packed = real(table, seq_length)
        return packed.slice(0, 0) if table.num_rows > 1 and table["input_ids"][0].as_py() == second else packed

    _patch_pack(monkeypatch, packer)
    pack_into_artifact(
        documents, str(tmp_path / "direct"), seq_length=_SEQ_LENGTH, strategy="bfd", split="train", num_proc=3
    )
    expected = pa.concat_tables([real(view[0:1000], _SEQ_LENGTH), real(view[2000:2600], _SEQ_LENGTH)])
    assert load_from_disk(str(tmp_path / "direct"))["train"].data.table.equals(expected)


def test_a_worker_that_fails_refuses_and_leaves_nothing(tmp_path, monkeypatch, capfd):
    documents = _documents(5_000, seed=9)
    real = _real_pack
    calls = {"count": 0}

    def failing(table, seq_length):
        calls["count"] += 1
        if calls["count"] > 2:
            raise RuntimeError("a packer that fails")
        return real(table, seq_length)

    _patch_pack(monkeypatch, failing)
    with pytest.raises(DirectArtifactRefused):
        pack_into_artifact(
            documents, str(tmp_path / "direct"), seq_length=_SEQ_LENGTH, strategy="bfd", split="train", num_proc=1
        )
    assert not (tmp_path / "direct" / "train").exists()
    assert not (tmp_path / "direct" / "dataset_dict.json").exists()
    assert "a packer that fails" in capfd.readouterr().err


def test_a_worker_that_waits_long_for_a_window_is_not_refused(tmp_path, monkeypatch):
    """Every worker below the root of the fork tree waits for the window before its own: the wait outlasts the 1024
    polls after which it checks that the root lives, and the root is not its parent."""
    documents = _documents(12_000, seed=8)
    real = _real_pack
    first = documents.data.column("input_ids")[0].as_py()

    def slow_first(table, seq_length):
        if table.num_rows > 1 and table["input_ids"][0].as_py() == first:
            time.sleep(1.0)
        return real(table, seq_length)

    _patch_pack(monkeypatch, slow_first)
    pack_into_artifact(
        documents, str(tmp_path / "direct"), seq_length=_SEQ_LENGTH, strategy="bfd", split="train", num_proc=8
    )
    view = documents.remove_columns("attention_mask").with_format("arrow")
    expected = pa.concat_tables([real(view[s : s + 1000], _SEQ_LENGTH) for s in range(0, 12_000, 1000)])
    assert load_from_disk(str(tmp_path / "direct"))["train"].data.table.equals(expected)


def test_a_packer_that_changes_its_schema_refuses(tmp_path, monkeypatch):
    documents = _documents(2_100, seed=3)
    real = _real_pack

    def widening(table, seq_length):
        packed = real(table, seq_length)
        if table.num_rows != 8 and table.num_rows == 1000:
            packed = packed.set_column(0, "input_ids", packed.column(0).cast(pa.list_(pa.int64())))
        return packed

    _patch_pack(monkeypatch, widening)
    with pytest.raises(DirectArtifactRefused, match="pack worker failed"):
        pack_into_artifact(
            documents, str(tmp_path / "direct"), seq_length=_SEQ_LENGTH, strategy="bfd", split="train", num_proc=3
        )
    assert not (tmp_path / "direct" / "train").exists()


def test_no_row_and_an_unknown_strategy_raise_as_the_stock_pack_does(tmp_path):
    documents = _documents(10)
    with pytest.raises(ValueError, match="Invalid packing strategy"):
        pack_into_artifact(
            documents, str(tmp_path / "a"), seq_length=_SEQ_LENGTH, strategy="nope", split="train", num_proc=2
        )
    with pytest.raises(ValueError, match="no rows"):
        pack_into_artifact(
            documents.select([]),
            str(tmp_path / "b"),
            seq_length=_SEQ_LENGTH,
            strategy="bfd",
            split="train",
            num_proc=2,
        )


def test_the_operation_log_lines_the_kit_clock_reads(tmp_path, caplog):
    with caplog.at_level(logging.INFO, logger=direct_artifact.logger.name):
        pack_into_artifact(
            _documents(1_500), str(tmp_path / "out"), seq_length=_SEQ_LENGTH, strategy="bfd", split="train", num_proc=2
        )
    lines = [r.getMessage() for r in caplog.records]
    assert lines == ["[packing the train split] Main (rank 0)...", "[packing the train split] Main (rank 0) completed"]


def _bake(tmp_path, name: str, direct: bool, monkeypatch, texts: list[str]) -> Dataset:
    """A bake on a copy of the cached tokenizer: the stock path leaves its settings on the one it is given, which the
    next test of the session takes from the cache."""
    monkeypatch.setenv(direct_artifact.SWITCH, "1" if direct else "0")
    config = PreprocessingConfig(
        model_name_or_path=QWEN3_0_6B,
        mode="text",
        max_length=64,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=3,
    )
    preparation.preprocess_dataset(
        Dataset.from_dict({"text": texts}),
        copy.deepcopy(load_cached_tokenizer(QWEN3_0_6B)),
        config,
        output_dir=str(tmp_path / name),
    )
    return load_from_disk(str(tmp_path / name))["train"]


def test_a_baked_text_split_is_the_same_with_the_one_pass_off_and_on(tmp_path, monkeypatch):
    texts = [f"Document {i}: " + "word " * (i % 41) for i in range(2_345)]
    stock = _bake(tmp_path, "stock", False, monkeypatch, texts)
    direct = _bake(tmp_path, "direct", True, monkeypatch, texts)
    assert direct.data.table.equals(stock.data.table)
    metadata = {name: json.loads((tmp_path / name / "metadata.json").read_text()) for name in ("stock", "direct")}
    for stamp in metadata.values():
        stamp.pop("created_at")
    assert metadata["direct"] == metadata["stock"]


def test_a_refusal_in_a_bake_packs_the_stock_way(tmp_path, monkeypatch, caplog):
    texts = [f"Document {i}: " + "word " * (i % 17) for i in range(1_234)]
    stock = _bake(tmp_path, "stock", False, monkeypatch, texts)

    def refuse(*args, **kwargs):
        raise DirectArtifactRefused("refused for the test")

    monkeypatch.setattr(direct_artifact, "pack_into_artifact", refuse)
    with caplog.at_level(logging.WARNING):
        refused = _bake(tmp_path, "refused", True, monkeypatch, texts)
    assert refused.data.table.equals(stock.data.table)
    assert any("Packing train the stock way: refused for the test" in r.getMessage() for r in caplog.records)


def test_rows_the_encoder_refuses_pack_to_the_same_artifact_on_every_path(tmp_path, monkeypatch):
    """An empty row, a piece past the encoder's cap and a long run of one letter go to the stock tokenizer one by one;
    the artifact is the same with the one pass on or off, and with the compiled encoder off."""
    texts = [f"Document {i}: " + "word " * (i % 23) for i in range(1_500)]
    texts[10:14] = ["", "x" * 700, "\u00e9" * 400, "ab" * 900]
    stock = _bake(tmp_path, "stock", False, monkeypatch, texts)
    direct = _bake(tmp_path, "direct", True, monkeypatch, texts)
    monkeypatch.setenv("HALO_NATIVE_BPE_LIBRARY", "0")
    uncompiled = _bake(tmp_path, "uncompiled", True, monkeypatch, texts)
    assert direct.data.table.equals(stock.data.table)
    assert uncompiled.data.table.equals(stock.data.table)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
