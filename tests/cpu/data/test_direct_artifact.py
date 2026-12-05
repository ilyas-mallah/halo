#!/usr/bin/env python
"""The one pass pack and write (:func:`halo.data.pipeline.direct_artifact.pack_into_artifact`) leaves the artifact the
stock pack and ``save_to_disk`` leave: the same rows in the same order, the same schema message, the same sidecars
less the fingerprint, and a stream of the window batches that pyarrow's own writer would write byte for byte."""

from __future__ import annotations

import json
import logging
import os
import threading

import numpy as np
import pyarrow as pa
import pytest
from datasets import Dataset, DatasetDict, load_from_disk

from halo.data.pipeline import coordinated_map, direct_artifact, packed_stream
from halo.data.pipeline.coordinated_map import _PACK_BATCH_ROWS, _TRL_PACKERS, coordinated_pack
from halo.data.pipeline.direct_artifact import DATA_FILE, DirectArtifactRefused, pack_into_artifact
from halo.data.preprocessed import preparation
from halo.data.preprocessed.metadata import PreprocessingConfig
from tests.common.models import GPT_OSS_20B_OPENAI
from tests.common.tokenizers import load_cached_tokenizer

_SEQ_LENGTH = 64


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


_HALO_ENV = {name: value for name, value in os.environ.items() if name.startswith("HALO_")}  # as the process began


@pytest.fixture
def _keep_the_halo_switches():
    """What a test here leaves of the HALO_ variables (``HALO_NATIVE_BPE_LIBRARY=0`` and ``HALO_DIRECT_ARTIFACT=0`` stayed
    after a test that set each of them twice) is put back to the process's own, after the monkeypatch fixture has undone
    its own: it is set up first, so it is torn down last."""
    yield
    for name in [name for name in os.environ if name.startswith("HALO_") and name not in _HALO_ENV]:
        del os.environ[name]
    os.environ.update(_HALO_ENV)


@pytest.fixture(autouse=True)
def _isolated_cache(_keep_the_halo_switches, tmp_path, monkeypatch):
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


@pytest.mark.parametrize("strategy", sorted(_TRL_PACKERS))
def test_the_compiled_packer_writes_the_stream_the_stock_packer_does(tmp_path, monkeypatch, strategy):
    """Each window packed by the compiled library in the fork tree leaves the bytes of the same artifact packed by TRL
    alone (the one call write, which has the stock layout, is tested against the stock file in test_packed_stream)."""
    monkeypatch.setattr(packed_stream, "write", lambda *args, **kwargs: None)
    documents = _documents(4_321, seed=11)
    files = {}
    for name, library in (("stock", "0"), ("compiled", None)):
        if library is None:
            monkeypatch.delenv("HALO_NATIVE_PACK_LIBRARY", raising=False)
        else:
            monkeypatch.setenv("HALO_NATIVE_PACK_LIBRARY", library)
        pack_into_artifact(
            documents, str(tmp_path / name), seq_length=_SEQ_LENGTH, strategy=strategy, split="train", num_proc=3
        )
        files[name] = (tmp_path / name / "train" / DATA_FILE).read_bytes()
    assert files["compiled"] == files["stock"]


def test_the_file_is_the_stream_pyarrow_writes_over_the_window_batches(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "HALO_NATIVE_PACK_LIBRARY", "0"
    )  # the workers pack with TRL's packer, one record batch a window
    documents = _documents(3_333, seed=5)
    pack_into_artifact(
        documents, str(tmp_path / "direct"), seq_length=_SEQ_LENGTH, strategy="bfd", split="train", num_proc=4
    )
    written = (tmp_path / "direct" / "train" / DATA_FILE).read_bytes()
    packer = _TRL_PACKERS["bfd"]
    view = documents.remove_columns("attention_mask").with_format("arrow")
    windows = [packer(view[start : start + _PACK_BATCH_ROWS], _SEQ_LENGTH) for start in range(0, 3_333, 1000)]
    sink = pa.BufferOutputStream()
    schema = pa.ipc.open_stream(pa.BufferReader(written)).schema
    with pa.ipc.new_stream(sink, schema) as writer:
        for window in windows:
            for batch in window.combine_chunks().to_batches():
                writer.write_batch(batch)
    assert written == sink.getvalue().to_pybytes(), "the one pass stream is not the stream pyarrow writes"
    assert [b.num_rows for b in pa.ipc.open_stream(pa.BufferReader(written))] == [w.num_rows for w in windows]


def test_a_worker_two_forks_down_waits_out_a_slow_window_before_it(tmp_path):
    """A worker that is not the root's child (the workers are a tree of forks) waits past a thousand spins for the window
    before it without taking the root's absence for the root's death."""
    shared = direct_artifact._Shared(3)
    threading.Timer(0.5, lambda: shared.ends.__setitem__(2, 77)).start()
    try:
        assert direct_artifact._await_end(shared, 2, os.getpid()) == 76  # a live process that is not this one's parent
    finally:
        shared.close()


def test_a_window_that_packs_to_no_row_leaves_no_message(tmp_path, monkeypatch):
    monkeypatch.setenv("HALO_NATIVE_PACK_LIBRARY", "0")  # the injected packer is TRL's, so the windows use it
    documents = _documents(2_600, seed=4)
    view = documents.remove_columns("attention_mask").with_format("arrow")
    real = _TRL_PACKERS["bfd"]
    second = view[1000:1001]["input_ids"][0].as_py()

    def packer(table, seq_length):
        packed = real(table, seq_length)
        return packed.slice(0, 0) if table.num_rows > 1 and table["input_ids"][0].as_py() == second else packed

    monkeypatch.setitem(_TRL_PACKERS, "bfd", packer)
    pack_into_artifact(
        documents, str(tmp_path / "direct"), seq_length=_SEQ_LENGTH, strategy="bfd", split="train", num_proc=3
    )
    expected = pa.concat_tables([real(view[0:1000], _SEQ_LENGTH), real(view[2000:2600], _SEQ_LENGTH)])
    assert load_from_disk(str(tmp_path / "direct"))["train"].data.table.equals(expected)


def test_a_worker_that_fails_refuses_and_leaves_nothing(tmp_path, monkeypatch, capfd):
    monkeypatch.setenv("HALO_NATIVE_PACK_LIBRARY", "0")  # the injected packer is TRL's, so the windows use it
    documents = _documents(5_000, seed=9)
    real = _TRL_PACKERS["bfd"]
    calls = {"count": 0}

    def failing(table, seq_length):
        calls["count"] += 1
        if calls["count"] > 2:
            raise RuntimeError("a packer that fails")
        return real(table, seq_length)

    monkeypatch.setitem(_TRL_PACKERS, "bfd", failing)
    with pytest.raises(DirectArtifactRefused):
        pack_into_artifact(
            documents, str(tmp_path / "direct"), seq_length=_SEQ_LENGTH, strategy="bfd", split="train", num_proc=1
        )
    assert not (tmp_path / "direct" / "train").exists()
    assert not (tmp_path / "direct" / "dataset_dict.json").exists()
    assert "a packer that fails" in capfd.readouterr().err


def test_a_packer_that_changes_its_schema_refuses(tmp_path, monkeypatch):
    monkeypatch.setenv("HALO_NATIVE_PACK_LIBRARY", "0")  # the injected packer is TRL's, so the windows use it
    documents = _documents(2_100, seed=3)
    real = _TRL_PACKERS["bfd"]

    def widening(table, seq_length):
        packed = real(table, seq_length)
        if table.num_rows != 8 and table.num_rows == 1000:
            packed = packed.set_column(0, "input_ids", packed.column(0).cast(pa.list_(pa.int64())))
        return packed

    monkeypatch.setitem(_TRL_PACKERS, "bfd", widening)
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
    monkeypatch.setenv(direct_artifact.SWITCH, "1" if direct else "0")
    config = PreprocessingConfig(
        model_name_or_path=GPT_OSS_20B_OPENAI,
        mode="text",
        max_length=64,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=3,
    )
    preparation.preprocess_dataset(
        Dataset.from_dict({"text": texts}),
        load_cached_tokenizer(GPT_OSS_20B_OPENAI),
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


def test_documents_at_the_cut_pack_to_the_stock_rows_when_the_encoder_stops_at_max_length(tmp_path, monkeypatch):
    """The encoder stops a ``bfd`` document at ``max_length`` ids and adds its EOS after the cut, which the pack then cuts
    again: documents of 60 to 75 ids (max_length is 64) leave the rows of the stock encode, which cuts ids and EOS."""
    texts = [f"Doc {i}: " + "word " * (56 + i % 20) for i in range(2_000)]
    monkeypatch.setenv("HALO_NATIVE_BPE_LIBRARY", "0")
    stock = _bake(tmp_path, "stock", False, monkeypatch, texts)
    monkeypatch.delenv("HALO_NATIVE_BPE_LIBRARY")
    native = _bake(tmp_path, "native", True, monkeypatch, texts)
    assert native.data.table.equals(stock.data.table)


def test_a_bake_asks_for_the_cut_and_the_tokenize_stage_alone_does_not(tmp_path, monkeypatch):
    """The packing bake sets ``stop_at_max_length`` (and packs to the stock rows); ``tokenize_dataset`` called on its own
    over the same packed config keeps every id, as the tokenization row of the kit calls it."""
    texts = [f"Doc {i}: " + "word " * (56 + i % 20) for i in range(500)]
    seen = []
    real = preparation.tokenize_dataset

    def spy(*args, **kwargs):
        seen.append(kwargs.get("stop_at_max_length", False))
        return real(*args, **kwargs)

    monkeypatch.setattr(preparation, "tokenize_dataset", spy)
    monkeypatch.setenv("HALO_NATIVE_BPE_LIBRARY", "0")
    stock = _bake(tmp_path, "stock", False, monkeypatch, texts)
    monkeypatch.delenv("HALO_NATIVE_BPE_LIBRARY")
    native = _bake(tmp_path, "native", True, monkeypatch, texts)
    assert seen == [True, True]
    assert native.data.table.equals(stock.data.table)

    config = PreprocessingConfig(
        model_name_or_path=GPT_OSS_20B_OPENAI,
        mode="text",
        max_length=64,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=3,
    )
    tokenizer = load_cached_tokenizer(GPT_OSS_20B_OPENAI)
    dataset = Dataset.from_dict({"text": texts})
    monkeypatch.setenv("HALO_NATIVE_BPE_LIBRARY", "0")
    full = real(dataset, tokenizer, config)
    monkeypatch.delenv("HALO_NATIVE_BPE_LIBRARY")
    alone = real(dataset, tokenizer, config)
    assert alone[:]["input_ids"] == full[:]["input_ids"]
    assert max(len(row) for row in alone[:]["input_ids"]) > 64
    cut = real(dataset, tokenizer, config, stop_at_max_length=True)
    assert max(len(row) for row in cut[:]["input_ids"]) <= 65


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
