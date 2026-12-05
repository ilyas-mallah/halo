#!/usr/bin/env python
"""The compiled one call write (:mod:`halo.data.pipeline.packed_stream`) leaves the file ``DatasetDict.save_to_disk`` leaves
for TRL's packed rows, byte for byte: the same record batches (1,000 packed rows, the last shorter), the same schema message
and padding."""

from __future__ import annotations

import os

import numpy as np
import pyarrow as pa
import pytest
from datasets import Dataset, DatasetDict, load_from_disk

from halo.data.pipeline import coordinated_map, native_pack, packed_stream
from halo.data.pipeline.coordinated_map import coordinated_pack
from halo.data.pipeline.direct_artifact import DATA_FILE, pack_into_artifact

_SEQ_LENGTH = 64


def _documents(count: int, seed: int, empty_every: int | None = None, longest: int = 90) -> Dataset:
    generator = np.random.default_rng(seed)
    lengths = generator.integers(1, longest, size=count)
    if empty_every:
        lengths[::empty_every] = 0
    ids = [generator.integers(0, 50_000, size=int(n)).tolist() for n in lengths]
    return Dataset(
        pa.table(
            {
                "input_ids": pa.array(ids, type=pa.list_(pa.int32())),
                "attention_mask": pa.array([[1] * len(row) for row in ids], type=pa.list_(pa.int8())),
            }
        )
    )


@pytest.fixture(autouse=True)
def _isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "datasets-cache"))
    monkeypatch.setattr(coordinated_map, "_scratch_cache_dir", None)


def _messages(data: bytes) -> list[tuple[int, int]]:
    """The size of the metadata and of the body of every message of a stream."""
    reader = pa.ipc.MessageReader.open_stream(pa.BufferReader(data))
    return [(message.metadata.size, message.body.size if message.body is not None else 0) for message in reader]


@pytest.mark.parametrize(  # rows odd, rows even (its offsets buffer padded), and values past a small count
    ("rows", "ids", "lengths"),
    [(1, 1, 1), (8, 101, 10), (999, 3_999_999, 250_000)],
)
def test_the_message_header_is_the_one_pyarrow_writes(rows, ids, lengths):
    def column(count: int) -> pa.ListArray:
        offsets = np.linspace(0, count, rows + 1).astype(np.int32)
        return pa.ListArray.from_arrays(pa.array(offsets), pa.array(np.zeros(count, dtype=np.int32)))

    message = pa.RecordBatch.from_arrays(
        [column(ids), column(lengths)], names=["input_ids", "seq_lengths"]
    ).serialize()
    expected = message.to_pybytes()
    header = packed_stream.message_header(rows, ids, lengths)
    assert header is not None and expected.startswith(header)
    _, ids_data, len_off, len_data, body = packed_stream.body_layout(rows, ids, lengths)
    assert len(expected) == len(header) + body


def _expected_stream(table: pa.Table, head_stream: bytes, batch_rows: int) -> bytes:
    """The stream pyarrow's own writer writes for ``table`` cut at ``batch_rows`` rows, each batch's arrays copied out of the
    table so that its buffers are exact: what ``Dataset.save_to_disk`` writes when it copies a batch's rows out of the
    packed table (the stock writer zero copy slices a batch that lies inside one chunk and then records its value buffers
    rounded up and padded with its neighbours' bytes, which depends on how the packer chunked the table)."""
    sink = pa.BufferOutputStream()
    schema = pa.ipc.open_stream(pa.BufferReader(head_stream)).schema
    with pa.ipc.new_stream(sink, schema) as writer:
        for start in range(0, len(table), batch_rows):
            arrays = []
            for name in ("input_ids", "seq_lengths"):
                column = table[name].combine_chunks().slice(start, batch_rows)
                offsets = column.offsets.to_numpy().astype(np.int32)
                values = column.values.to_numpy()[offsets[0] : offsets[-1]].copy()
                arrays.append(pa.ListArray.from_arrays(pa.array(offsets - offsets[0]), pa.array(values)))
            writer.write_batch(pa.RecordBatch.from_arrays(arrays, schema=schema))
    return sink.getvalue().to_pybytes()


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split"])
@pytest.mark.parametrize(
    ("count", "empty_every", "longest"),
    [(40, None, 90), (2_503, 11, 200)],  # one short batch, then several with empties
)
@pytest.mark.parametrize("workers", [1, 5])
def test_the_file_is_the_stream_of_the_stock_batches(
    tmp_path, monkeypatch, strategy, count, empty_every, longest, workers
):
    documents = _documents(count, seed=count, empty_every=empty_every, longest=longest)
    monkeypatch.setenv("HALO_NATIVE_PACK_LIBRARY", "0")
    stock = coordinated_pack(documents, _SEQ_LENGTH, strategy=strategy, split="train", num_proc=1)
    DatasetDict({"train": stock}).save_to_disk(str(tmp_path / "stock"))
    monkeypatch.delenv("HALO_NATIVE_PACK_LIBRARY")
    assert native_pack.library_for(strategy)
    written = pack_into_artifact(
        documents, str(tmp_path / "direct"), seq_length=_SEQ_LENGTH, strategy=strategy, split="train", num_proc=workers
    )
    ours = (tmp_path / "direct" / "train" / DATA_FILE).read_bytes()
    theirs = (tmp_path / "stock" / "train" / DATA_FILE).read_bytes()
    # the rows and the record batch boundaries of the stock file
    assert [b.num_rows for b in pa.ipc.open_stream(pa.BufferReader(ours))] == [
        b.num_rows for b in pa.ipc.open_stream(pa.BufferReader(theirs))
    ]
    assert load_from_disk(str(tmp_path / "direct"))["train"].data.table.equals(
        load_from_disk(str(tmp_path / "stock"))["train"].data.table
    )
    assert len(written) == len(stock)
    # and the bytes of those batches with exact buffers
    expected = _expected_stream(stock.data.table, ours, 1000)
    first = next((i for i, (a, b) in enumerate(zip(ours, expected, strict=False)) if a != b), None)
    assert ours == expected, f"the one call write is not pyarrow's stream of the same batches: first byte {first}"


def test_a_file_that_cannot_be_mapped_is_written_with_pwrite_to_the_same_bytes(tmp_path, monkeypatch):
    """The mapping is an optimisation: where it cannot be made the threads write their runs with pwrite, and the file is the same."""
    documents = _documents(4_000, seed=8, empty_every=9)
    pack_into_artifact(
        documents, str(tmp_path / "mapped"), seq_length=_SEQ_LENGTH, strategy="bfd", split="train", num_proc=4
    )
    monkeypatch.setattr(packed_stream, "_map", lambda fd, size: None)
    pack_into_artifact(
        documents, str(tmp_path / "written"), seq_length=_SEQ_LENGTH, strategy="bfd", split="train", num_proc=4
    )
    mapped = (tmp_path / "mapped" / "train" / DATA_FILE).read_bytes()
    written = (tmp_path / "written" / "train" / DATA_FILE).read_bytes()
    assert mapped == written


def test_a_failure_to_write_leaves_the_fork_tree_to_write(tmp_path, monkeypatch):
    """A refusal of the one call write packs with the fork tree to the same artifact."""
    documents = _documents(2_100, seed=3)
    monkeypatch.setattr(packed_stream, "write", lambda *args, **kwargs: None)
    pack_into_artifact(
        documents, str(tmp_path / "direct"), seq_length=_SEQ_LENGTH, strategy="bfd", split="train", num_proc=3
    )
    monkeypatch.setenv("HALO_NATIVE_PACK_LIBRARY", "0")
    stock = coordinated_pack(documents, _SEQ_LENGTH, strategy="bfd", split="train", num_proc=1)
    assert load_from_disk(str(tmp_path / "direct"))["train"].data.table.equals(stock.data.table)
    assert os.path.getsize(tmp_path / "direct" / "train" / DATA_FILE) > 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
