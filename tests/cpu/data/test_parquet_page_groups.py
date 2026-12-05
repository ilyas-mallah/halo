"""Parquet page groups decode to the file's own table, and the stream cache hands back the base reader's Dataset."""

import multiprocessing
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset

from halo.data.sources import parquet_page_groups, parquet_stream_cache
from halo.data.sources.loading import load_dataset_from_source
from halo.data.sources.parquet_page_groups import PageGroupReader, Uncovered
from halo.data.sources.parquet_stream_cache import load_parquet_file
from halo.data.sources.thrift_compact import decode_struct, encode_struct

ROWS = 6000


def _table() -> pa.Table:
    """Every flat type the rows use, long texts across many pages, nulls, repeats a dictionary takes, metadata."""
    rng = np.random.default_rng(0)
    texts = ["".join(rng.choice(list("abcdé漢 \n"), rng.integers(0, 400))) for _ in range(ROWS)]
    table = pa.table(
        {
            "id": pa.array(range(ROWS), pa.int64()),
            "text": texts,
            "maybe": [None if i % 7 == 0 else text for i, text in enumerate(texts)],
            "label": pa.array([f"c{i % 13}" for i in range(ROWS)]),
            "score": pa.array(rng.random(ROWS)),
            "flag": pa.array([i % 3 == 0 for i in range(ROWS)]),
            "large": pa.array(texts, pa.large_string()),
            "when": pa.array(np.arange(ROWS).astype("datetime64[ms]")),
        }
    )
    return table.replace_schema_metadata({"huggingface": '{"note": 1}'})


WRITES = {
    "snappy": {"compression": "snappy", "data_page_size": 8192},
    "zstd_page_v2": {"compression": "zstd", "data_page_version": "2.0", "data_page_size": 8192},
    "gzip": {"compression": "gzip"},
    "uncompressed_plain": {"compression": "none", "use_dictionary": False},
    "page_index_and_crc": {"write_page_index": True, "write_page_checksum": True, "data_page_size": 4096},
    "no_statistics": {"write_statistics": False},
    "delta": {
        "use_dictionary": ["label"],
        "column_encoding": {
            "id": "DELTA_BINARY_PACKED",
            "text": "DELTA_LENGTH_BYTE_ARRAY",
            "large": "DELTA_BYTE_ARRAY",
        },
    },
    "byte_stream_split": {"use_byte_stream_split": ["score"]},
    "row_groups": {"row_group_size": 1700, "data_page_size": 8192},
}


def _read(path, threads: int) -> pa.Table:
    with PageGroupReader(str(path)) as reader:
        return reader.read(range(reader.file.num_row_groups), threads)


def _base_dataset(path, cache) -> Dataset:
    """The base tree's reader: pyarrow, one row group at a time, into one Arrow stream mapped back."""
    file = pq.ParquetFile(path)
    with pa.OSFile(str(cache), "wb") as sink, pa.ipc.new_stream(sink, file.schema_arrow) as writer:
        for group in range(file.num_row_groups):
            writer.write_table(file.read_row_group(group))
    return Dataset.from_file(str(cache))


def _assert_same_dataset(got: Dataset, base: Dataset) -> None:
    assert got.data.table.schema.equals(base.data.table.schema, check_metadata=True)
    assert got.features == base.features and got.column_names == base.column_names and len(got) == len(base)
    assert got._indices is None and got.format == base.format
    for name in base.column_names:
        left, right = got.data.column(name).combine_chunks(), base.data.column(name).combine_chunks()
        assert left.type == right.type and left.null_count == right.null_count and left.equals(right), name


@pytest.mark.parametrize("write", sorted(WRITES))
def test_page_groups_decode_to_the_files_table(tmp_path, write):
    path = tmp_path / "rows.parquet"
    pq.write_table(_table(), path, **WRITES[write])
    expected = pq.ParquetFile(path).read()
    for threads in (1, 3, 8):
        table = _read(path, threads)
        assert table.schema.equals(expected.schema, check_metadata=True)
        assert table.equals(expected)


def test_a_column_of_many_pages_is_cut_into_several_groups(tmp_path):
    """What the sample has: one row group whose text column holds many pages, so the cut gives the pool work."""
    path = tmp_path / "rows.parquet"
    pq.write_table(_table(), path, **WRITES["snappy"])
    expected = pq.ParquetFile(path).read()
    table = _read(path, 64)
    assert table.column("text").num_chunks > 1, "the text column is cut into several groups"
    assert table.equals(expected)


def test_one_framing_buffer_per_thread_is_reused_and_grown(tmp_path):
    """A buffer per group faults and zeroes the whole file's compressed bytes; the same one filled again does not."""
    path = tmp_path / "rows.parquet"
    pq.write_table(_table(), path)
    with PageGroupReader(str(path)) as reader:
        small, again, grown = reader._frame(1 << 10), reader._frame(1 << 10), reader._frame(1 << 20)
    assert again.base is small.base, "the same buffer, filled again"
    assert grown.nbytes == 1 << 20 and grown.base is not small.base, "a larger group replaces it"


def test_a_column_that_views_the_framing_buffer_is_refused():
    """The buffer is reused by the next group, so a decoder that hands back a view of it cannot be trusted."""
    framed = np.arange(64, dtype=np.uint8)
    viewing = pa.chunked_array([pa.array(framed)])
    assert parquet_page_groups._frames(viewing, framed)
    assert not parquet_page_groups._frames(pa.chunked_array([pa.array(framed.astype(np.int64))]), framed)


def test_footers_of_every_write_re_encode_to_their_own_bytes(tmp_path):
    for write, options in WRITES.items():
        path = tmp_path / f"{write}.parquet"
        pq.write_table(_table(), path, **options)
        raw = path.read_bytes()
        length = int.from_bytes(raw[-8:-4], "little")
        footer = raw[-8 - length : -8]
        fields, end = decode_struct(footer)
        assert end == length and encode_struct(fields) == footer, write


@pytest.mark.parametrize(
    "table",
    [
        pa.table({"nested": [[1, 2], [3]]}),
        pa.table({"struct": [{"a": 1}, {"a": 2}]}),
        pa.table({"category": pa.array(["a", "b", "a"]).dictionary_encode()}),
        pa.table({"text": pa.array([], pa.string())}),
    ],
    ids=["list", "struct", "dictionary_type", "no_rows"],
)
def test_a_shape_the_reader_does_not_frame_is_refused_before_any_read(tmp_path, table):
    path = tmp_path / "shape.parquet"
    pq.write_table(table, path)
    with pytest.raises(Uncovered):
        _read(path, 4)


def test_a_footer_that_does_not_re_encode_is_refused(tmp_path):
    """A field id written long where a delta fits is legal Thrift this encoder would not reproduce."""
    path = tmp_path / "rows.parquet"
    pq.write_table(pa.table({"text": ["a", "b"]}), path)
    raw = bytearray(path.read_bytes())
    length = int.from_bytes(raw[-8:-4], "little")
    start = len(raw) - 8 - length
    assert raw[start] == 0x15  # FileMetaData.version: delta 1, i32
    raw[start : start + 1] = bytes([0x05, 0x02])  # the same field with its id written long
    raw[-8:-4] = (length + 1).to_bytes(4, "little")
    path.write_bytes(bytes(raw))
    assert pq.ParquetFile(path).read().column("text").to_pylist() == ["a", "b"]
    with pytest.raises(Uncovered, match="re-encode"):
        _read(path, 2)


@pytest.mark.parametrize("write", ["snappy", "row_groups", "zstd_page_v2"])
def test_the_stream_cache_hands_back_the_base_readers_dataset(tmp_path, monkeypatch, write):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(parquet_stream_cache, "available_cpu_count", lambda: 64)
    path = tmp_path / "rows.parquet"
    pq.write_table(_table(), path, **WRITES[write])
    got = load_parquet_file(str(path))
    assert len(got.cache_files) > 1, "the pieces are written in parallel"
    _assert_same_dataset(got, _base_dataset(path, tmp_path / "base.arrow"))


def test_windows_of_row_groups_load_every_row_in_order(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(parquet_stream_cache, "WINDOW_BYTES", 1)
    path = tmp_path / "rows.parquet"
    pq.write_table(_table(), path, row_group_size=1000)
    seen = []
    original = PageGroupReader.read
    monkeypatch.setattr(
        PageGroupReader,
        "read",
        lambda self, groups, threads: seen.append(list(groups)) or original(self, groups, threads),
    )
    _assert_same_dataset(load_parquet_file(str(path)), _base_dataset(path, tmp_path / "base.arrow"))
    assert seen == [[index] for index in range(6)], "one row group in memory at a time"


def test_a_file_the_reader_does_not_frame_loads_through_pyarrow(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    path = tmp_path / "nested.parquet"
    pq.write_table(pa.table({"ids": [[1, 2], [3], []], "text": ["a", None, "c"]}), path, row_group_size=2)
    _assert_same_dataset(load_parquet_file(str(path)), _base_dataset(path, tmp_path / "base.arrow"))


def test_an_empty_file_loads_as_an_empty_dataset_with_the_files_schema(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    path = tmp_path / "empty.parquet"
    pq.write_table(_table().slice(0, 0), path)
    _assert_same_dataset(load_parquet_file(str(path)), _base_dataset(path, tmp_path / "base.arrow"))


def test_an_interrupted_write_leaves_no_cache_and_the_next_load_writes_it(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    path = tmp_path / "rows.parquet"
    pq.write_table(_table(), path, row_group_size=1000)
    written = parquet_stream_cache._write_piece

    def die_after_one(*args):
        written(*args)
        raise KeyboardInterrupt

    monkeypatch.setattr(parquet_stream_cache, "_write_piece", die_after_one)
    with pytest.raises(KeyboardInterrupt):
        load_parquet_file(str(path))
    assert os.listdir(tmp_path / "cache") == [], "no piece directory is left, complete or partial"
    monkeypatch.setattr(parquet_stream_cache, "_write_piece", written)
    _assert_same_dataset(load_parquet_file(str(path)), _base_dataset(path, tmp_path / "base.arrow"))


def _load_rows(path: str, cache: str, start, queue) -> None:
    os.environ["HF_DATASETS_CACHE"] = cache
    start.wait(30)
    dataset = load_parquet_file(path)
    queue.put((dataset["id"][:3], len(dataset), os.path.basename(os.path.dirname(dataset.cache_files[0]["filename"]))))


def test_two_processes_writing_one_cold_cache_read_the_same_rows(tmp_path):
    path = tmp_path / "rows.parquet"
    pq.write_table(_table(), path, row_group_size=1000)
    context = multiprocessing.get_context("spawn")
    start, queue = context.Barrier(2), context.Queue()
    workers = [
        context.Process(target=_load_rows, args=(str(path), str(tmp_path / "cache"), start, queue)) for _ in "ab"
    ]
    for worker in workers:
        worker.start()
    results = [queue.get(timeout=120) for _ in workers]
    for worker in workers:
        worker.join(60)
        assert worker.exitcode == 0
    assert results[0] == results[1] and results[0][1] == ROWS
    assert os.listdir(tmp_path / "cache") == [results[0][2]], "one cache directory and no work directory is left"


def test_a_second_load_maps_the_cache_without_writing_it(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    path = tmp_path / "rows.parquet"
    pq.write_table(_table(), path)
    first = load_parquet_file(str(path))
    monkeypatch.setattr(parquet_stream_cache, "_publish", lambda *args: pytest.fail("the cache was written again"))
    _assert_same_dataset(load_parquet_file(str(path)), first)


@pytest.mark.parametrize("damage", ["missing", "truncated"])
def test_a_damaged_stream_cache_loads_from_the_source(tmp_path, monkeypatch, damage):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    path = tmp_path / "rows.parquet"
    table = pa.table({"text": ["a", "b", "c"]})
    pq.write_table(table, path, row_group_size=1)
    dataset = load_parquet_file(str(path))
    piece = Path(dataset.cache_files[-1]["filename"])
    if damage == "missing":
        piece.unlink()
    else:
        piece.write_bytes(b"")
    assert list(load_dataset_from_source(str(path))["train"]["text"]) == ["a", "b", "c"]


def test_replacing_parquet_with_the_same_size_and_mtime_reads_the_new_rows(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    path = tmp_path / "rows.parquet"
    pq.write_table(pa.table({"text": ["abc"]}), path)
    assert list(load_parquet_file(str(path))["text"]) == ["abc"]
    stat = path.stat()
    replacement = tmp_path / "replacement.parquet"
    pq.write_table(pa.table({"text": ["xyz"]}), replacement)
    assert replacement.stat().st_size == stat.st_size
    os.utime(replacement, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    replacement.replace(path)
    assert list(load_parquet_file(str(path))["text"]) == ["xyz"]


def test_fallback_discards_pieces_from_earlier_windows(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(parquet_stream_cache, "available_cpu_count", lambda: 2)
    monkeypatch.setattr(parquet_stream_cache, "WINDOW_BYTES", 1)
    path = tmp_path / "rows.parquet"
    rows = [f"row {i:03d}" for i in range(120)]
    pq.write_table(pa.table({"text": rows}), path, row_group_size=40)

    original = PageGroupReader.read

    def read(self, groups, threads):
        if 2 in groups:
            raise Uncovered("the final window needs the stock reader")
        table = original(self, groups, threads)
        return pa.Table.from_batches(table.to_batches(max_chunksize=10), schema=table.schema)

    monkeypatch.setattr(PageGroupReader, "read", read)
    assert list(load_parquet_file(str(path))["text"]) == rows


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
