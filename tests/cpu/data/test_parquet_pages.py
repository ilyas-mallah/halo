#!/usr/bin/env python
"""The Parquet page reader gives the stock read's column on every layout it covers, refuses the others before a page
is decoded, gives the stock map's rows in order, and reads a damaged file the stock way with a warning."""

import collections
import contextlib
import errno
import hashlib
import os
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import load_dataset
from datasets.exceptions import DatasetGenerationError

from halo.data.pipeline import parquet_pages
from halo.data.pipeline.coordinated_map import scratch_dataset_maps

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs a C compiler")

_WORDS = ["a", "héllo", "日本語", "", "x" * 300, "😀 emoji", "tab\tline\n", "Ünïcode"]
# (write options, nulls, nullable, covered)
_LAYOUTS = {
    "default": ({}, False, True, True),
    "groups-and-small-pages": ({"row_group_size": 700, "data_page_size": 4096}, False, True, True),
    "dictionary-then-plain": ({"dictionary_pagesize_limit": 2048, "data_page_size": 8192}, False, True, True),
    "plain-dictionary-v1": ({"version": "1.0", "data_page_size": 8192}, False, True, True),
    "uncompressed-required": ({"compression": "none", "use_dictionary": False}, False, False, True),
    "nulls": ({"data_page_size": 8192, "row_group_size": 1000}, True, True, True),
    "zstd": ({"compression": "zstd"}, False, True, False),
    "page-v2": ({"data_page_version": "2.0"}, False, True, False),
    "delta": ({"use_dictionary": False, "column_encoding": {"text": "DELTA_LENGTH_BYTE_ARRAY"}}, False, True, False),
}


def _write(path, options=None, nulls=False, nullable=True, rows=3000):
    rng = np.random.default_rng(0)
    texts = [None if nulls and i % 7 == 3 else " ".join(rng.choice(_WORDS, size=i % 13)) for i in range(rows)]
    schema = pa.schema([("id", pa.int64()), pa.field("text", pa.string(), nullable=nullable)])
    pq.write_table(pa.table({"id": range(rows), "text": texts}, schema=schema), path, **(options or {}))
    return str(path)


def _read(path):
    """The column through the reader in one process."""
    lib = parquet_pages._library()
    with open(path, "rb") as file:
        optional, pages, words = parquet_pages._plan_pages(lib, path, "text", parquet_pages._identity(file.fileno()))
        dictionaries = [None if w is None else parquet_pages._decode(lib, file.fileno(), w, False) for w in words]
        return pa.chunked_array(
            [
                parquet_pages._decode(lib, file.fileno(), p, optional, dictionaries[p[-1]] if p[-1] >= 0 else None)
                for p in pages
            ],
            pa.string(),
        ).combine_chunks()


def _sha(buffer):
    return hashlib.sha256(memoryview(buffer)).hexdigest() if buffer is not None else None


@pytest.mark.parametrize("name", list(_LAYOUTS))
def test_each_layout_reads_as_the_stock_column_or_is_refused(name, tmp_path):
    options, nulls, nullable, covered = _LAYOUTS[name]
    path = _write(tmp_path / f"{name}.parquet", options, nulls, nullable)
    if not covered:
        with pytest.raises(parquet_pages.PageError):
            _read(path)
        return
    stock = load_dataset("parquet", data_files=path, split="train", cache_dir=str(tmp_path / "hf")).data
    stock = stock.column("text").combine_chunks()
    ours = _read(path)
    assert ours.equals(stock)
    if not nulls:
        assert [_sha(b) for b in ours.buffers()[1:]] == [_sha(b) for b in stock.buffers()[1:]]


def _utf8_ids(batch):
    texts = batch["text"]
    if isinstance(texts, pa.Array):
        assert isinstance(texts, pa.StringArray) and texts.offset == 0
        texts = texts.to_pylist()
    return pa.table({"input_ids": [list(t.encode()) if t else [] for t in texts]})


@pytest.mark.parametrize("name", ["default", "groups-and-small-pages", "nulls"])
def test_the_fused_map_gives_the_stock_map_rows(name, tmp_path):
    options, nulls, nullable, _ = _LAYOUTS[name]
    path = _write(tmp_path / "in.parquet", options, nulls, nullable)
    with scratch_dataset_maps(str(tmp_path / "maps")):
        fused = parquet_pages.ParquetPages(path, path).tokenize(
            _utf8_ids, "text", desc="t", num_proc=3, cache_key_extras={}
        )
        stock = load_dataset("parquet", data_files=path, split="train", cache_dir=str(tmp_path / "hf"))
        stock = stock.map(_utf8_ids, batched=True, remove_columns=stock.column_names)
        assert fused["input_ids"] == stock["input_ids"]


@pytest.mark.parametrize("damage", ["corrupt", "truncate"])
def test_a_damaged_file_reads_the_stock_way_and_says_so(damage, tmp_path, capsys):
    path = _write(tmp_path / "in.parquet", {"data_page_size": 8192})
    if damage == "corrupt":  # the Snappy length preamble of one data page, so neither reader accepts it
        identity = parquet_pages.ParquetPages(path, path).identity
        _, found, _ = parquet_pages._plan_pages(parquet_pages._library(), path, "text", identity)
        with open(path, "r+b") as file:
            file.seek(found[0][0])
            file.write(b"\xff\xff\xff\xff\x0f")
    pages = parquet_pages.ParquetPages(path, path)
    if damage == "truncate":  # after the open, as a file cut while it is read
        os.truncate(path, os.path.getsize(path) // 2)
    with scratch_dataset_maps(str(tmp_path / "maps")), pytest.raises((DatasetGenerationError, OSError, ValueError)):
        pages.tokenize(_utf8_ids, "text", desc="t", num_proc=2, cache_key_extras={})
    assert f"parquet_pages reads {path} the stock way" in capsys.readouterr().err


def test_a_cut_header_is_refused_at_every_length(tmp_path):
    path = _write(tmp_path / "in.parquet")
    lib, header = parquet_pages._library(), parquet_pages._Header()
    with open(path, "rb") as file:
        _, found, _ = parquet_pages._plan_pages(lib, path, "text", parquet_pages._identity(file.fileno()))
        start = pq.ParquetFile(path).metadata.row_group(0).column(1).data_page_offset
        head = os.pread(file.fileno(), found[0][0] - start, start)
    assert lib.pq_header(head, len(head), header) == len(head)
    assert all(lib.pq_header(head[:n], n, header) == 0 for n in range(len(head)))


def test_a_forking_child_that_fails_exits_and_runs_nothing_of_its_caller(tmp_path, monkeypatch):
    def no_more_processes(*args):
        raise OSError("fork: resource temporarily unavailable")

    monkeypatch.setattr(parquet_pages, "_fork_workers", no_more_processes)
    with pytest.raises(parquet_pages.PageError):
        parquet_pages._forked_map(None, [{}], None, cache_file_name=str(tmp_path / "cache.arrow"))
    (tmp_path / f"after-{os.getpid()}").touch()  # a child that unwound would reach this line too
    assert len(list(tmp_path.glob("after-*"))) == 1


def test_partial_worker_startup_reaps_the_started_worker(monkeypatch, tmp_path):
    fork = os.fork
    started = []

    def fail_after_one_worker():
        if started:
            raise OSError(errno.EAGAIN, "could not fork another worker")
        pid = fork()
        if pid:
            started.append(pid)
        return pid

    monkeypatch.setattr(parquet_pages.os, "fork", fail_after_one_worker)
    shards = [str(tmp_path / f"worker-{rank}.arrow") for rank in range(2)]
    try:
        with pytest.raises(OSError, match="could not fork another worker"):
            parquet_pages._fork_workers(lambda _: pa.table({"value": [1]}), [{}, {}], shards)
        assert len(started) == 1
        with pytest.raises(ChildProcessError):
            os.waitpid(started[0], os.WNOHANG)
    finally:
        if started:
            with contextlib.suppress(ChildProcessError):
                os.waitpid(started[0], 0)


def _with_worker(rows: pa.Table) -> pa.Table:
    return rows.append_column("worker", pa.array([os.getpid()] * len(rows)))


@pytest.mark.parametrize("workers", [2, 5, 16])
@pytest.mark.parametrize("options", [{"use_dictionary": False}, {"dictionary_pagesize_limit": 2048}, {}])
def test_workers_share_the_text_bytes_and_give_the_stock_rows(options, workers, tmp_path):
    """Pages of 1,024 rows with the long rows last: a cut by page count gives the last worker most of the bytes.
    The layouts are plain pages, a dictionary coded first page before plain ones as pyarrow writes long texts, and
    mostly dictionary coded pages, whose indices say nothing of their rows' sizes."""
    texts = [f"{i} " + "word " * (1 + 60 * (i >= 16000) + i % 5) for i in range(20000)]
    pq.write_table(pa.table({"text": texts}), path := str(tmp_path / "in.parquet"), data_page_size=4096, **options)
    with scratch_dataset_maps(str(tmp_path / "maps")):
        fused = parquet_pages.ParquetPages(path, path).tokenize(
            _utf8_ids, "text", desc="t", num_proc=workers, cache_key_extras={}, finish=_with_worker
        )
        stock = load_dataset("parquet", data_files=path, split="train", cache_dir=str(tmp_path / "hf"))
        stock = stock.map(_utf8_ids, batched=True, remove_columns=stock.column_names)
    assert fused["input_ids"] == stock["input_ids"]
    loads = collections.Counter()
    for worker, ids in zip(fused["worker"], fused["input_ids"], strict=True):
        loads[worker] += len(ids)
    assert len(loads) == workers
    if options:
        assert max(loads.values()) < 1.5 * sum(loads.values()) / workers


def _planned_pages(path: str) -> list:
    identity = parquet_pages.ParquetPages(path, path).identity
    return parquet_pages._plan_pages(parquet_pages._library(), path, "text", identity)[1]


def _stock_ids(path: str, tmp_path) -> list:
    stock = load_dataset("parquet", data_files=path, split="train", cache_dir=str(tmp_path / "hf"))
    return stock.map(_utf8_ids, batched=True, remove_columns=stock.column_names)["input_ids"]


@pytest.mark.parametrize("window", [1, 250])
def test_one_big_page_feeds_every_worker(window, tmp_path):
    """A row group written as one data page: the workers cut it by rows and each decodes it for its own."""
    texts = [f"doc {i} " * 20 for i in range(4000)]
    path = str(tmp_path / "in.parquet")
    pq.write_table(pa.table({"text": texts}), path, data_page_size=1 << 26, use_dictionary=False)
    assert len(_planned_pages(path)) == 1
    with scratch_dataset_maps(str(tmp_path / "maps")):
        fused = parquet_pages.ParquetPages(path, path).tokenize(
            _utf8_ids, "text", desc="t", num_proc=16, cache_key_extras={}, window=window, finish=_with_worker
        )
    assert fused["input_ids"] == _stock_ids(path, tmp_path)
    held = collections.Counter(fused["worker"])
    assert len(held) == 16 and all(count % window == 0 for count in held.values())


@pytest.mark.parametrize("dictionary", [False, True])
@pytest.mark.parametrize("group", [None, 97])
@pytest.mark.parametrize("rows", [7, 1000, 30000])
def test_any_row_count_and_row_group_size_gives_the_stock_rows(rows, group, dictionary, tmp_path):
    texts = [f"{i % 50 if dictionary else i} " + "word " * (i % 7) for i in range(rows)]
    table, path = pa.table({"id": range(rows), "text": texts}), str(tmp_path / "in.parquet")
    pq.write_table(table, path, row_group_size=group or rows, use_dictionary=dictionary, data_page_size=4096)
    with scratch_dataset_maps(str(tmp_path / "maps")):
        fused = parquet_pages.ParquetPages(path, path).tokenize(
            _utf8_ids, "text", desc="t", num_proc=5, cache_key_extras={}, window=1000
        )
    assert fused["input_ids"] == _stock_ids(path, tmp_path)


def test_row_groups_of_dictionary_and_plain_pages_give_the_stock_rows(tmp_path):
    """Three row groups, each with its own dictionary; the middle one outgrows it and goes on in plain pages."""
    few = [f"word {i % 3}" for i in range(500)]
    many = [f"{i} " + "long text " * 40 for i in range(500)]
    path, schema = str(tmp_path / "in.parquet"), pa.schema({"text": pa.string()})
    layout = {"dictionary_pagesize_limit": 2048, "data_page_size": 1024, "write_batch_size": 64}
    with pq.ParquetWriter(path, schema, **layout) as writer:
        for texts in (few, many, few):
            writer.write_table(pa.table({"text": texts}))
    assert {page[-1] for page in _planned_pages(path)} == {-1, 0, 1, 2}
    with scratch_dataset_maps(str(tmp_path / "maps")):
        fused = parquet_pages.ParquetPages(path, path).tokenize(
            _utf8_ids, "text", desc="t", num_proc=7, cache_key_extras={}
        )
    assert fused["input_ids"] == _stock_ids(path, tmp_path)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
