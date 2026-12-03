#!/usr/bin/env python
"""The Parquet page reader gives the stock read's column on every layout it covers, refuses the others before a page
is decoded, gives the stock map's rows in order, and reads a damaged file the stock way with a warning."""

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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_a_forking_child_that_fails_exits_and_runs_nothing_of_its_caller(tmp_path, monkeypatch):
    def no_more_processes(*args):
        raise OSError("fork: resource temporarily unavailable")

    monkeypatch.setattr(parquet_pages, "_fork_workers", no_more_processes)
    with pytest.raises(parquet_pages.PageError):
        parquet_pages._forked_map(None, [{}], None, cache_file_name=str(tmp_path / "cache.arrow"))
    (tmp_path / f"after-{os.getpid()}").touch()  # a child that unwound would reach this line too
    assert len(list(tmp_path.glob("after-*"))) == 1
