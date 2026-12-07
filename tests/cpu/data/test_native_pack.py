#!/usr/bin/env python
"""The compiled packer (:mod:`halo.data.pipeline.native_pack`) builds the rows TRL's ``bfd`` and ``bfd_split`` packers
build, in their order, and ``coordinated_pack`` takes it for one process."""

from __future__ import annotations

import shutil

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest
from datasets import Dataset
from trl.data_utils import pack_dataset as trl_pack_dataset

from halo.data.pipeline import compiled_library, native_pack
from halo.data.pipeline.coordinated_map import _TRL_PACKERS, coordinated_pack

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs a C compiler")

_IDS = pa.list_(pa.int32())


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    return native_pack.build_native_pack_library(tmp_path_factory.mktemp("native_pack"))


@pytest.fixture(autouse=True)
def built_library(library, monkeypatch):
    monkeypatch.setenv(native_pack.LIBRARY_ENV, str(library))


def _lengths(rng, count: int, seq_length: int, batch_rows: int, shape: str) -> np.ndarray:
    """Row lengths, empty rows and ones past ``seq_length`` among them; every batch holds a non-empty row, which TRL's
    packer needs."""
    if shape == "ties":
        lengths = rng.choice([1, 2, max(1, seq_length // 2), seq_length], count)
    else:
        long_rows = rng.random(count) < 0.15
        lengths = np.where(long_rows, rng.integers(1, 3 * seq_length + 1, count), rng.integers(0, seq_length, count))
    lengths[::batch_rows] = np.maximum(lengths[::batch_rows], 1)
    return lengths


def _chunked(lengths: np.ndarray, cuts: tuple[int, ...] = ()) -> pa.ChunkedArray:
    """Rows whose ids count up from 1, in chunks cut at ``cuts`` that are each a slice of a longer array, so no chunk
    starts at offset 0 of its own buffer."""
    ids = np.arange(1, int(lengths.sum()) + 1, dtype=np.int32)
    starts = np.concatenate(([0], np.cumsum(lengths)))
    chunks = []
    for first, stop in zip((0, *cuts), (*cuts, len(lengths)), strict=True):
        part = np.concatenate(([9, 9], ids[starts[first] : starts[stop]], [8])).astype(np.int32)
        sizes = np.concatenate(([2], lengths[first:stop], [1]))
        offsets = pa.array(np.concatenate(([0], np.cumsum(sizes))).astype(np.int32))
        chunks.append(pa.ListArray.from_arrays(offsets, pa.array(part)).slice(1, stop - first))
    return pa.chunked_array(chunks, _IDS)


def _trl(column: pa.ChunkedArray, seq_length: int, strategy: str, batch_rows: int) -> pa.Table:
    """TRL's packer over each ``batch_rows`` rows alone, as its map runs it."""
    rows, packer = column.combine_chunks(), _TRL_PACKERS[strategy]
    return pa.concat_tables(
        [
            packer(pa.table({"input_ids": rows.slice(i, batch_rows)}), seq_length)
            for i in range(0, len(rows), batch_rows)
        ]
    )


def _assert_same_rows(table: pa.Table, expected: pa.Table) -> None:
    assert table.column_names == expected.column_names
    for name in table.column_names:
        got, want = table[name].combine_chunks(), expected[name].combine_chunks()
        assert table.schema.field(name).type == _IDS, name
        assert pc.list_value_length(got).to_numpy().tolist() == pc.list_value_length(want).to_numpy().tolist(), name
        assert got.flatten().to_numpy().tolist() == want.flatten().to_numpy().tolist(), name


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split"])
@pytest.mark.parametrize("seq_length", [1, 7, 64, 4096])
@pytest.mark.parametrize("shape", ["mixed", "ties"])
@pytest.mark.parametrize("batch_rows", [13, 400])
def test_the_rows_and_their_order_are_trls(strategy, seq_length, shape, batch_rows):
    lengths = _lengths(np.random.default_rng(seq_length * 31 + batch_rows), 900, seq_length, batch_rows, shape)
    column = _chunked(lengths, (3, 250, 251, 700))
    table = native_pack.pack_column(column, seq_length, strategy, batch_rows, 3)
    assert table is not None
    _assert_same_rows(table, _trl(column, seq_length, strategy, batch_rows))


def test_spaces_over_many_words_of_the_mark_set_still_find_the_best_fit():
    """A packed row of 100,000 ids leaves spaces over 1,500 words, so a search crosses blocks of the summary."""
    seq_length = 100_000
    lengths = np.random.default_rng(3).integers(1, 60_000, 300)
    column = _chunked(lengths, (100,))
    _assert_same_rows(native_pack.pack_column(column, seq_length, "bfd", 150, 2), _trl(column, seq_length, "bfd", 150))


def test_a_dataset_packs_as_trls_map_does(tmp_path):
    lengths = _lengths(np.random.default_rng(5), 2503, 64, 1000, "mixed")
    Dataset(pa.table({"input_ids": _chunked(lengths, (700, 1900))})).save_to_disk(str(tmp_path / "documents"))
    documents = Dataset.load_from_disk(str(tmp_path / "documents"))
    packed = native_pack.pack_dataset(documents, 64, "bfd", 1000, 4)
    reference = trl_pack_dataset(documents, 64, "bfd", map_kwargs={"keep_in_memory": True})
    assert packed[:] == reference[:]
    assert packed.features == reference.features


@pytest.mark.parametrize("change", ["column", "indices", "format", "wrapped", "off"])
def test_what_the_packer_does_not_take_is_left_to_trl(change, monkeypatch):
    strategy = "wrapped" if change == "wrapped" else "bfd"
    data = {"input_ids": [[1, 2], [3]], **({"labels": [[1, 2], [3]]} if change == "column" else {})}
    dataset = Dataset.from_dict(data)
    dataset = dataset.select([1, 0]) if change == "indices" else dataset
    dataset = dataset.with_format("numpy") if change == "format" else dataset
    if change == "off":
        monkeypatch.setenv(native_pack.LIBRARY_ENV, "0")
    assert native_pack.pack_dataset(dataset, 8, strategy, 1000, 2) is None


def test_ids_of_another_width_or_with_nulls_are_left_to_trl():
    wide = pa.chunked_array([pa.array([[1, 2]], pa.list_(pa.int64()))])
    nulls = pa.chunked_array([pa.array([[1], None], _IDS)])
    assert native_pack.pack_column(wide, 8, "bfd", 10, 1) is None
    assert native_pack.pack_column(nulls, 8, "bfd", 10, 1) is None


def test_empty_chunks_hold_no_rows_and_null_ids_are_left_to_trl():
    lengths = np.array([3, 1, 2, 5])
    column = _chunked(lengths, (2,))
    with_empty = pa.chunked_array([pa.array([], _IDS), column.chunks[0], pa.array([], _IDS), column.chunks[1]])
    _assert_same_rows(native_pack.pack_column(with_empty, 8, "bfd", 10, 2), _trl(column, 8, "bfd", 10))
    null_id = pa.chunked_array([pa.array([[1, None], [2]], _IDS)])
    assert native_pack.pack_column(null_id, 8, "bfd", 10, 1) is None


def test_one_process_packs_without_the_map_and_stamps_the_cache_name(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    lengths = _lengths(np.random.default_rng(9), 2100, 64, 1000, "mixed")
    column = _chunked(lengths)
    documents = Dataset(pa.table({"input_ids": column}))
    expected = _trl(column, 64, "bfd", 1000)

    def forked(*args, **kwargs):
        raise AssertionError("the map's worker pool ran")

    monkeypatch.setattr(Dataset, "map", forked)
    packed = coordinated_pack(documents, 64, "bfd", num_proc=4)
    assert packed.column_names == ["input_ids", "seq_lengths"]
    _assert_same_rows(packed.data.table, expected)


def test_a_failed_build_packs_the_stock_way(monkeypatch):
    monkeypatch.delenv(native_pack.LIBRARY_ENV)
    monkeypatch.setattr(native_pack, "build_native_pack_library", lambda scratch=None: None)
    assert native_pack.pack_column(_chunked(np.array([3, 1])), 8, "bfd", 10, 1) is None


def test_the_committed_packer_is_the_one_this_source_builds():
    name = compiled_library.library_name((native_pack._SOURCE,), native_pack._FLAGS)
    committed = sorted(path.name for path in native_pack._PREBUILT.glob("native_pack-*.so"))
    assert committed == [f"{name}.so"], (
        "rebuild it: python -m halo.data.pipeline.native_bpe_ship, and commit prebuilt/"
    )


def test_a_committed_packer_is_loaded_instead_of_built(monkeypatch, tmp_path, capfd):
    monkeypatch.setenv("HALO_SCRATCH", str(tmp_path / "scratch"))
    assert native_pack.build_native_pack_library() is not None
    assert '"reason": "committed"' in capfd.readouterr().err
    assert not (tmp_path / "scratch").exists(), "nothing was built"


def test_a_packer_missing_from_the_prebuilt_dir_is_built_in_the_run(monkeypatch, tmp_path, capfd):
    monkeypatch.setattr(native_pack, "_PREBUILT", tmp_path / "absent")
    monkeypatch.setenv("HALO_SCRATCH", str(tmp_path / "scratch"))
    assert native_pack.build_native_pack_library() is not None, "no C compiler"
    assert '"reason": "built"' in capfd.readouterr().err


def test_a_committed_packer_that_does_not_load_is_built_in_the_run_and_says_so(monkeypatch, tmp_path, capfd):
    monkeypatch.setenv("HALO_SCRATCH", str(tmp_path / "scratch"))
    real = compiled_library.load_library

    def refuse(path):
        if native_pack._PREBUILT in path.parents:
            raise OSError("wrong ELF class")
        return real(path)

    monkeypatch.setattr(compiled_library, "load_library", refuse)
    assert native_pack.build_native_pack_library() is not None, "no C compiler"
    err = capfd.readouterr().err
    assert "WARNING native_pack does not use the committed" in err and "wrong ELF class" in err
    assert '"reason": "built"' in err


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
