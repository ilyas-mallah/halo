#!/usr/bin/env python
"""The page map's workers writing the artifact themselves (:func:`halo.data.pipeline.direct_artifact.pages_into_artifact`)
leave the artifact of the stock save: the same rows, schema message and sidecars, a check beside the map that refuses
it or a worker that fails leaves nothing, and the bake falls back to the stages."""

from __future__ import annotations

import json
import logging
import shutil

import pytest
from datasets import load_from_disk

from halo.data.pipeline import direct_artifact, parquet_pages
from halo.data.pipeline.coordinated_map import PACK_BATCH_ROWS, pack_whole_windows, scratch_dataset_maps
from halo.data.pipeline.direct_artifact import DATA_FILE
from halo.data.preprocessed.preparation import preprocess_dataset
from tests.cpu.data.test_pack_in_page_map import _SEQ_LENGTH, _config, _fast_tokenizer, _utf8_ids, _write

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs a C compiler")


def _bake(tmp_path, name: str, direct: bool, monkeypatch, workers: int, path: str):
    monkeypatch.setenv(direct_artifact.SWITCH, "1" if direct else "0")
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / f"cache-{name}"))
    monkeypatch.setenv("HALO_DATASET_NUM_PROC", str(workers))
    preprocess_dataset(
        parquet_pages.open_parquet_pages(path),
        _fast_tokenizer(),
        _config("bfd", workers),
        output_dir=str(tmp_path / name),
    )
    return load_from_disk(str(tmp_path / name))["train"]


def _sidecars(directory) -> dict:
    state = json.loads((directory / "train" / "state.json").read_text())
    state.pop("_fingerprint")
    return {
        "dict": json.loads((directory / "dataset_dict.json").read_text()),
        "state": state,
        "info": json.loads((directory / "train" / "dataset_info.json").read_text()),
    }


@pytest.mark.parametrize("workers", [1, 3, 5])
def test_a_bake_through_the_page_map_stores_the_stock_saves_rows_and_sidecars(workers, tmp_path, monkeypatch):
    path = _write(tmp_path / "in.parquet")
    stock = _bake(tmp_path, "stock", False, monkeypatch, workers, path)
    direct = _bake(tmp_path, "direct", True, monkeypatch, workers, path)
    assert direct.data.table.equals(stock.data.table)
    assert _sidecars(tmp_path / "direct") == _sidecars(tmp_path / "stock")
    assert direct.format == stock.format
    first = (tmp_path / "direct" / "train" / DATA_FILE).read_bytes()[: 8 + 8]
    assert first == (tmp_path / "stock" / "train" / DATA_FILE).read_bytes()[: 8 + 8], "the schema message differs"


def test_the_operation_log_lines_the_kit_clock_reads(tmp_path, monkeypatch, caplog):
    path = _write(tmp_path / "in.parquet")
    with caplog.at_level(logging.INFO, logger=direct_artifact.logger.name):
        _bake(tmp_path, "direct", True, monkeypatch, 3, path)
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("[")]
    assert lines == [
        "[map operation (tokenizing and packing train)] Main (rank 0)...",
        "[map operation (tokenizing and packing train)] Main (rank 0) completed",
    ]


def test_the_workers_write_no_shard_file(tmp_path, monkeypatch):
    path = _write(tmp_path / "in.parquet")
    _bake(tmp_path, "direct", True, monkeypatch, 3, path)
    assert not list((tmp_path / "cache-direct").glob("**/*_of_*.arrow")), "a shard file was written"


def test_a_check_beside_the_map_that_refuses_it_leaves_nothing_and_no_rows(tmp_path):
    path = _write(tmp_path / "in.parquet")
    with scratch_dataset_maps(str(tmp_path / "maps")):
        pages = parquet_pages.ParquetPages(path, path)
        rows = pages.tokenize(
            _utf8_ids,
            "text",
            desc="t",
            num_proc=3,
            cache_key_extras={},
            window=PACK_BATCH_ROWS,
            finish=lambda table: pack_whole_windows(table, _SEQ_LENGTH, "bfd"),
            beside=lambda: False,
            artifact=(str(tmp_path / "out"), "train"),
        )
    assert rows is None
    assert not (tmp_path / "out" / "train").exists()


def test_a_worker_that_fails_leaves_nothing_and_no_rows(tmp_path):
    path = _write(tmp_path / "in.parquet")

    def failing(table):
        raise RuntimeError("a finish that fails")

    with scratch_dataset_maps(str(tmp_path / "maps")):
        rows = parquet_pages.ParquetPages(path, path).tokenize(
            _utf8_ids,
            "text",
            desc="t",
            num_proc=3,
            cache_key_extras={},
            window=PACK_BATCH_ROWS,
            finish=failing,
            artifact=(str(tmp_path / "out"), "train"),
        )
    assert rows is None
    assert not (tmp_path / "out" / "train").exists()


def test_a_rejected_row_packs_the_stock_way_into_the_same_artifact(tmp_path, monkeypatch):
    path = _write(tmp_path / "in.parquet", empty_row=700)
    stock = _bake(tmp_path, "stock", False, monkeypatch, 3, path)
    direct = _bake(tmp_path, "direct", True, monkeypatch, 3, path)
    assert direct.data.table.equals(stock.data.table)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
