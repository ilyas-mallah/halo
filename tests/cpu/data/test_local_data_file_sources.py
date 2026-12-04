"""A local path classified as a data file loads, the form the rejection-sampling scripts emit; a
``load_from_disk``-only route reads just ``save_to_disk`` directories."""

import json
import os
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset
from datasets.exceptions import DatasetGenerationError

from halo.data.sources import loading, parquet_stream_cache
from halo.data.sources.loading import load_dataset_from_source, load_datasets
from halo.data.sources.paths import parse_dataset_source

ROWS = [{"prompt": "a", "label": 0}, {"prompt": "b", "label": 1}, {"prompt": "c", "label": 2}]
CAST_ERROR = "Couldn't cast array of type struct<role: string, content: string, thinking: string>"


def test_jsonl_file_loads_the_rows_it_contains(tmp_path):
    path = tmp_path / "samples.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in ROWS))

    assert parse_dataset_source(str(path))[0] == "local"
    loaded = load_dataset_from_source(str(path))

    train = loaded["train"] if not isinstance(loaded, Dataset) else loaded
    assert len(train) == len(ROWS), f"expected {len(ROWS)} rows, got {len(train)}"
    assert train["prompt"] == ["a", "b", "c"]


@pytest.mark.parametrize("suffix", [".json", ".parquet", ".csv"])
def test_every_advertised_file_extension_loads(tmp_path, suffix):
    """Each extension `parse_dataset_source` accepts needs a builder, or the claim is false."""
    path = tmp_path / f"samples{suffix}"
    dataset = Dataset.from_list(ROWS)
    if suffix == ".json":
        path.write_text(json.dumps(ROWS))
    elif suffix == ".parquet":
        dataset.to_parquet(str(path))
    else:
        dataset.to_csv(str(path))

    loaded = load_dataset_from_source(str(path))
    train = loaded["train"] if not isinstance(loaded, Dataset) else loaded
    assert len(train) == len(ROWS)


def test_the_same_relative_parquet_path_in_two_folders_loads_each_folders_rows(tmp_path, monkeypatch):
    """Same spelling, size and mtime, another file: the cached copy of one must not answer for the other."""
    for folder, word in (("x", "aa"), ("y", "bb")):
        (tmp_path / folder).mkdir()
        pq.write_table(pa.table({"text": [word]}), tmp_path / folder / "sample.parquet")
        os.utime(tmp_path / folder / "sample.parquet", ns=(10**18, 10**18))
    sizes = {(tmp_path / folder / "sample.parquet").stat().st_size for folder in "xy"}
    assert len(sizes) == 1
    loaded = []
    for folder in "xy":
        monkeypatch.chdir(tmp_path / folder)
        loaded.append(list(load_dataset_from_source("./sample.parquet")["train"]["text"]))
    assert loaded == [["aa"], ["bb"]]


def test_a_parquet_selector_of_shards_loads_through_the_builder(tmp_path):
    for shard in range(2):
        pq.write_table(pa.table({"prompt": [f"row {shard}"]}), tmp_path / f"shard-{shard}.parquet")
    loaded = load_dataset_from_source(str(tmp_path / "shard-*.parquet"))
    assert sorted(loaded["train"]["prompt"]) == ["row 0", "row 1"]


def test_a_parquet_file_of_several_row_groups_loads_every_row_in_order(tmp_path):
    path = tmp_path / "groups.parquet"
    pq.write_table(pa.Table.from_pylist(ROWS), path, row_group_size=1)
    assert pq.ParquetFile(path).num_row_groups == len(ROWS)
    assert load_dataset_from_source(str(path))["train"].to_list() == ROWS


def test_two_threads_loading_one_cold_parquet_file_both_get_its_rows(tmp_path, monkeypatch):
    """Both miss the cached copy, then each writes its own pieces and one rename wins."""
    path = tmp_path / "samples.parquet"
    Dataset.from_list(ROWS).to_parquet(str(path))
    together, opened = threading.Barrier(2), parquet_stream_cache.PageGroupReader

    def open_together(source):
        together.wait(30)
        return opened(source)

    monkeypatch.setattr(parquet_stream_cache, "PageGroupReader", open_together)
    with ThreadPoolExecutor(2) as pool:
        loaded = list(pool.map(load_dataset_from_source, [str(path)] * 2))
    assert [each["train"].to_list() for each in loaded] == [ROWS, ROWS]


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes into a read only folder")
def test_a_parquet_file_loads_through_the_builder_when_the_cache_cannot_be_written(tmp_path, monkeypatch):
    path = tmp_path / "samples.parquet"
    Dataset.from_list(ROWS).to_parquet(str(path))
    (tmp_path / "cache").mkdir(mode=0o500)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    assert load_dataset_from_source(str(path))["train"].to_list() == ROWS
    assert list((tmp_path / "cache").iterdir()) == []


def test_saved_directory_still_loads_through_load_from_disk(tmp_path):
    """The file branch must not capture the directory form it shares a source type with."""
    directory = tmp_path / "saved"
    Dataset.from_list(ROWS).save_to_disk(str(directory))

    loaded = load_dataset_from_source(str(directory))
    assert len(loaded) == len(ROWS)


def test_a_missing_data_file_raises_a_named_error(tmp_path):
    """Fail loud and say which forms are legal: a silent empty dataset trains on nothing."""
    with pytest.raises(FileNotFoundError, match="save_to_disk"):
        load_dataset_from_source(str(tmp_path / "absent.jsonl"))


def test_a_failed_data_file_load_shows_the_error_datasets_chained(tmp_path, monkeypatch):
    """``datasets`` raises ``DatasetGenerationError`` over the error that names the problem, here a message key first
    seen after the loader's first chunk; without it the traceback only says the generation failed."""

    def late_key_load(*args, **kwargs):
        try:
            raise TypeError(CAST_ERROR)
        except TypeError as cast:
            raise DatasetGenerationError("An error occurred while generating the dataset") from cast

    monkeypatch.setattr(loading, "load_dataset", late_key_load)
    path = tmp_path / "late-key.jsonl"
    path.write_text(json.dumps(ROWS[0]))

    with pytest.raises(DatasetGenerationError) as raised:
        load_datasets(str(path), None, None, conversation_field="prompt", template_columns={})
    assert CAST_ERROR in "".join(traceback.format_exception(raised.value))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
