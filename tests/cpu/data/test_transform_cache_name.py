#!/usr/bin/env python
"""A prepared copy is named by what it was built from: content the toolkit stamped, the code that built it, and
nothing a cache file path alone would share between two different selections of one file."""

import pytest
from datasets import Dataset, DatasetDict, load_from_disk

from halo.data.pipeline.map_cache_key import stamp_cache_key, transform_cache_name


def _saved_selection(tmp_path, seed):
    """One file on disk, shuffled: the same length and the same cache file path as any other shuffle of it."""
    if not (tmp_path / "raw").exists():
        Dataset.from_dict({"x": list(range(32))}).save_to_disk(str(tmp_path / "raw"))
    return load_from_disk(str(tmp_path / "raw")).shuffle(seed=seed)


def test_an_unstamped_disk_backed_split_is_never_reused_across_runs(tmp_path):
    first, second = _saved_selection(tmp_path, 1), _saved_selection(tmp_path, 2)
    assert first.cache_files and len(first) == len(second)
    assert first.to_dict() != second.to_dict()
    for dataset in (first, DatasetDict({"train": first, "test": second})):
        assert transform_cache_name("prep", dataset, {}, "run-a") != transform_cache_name("prep", dataset, {}, "run-b")


def test_a_stamped_split_is_reused_across_runs_and_stamps_tell_selections_apart(tmp_path):
    first, second = _saved_selection(tmp_path, 1), _saved_selection(tmp_path, 2)
    stamp_cache_key(first, "loaded_a")
    stamp_cache_key(second, "loaded_b")
    assert transform_cache_name("prep", first, {}, "run-a") == transform_cache_name("prep", first, {}, "run-b")
    assert transform_cache_name("prep", first, {}, "run-a") != transform_cache_name("prep", second, {}, "run-a")
    both = DatasetDict({"train": first, "test": second})
    assert transform_cache_name("prep", both, {}, "run-a") == transform_cache_name("prep", both, {}, "run-b")


def test_one_unstamped_split_of_a_dict_scopes_the_whole_copy_to_its_run(tmp_path):
    stamped, unstamped = _saved_selection(tmp_path, 1), _saved_selection(tmp_path, 2)
    stamp_cache_key(stamped, "loaded_a")
    both = DatasetDict({"train": stamped, "test": unstamped})
    assert transform_cache_name("prep", both, {}, "run-a") != transform_cache_name("prep", both, {}, "run-b")


def _render_v1(row):
    return {"y": row["x"] + 1}


def _render_v2(row):
    return {"y": row["x"] + 2}


@pytest.mark.parametrize("functions", [(_render_v1,), (_render_v1, _render_v2)])
def test_the_name_changes_with_the_code_it_names(functions):
    data = Dataset.from_dict({"x": [1, 2]})
    stamp_cache_key(data, "loaded_a")
    without = transform_cache_name("prep", data, {}, "run-a")
    named = transform_cache_name("prep", data, {}, "run-a", functions)
    assert named != without
    assert named == transform_cache_name("prep", data, {}, "run-b", functions)
    assert named != transform_cache_name(
        "prep", data, {}, "run-a", functions[::-1] if len(functions) > 1 else (_render_v2,)
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
