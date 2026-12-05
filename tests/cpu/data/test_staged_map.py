#!/usr/bin/env python
"""``staged_map`` is the plain map of a transform that runs inside ``coordinated_dataset_transform``, on the load rank
alone. It keeps what ``coordinated_map`` does to a map besides caching it: one pickle of the callable for all the
workers (inherited by forks, else pickled once), and the typed map of a dataset with a ``Json`` column."""

import types

import multiprocess
import pytest
from accelerate import PartialState
from datasets import Dataset, Features, Json, List, Value

PartialState()

from halo.data.pipeline import coordinated_map
from halo.data.pipeline.coordinated_map import _WorkerCallable, staged_map
from halo.data.pipeline.coordinated_map import coordinated_map as cached_map


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


def _add(row, *, amount):
    return {"x": row["x"] + amount}


def _upper_contents(row):
    return {"messages": [{**message, "content": message["content"].upper()} for message in row["messages"]]}


def _json_rows() -> Dataset:
    messages = [
        [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b", "payload": {"k": [1, 2]}}],
        [{"role": "user", "content": "c"}, {"role": "assistant", "content": "d", "payload": "text"}],
    ]
    features = Features({"messages": List({"role": Value("string"), "content": Value("string"), "payload": Json()})})
    return Dataset.from_dict({"messages": messages}, features=features)


@pytest.mark.parametrize(("num_proc", "pickled_once"), [(None, False), (1, False), (2, True)])
def test_workers_get_one_pickle_of_the_callable(monkeypatch, num_proc, pickled_once):
    seen = []
    plain_map = Dataset.map
    monkeypatch.setattr(
        Dataset, "map", lambda self, fn, **kwargs: seen.append((fn, kwargs)) or plain_map(self, fn, **kwargs)
    )
    rows = staged_map(Dataset.from_dict({"x": [1, 2, 3]}), _add, num_proc=num_proc, fn_kwargs={"amount": 2})
    assert rows["x"] == [3, 4, 5]
    ((fn, kwargs),) = seen
    assert isinstance(fn, _WorkerCallable) is pickled_once
    assert kwargs["num_proc"] == (num_proc if pickled_once else None)
    assert ("fn_kwargs" in kwargs) is not pickled_once


class _RefusingPickler:
    @staticmethod
    def dumps(obj):
        raise TypeError("refused by the workers' pickler")


def test_a_callable_the_workers_pickler_refuses_takes_the_plain_map_with_one_warning(monkeypatch, caplog):
    # Workers that are not forks get the callable by pickle; forked ones inherit it (the next test).
    monkeypatch.setattr(coordinated_map, "multiprocess", types.SimpleNamespace(get_start_method=lambda: "spawn"))
    monkeypatch.setattr(coordinated_map, "ForkingPickler", _RefusingPickler)
    caplog.set_level("WARNING", logger=coordinated_map.logger.name)
    coordinated_map._staged_pickle_fallbacks.clear()
    rows = Dataset.from_dict({"x": [1, 2, 3]})
    for _ in range(2):
        mapped = staged_map(rows, _add, num_proc=2, desc="refused map", fn_kwargs={"amount": 1})
        assert mapped["x"] == [2, 3, 4]
    warnings = [r.getMessage() for r in caplog.records if "does not pickle" in r.getMessage()]
    assert len(warnings) == 1 and "mapping it as datasets does" in warnings[0]
    coordinated_map._staged_pickle_fallbacks.clear()


@pytest.mark.skipif(multiprocess.get_start_method() != "fork", reason="inheritance needs the fork start method")
def test_forked_workers_inherit_the_callable_and_no_pickle_is_taken(monkeypatch, caplog):
    monkeypatch.setattr(coordinated_map, "ForkingPickler", _RefusingPickler)
    caplog.set_level("WARNING", logger=coordinated_map.logger.name)
    mapped = staged_map(
        Dataset.from_dict({"x": [1, 2, 3, 4]}), _add, num_proc=2, desc="inherited map", fn_kwargs={"amount": 1}
    )
    assert mapped["x"] == [2, 3, 4, 5]
    assert not [r for r in caplog.records if "does not pickle" in r.getMessage()]
    assert not coordinated_map._inherited_callables


def test_a_bound_method_is_refused_for_workers():
    class Holder:
        def rows(self, row):
            return row

    with pytest.raises(TypeError, match="bound method"):
        staged_map(Dataset.from_dict({"x": [1]}), Holder().rows, num_proc=2)


def test_a_json_column_takes_the_typed_map_and_matches_the_coordinated_map(monkeypatch):
    typed = []
    work = coordinated_map._typed_map_work
    monkeypatch.setattr(coordinated_map, "_typed_map_work", lambda *a, **k: typed.append(True) or work(*a, **k))
    source = _json_rows()
    assert coordinated_map.has_json_columns(source)

    staged = staged_map(source, _upper_contents, desc="staged json")
    assert typed == [True]
    cached = cached_map(source, _upper_contents, desc="cached json", num_proc=1)
    assert typed == [True, True]

    assert staged.features == cached.features
    assert staged.data.table.equals(cached.data.table)
    assert [message["content"] for message in staged[1]["messages"]] == ["C", "D"]
    assert staged[1]["messages"][1]["payload"] == "text"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
