#!/usr/bin/env python
"""A forked map worker inherits the map callable instead of unpickling a copy: state that cannot be pickled still
reaches it, the inherited entry is gone once the operation ends, and a pool that did not fork takes one payload."""

import threading

import multiprocess
import pytest
from datasets import Dataset

from halo.data.pipeline import coordinated_map as coordinated_map_module
from halo.data.pipeline.coordinated_map import coordinated_map

pytestmark = pytest.mark.skipif(multiprocess.get_start_method() != "fork", reason="the pool does not fork")


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


def test_workers_use_a_callable_that_cannot_be_pickled_and_the_entry_is_released():
    unpicklable = threading.Lock()

    def double(row):
        with unpicklable:
            return {"value": row["value"] * 2}

    mapped = coordinated_map(Dataset.from_dict({"value": list(range(40))}), double, num_proc=2)

    assert mapped["value"] == [2 * value for value in range(40)]
    assert coordinated_map_module._inherited_callables == {}


def test_a_pool_whose_children_forked_takes_the_registry_route(monkeypatch):
    monkeypatch.setattr(coordinated_map_module, "_pool_children_forked", lambda: True)
    worker = coordinated_map_module._WorkerCallable(len, None, "forked")
    with worker:
        fetch, args = worker.__reduce__()
    assert fetch is coordinated_map_module._fetch_inherited_callable
    assert args == ("forked",)


def test_a_pool_whose_children_did_not_fork_takes_the_payload_route(monkeypatch):
    """The start method says fork and the pool's children were not forked from this process: the task carries one
    payload instead of a registry key every worker would miss. The observation is patched rather than the start method,
    because a real spawn inside a pytest run re-enters the runner in the child; what this pins is the decision."""
    monkeypatch.setattr(coordinated_map_module, "_pool_children_forked", lambda: False)
    worker = coordinated_map_module._WorkerCallable(len, None, "did-not-fork")
    with worker:
        load, args = worker.__reduce__()
    assert load is coordinated_map_module._load_map_callable
    assert load(*args)([1, 2, 3]) == 3, "the payload route rebuilds the callable in the worker"


def test_a_worker_without_an_inherited_entry_names_the_pool_that_did_not_fork():
    with pytest.raises(RuntimeError, match="not a forked worker"):
        coordinated_map_module._fetch_inherited_callable("no-operation-registered-this")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
