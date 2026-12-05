#!/usr/bin/env python
"""The checkpoint readahead only reads the weight files into the page cache: it reads each byte once across a node's
ranks, stops when told, never raises into the run, and leaves the load nothing to see."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path

import pytest
from huggingface_hub import constants

import halo.model_loading.checkpoint_readahead as readahead
from halo.model_loading.checkpoint_readahead import (
    READAHEAD_ENV,
    CheckpointReadahead,
    cached_weight_files,
    start_checkpoint_readahead,
)
from tests.common.repo import REPO_ROOT

SHARD_BYTES = 5 * readahead._CHUNK // 2


def _checkpoint(root, shards=3, size=SHARD_BYTES):
    """A local directory with an index naming ``shards`` shard files of ``size`` random bytes each."""
    names = [f"model-{i + 1:05d}-of-{shards:05d}.safetensors" for i in range(shards)]
    for name in names:
        (root / name).write_bytes(os.urandom(size))
    weight_map = {f"layer.{i}.weight": name for i, name in enumerate(names)}
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    return [str(root / name) for name in names]


@pytest.fixture
def reads(monkeypatch):
    """(file name, offset, bytes) of every bulk read of a sweep; the real read still runs."""
    seen, names = [], {}
    real_open, real_preadv = os.open, os.preadv

    def open_(path, *args, **kwargs):
        fd = real_open(path, *args, **kwargs)
        names[fd] = os.path.basename(path)
        return fd

    def preadv(fd, buffers, offset):
        count = real_preadv(fd, buffers, offset)
        seen.append((names.get(fd), offset, count))
        return count

    monkeypatch.setattr(os, "open", open_)
    monkeypatch.setattr(os, "preadv", preadv)
    return seen


@pytest.fixture
def local_ranks(monkeypatch):
    def set_ranks(rank: int, world: int) -> None:
        monkeypatch.setenv("LOCAL_RANK", str(rank))
        monkeypatch.setenv("LOCAL_WORLD_SIZE", str(world))

    set_ranks(0, 1)
    return set_ranks


def _finish(sweep: CheckpointReadahead) -> None:
    sweep._thread.join(30)
    assert not sweep._thread.is_alive()
    sweep.stop()


def test_it_is_on_by_default_and_reads_every_byte_of_every_shard_in_order(tmp_path, reads, local_ranks, monkeypatch):
    paths = _checkpoint(tmp_path)
    monkeypatch.delenv(READAHEAD_ENV, raising=False)
    sweep = start_checkpoint_readahead(str(tmp_path), None)
    assert sweep is not None
    _finish(sweep)
    assert sweep.failure is None
    assert sweep.bytes_read == len(paths) * SHARD_BYTES
    order = [name for name, _, count in reads if count]
    assert order == sorted(order), "the files complete in index order"
    for path in paths:
        assert sum(count for name, _, count in reads if name == os.path.basename(path)) == SHARD_BYTES


@pytest.mark.parametrize("value", ["0", "false", "off", "no"])
def test_the_env_turns_it_off(tmp_path, reads, local_ranks, monkeypatch, value):
    _checkpoint(tmp_path)
    monkeypatch.setenv(READAHEAD_ENV, value)
    assert start_checkpoint_readahead(str(tmp_path), None) is None
    assert reads == []


@pytest.mark.parametrize("world", [1, 3, 8])
def test_the_ranks_of_a_node_read_each_byte_once(tmp_path, reads, local_ranks, world):
    paths = _checkpoint(tmp_path, shards=2)
    for rank in range(world):
        local_ranks(rank, world)
        sweep = start_checkpoint_readahead(str(tmp_path), None)
        assert sweep is not None
        _finish(sweep)
    for path in paths:
        spans = sorted(
            (offset, offset + count) for name, offset, count in reads if name == os.path.basename(path) and count
        )
        assert spans[0][0] == 0 and spans[-1][1] == os.path.getsize(path)
        assert all(end == start for (_, end), (start, _) in zip(spans, spans[1:], strict=False)), spans


def test_stop_ends_the_sweep_before_it_reads_on(tmp_path, local_ranks):
    paths = _checkpoint(tmp_path, shards=2)
    sweep = CheckpointReadahead(paths, 0, 1)
    sweep._stopped.set()
    sweep.start()
    sweep.stop()
    assert sweep.bytes_read == 0
    assert not sweep._thread.is_alive()


def test_a_failing_read_is_reported_by_stop_and_never_raised(tmp_path, local_ranks, monkeypatch, caplog):
    paths = _checkpoint(tmp_path, shards=1)

    def broken(*args, **kwargs):
        raise OSError("input/output error")

    monkeypatch.setattr(os, "preadv", broken)
    sweep = CheckpointReadahead(paths, 0, 1)
    sweep.start()
    sweep._thread.join(30)
    with caplog.at_level("WARNING"):
        sweep.stop()
    assert isinstance(sweep.failure, OSError)
    assert "ended early" in caplog.text and "input/output error" in caplog.text


@pytest.mark.parametrize("free", [None, 1024])
def test_it_stands_down_when_the_files_would_not_fit_in_free_memory(tmp_path, reads, local_ranks, monkeypatch, free):
    _checkpoint(tmp_path)
    monkeypatch.setattr(readahead, "_mem_available_bytes", lambda: free)
    assert start_checkpoint_readahead(str(tmp_path), None) is None
    assert reads == []


def test_a_checkpoint_not_on_this_host_yet_is_left_to_the_load(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty"))
    monkeypatch.setattr(readahead, "try_to_load_from_cache", lambda *args, **kwargs: None)
    with caplog.at_level("INFO"):
        assert start_checkpoint_readahead("org/not-cached", "abc") is None
    assert "no weight file of org/not-cached" in caplog.text


def test_a_hub_snapshot_in_the_cache_is_read_from_its_snapshot_directory(tmp_path, monkeypatch):
    snapshot = tmp_path / "models--org--m" / "snapshots" / "abc"
    snapshot.mkdir(parents=True)
    paths = _checkpoint(snapshot, shards=2, size=1024)
    (snapshot / "config.json").write_text("{}")
    asked = []

    def cached(repo, name, revision=None):
        asked.append((repo, name, revision))
        return str(snapshot / name) if name.endswith(".index.json") else None

    monkeypatch.setattr(readahead, "try_to_load_from_cache", cached)
    assert cached_weight_files("org/m", "abc") == paths
    assert asked[0] == ("org/m", "model.safetensors.index.json", "abc")


@pytest.mark.parametrize("revision", ["a1b2c3", None])
def test_the_real_hub_cache_layout_resolves_a_pinned_commit_and_main(tmp_path, monkeypatch, revision):
    repo = tmp_path / "models--org--m"
    snapshot = repo / "snapshots" / "a1b2c3"
    snapshot.mkdir(parents=True)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text("a1b2c3")
    paths = _checkpoint(snapshot, shards=2, size=1024)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    assert cached_weight_files("org/m", revision) == paths


def test_a_single_file_snapshot_is_read_whole(tmp_path, monkeypatch):
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(os.urandom(1024))
    monkeypatch.setattr(
        readahead,
        "try_to_load_from_cache",
        lambda repo, name, revision=None: str(weights) if name == "model.safetensors" else None,
    )
    assert cached_weight_files("org/m", None) == [str(weights)]


def test_a_shard_the_index_names_but_the_host_lacks_is_left_to_the_loader(tmp_path):
    paths = _checkpoint(tmp_path, shards=2, size=1024)
    os.remove(paths[0])
    assert cached_weight_files(str(tmp_path), None) == paths[1:]


def test_the_sweep_holds_no_byte_the_load_reads_differently(tmp_path, local_ranks):
    paths = _checkpoint(tmp_path, shards=2, size=readahead._CHUNK + 5)
    before = [Path(path).read_bytes() for path in paths]
    sweep = start_checkpoint_readahead(str(tmp_path), None)
    assert sweep is not None
    _finish(sweep)
    assert [Path(path).read_bytes() for path in paths] == before


def test_the_sft_script_starts_the_sweep_first_and_ends_it_in_a_finally_around_the_load():
    main = next(
        node
        for node in ast.parse((REPO_ROOT / "scripts/training/sft.py").read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    starts = [n.lineno for n in ast.walk(main) if isinstance(n, ast.Name) and n.id == "start_checkpoint_readahead"]
    loads = [n for n in ast.walk(main) if isinstance(n, ast.Try) and "load_policy_model" in ast.unparse(n.body)]
    assert len(starts) == 1 and len(loads) == 1
    assert starts[0] < min(
        n.lineno for n in ast.walk(main) if isinstance(n, ast.Name) and n.id == "load_token_sources"
    )
    assert "readahead.stop()" in ast.unparse(loads[0].finalbody)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
