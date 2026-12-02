#!/usr/bin/env python
"""Reading the replicated dense tensors once per node and broadcasting them (``HALO_REPLICATED_READ_ONCE=1``), on gloo
CPU ranks over a stand-in checkpoint: every rank ends with the tensors a per-rank read gives, rank 0 alone reads the
replicated bytes while the expert slices stay per rank, and a failure on rank 0, a rank whose guard already failed, a
multi-node run and a knob left off never hang a peer."""

import json
import os
import tempfile
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from safetensors.torch import save_file

from halo.model_loading.lazy_safetensors import materialization
from halo.model_loading.lazy_safetensors.materialization import WeightAction, WeightPlan, stream_planned_weights
from halo.runtime.consensus import DeferredRankFailure

_EXPERTS = 8
_DENSE = 12
_DENSE_ELEMENTS = 4096
_EXPERT_ELEMENTS = 64
_FILE = "model.safetensors"


def _checkpoint(root: Path) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(3)
    tensors = {f"dense.{i}": torch.randn(_DENSE_ELEMENTS, generator=generator).bfloat16() for i in range(_DENSE)}
    tensors["dense.int"] = torch.arange(10, dtype=torch.int64)
    tensors["experts"] = torch.randn(_EXPERTS, _EXPERT_ELEMENTS, generator=generator).bfloat16()
    save_file(tensors, str(root / _FILE))
    return tensors


def _plans(rank: int, world: int) -> list[WeightPlan]:
    per_rank = _EXPERTS // world if _EXPERTS % world == 0 else 1
    plans = [WeightPlan(WeightAction.REPLICATE, _FILE, key, key) for key in [f"dense.{i}" for i in range(_DENSE)]]
    plans.append(WeightPlan(WeightAction.REPLICATE, _FILE, "dense.int", "dense.int"))
    plans.append(
        WeightPlan(
            WeightAction.EXPERT_SHARD,
            _FILE,
            "experts",
            "experts",
            shard_start=rank * per_rank,
            shard_end=(rank + 1) * per_rank,
            shard_total=_EXPERTS,
        )
    )
    return plans


class _Shell(nn.Module):
    def __init__(self, world: int):
        super().__init__()
        per_rank = _EXPERTS // world if _EXPERTS % world == 0 else 1
        for i in range(_DENSE):
            setattr(self, f"dense_{i}", nn.Parameter(torch.empty(_DENSE_ELEMENTS, dtype=torch.bfloat16, device="meta")))
        self.register_buffer("dense_int", torch.empty(10, dtype=torch.int64, device="meta"))
        self.experts = nn.Parameter(torch.empty(per_rank, _EXPERT_ELEMENTS, dtype=torch.bfloat16, device="meta"))


def _model_keys(plans: list[WeightPlan]) -> list[WeightPlan]:
    renamed = []
    for plan in plans:
        key = plan.model_key.replace(".", "_")
        renamed.append(WeightPlan(**{**plan.__dict__, "model_key": key}))
    return renamed


def _worker(rank: int, world: int, root: str, scenario: str, init_file: str, out_dir: str) -> None:
    os.environ.update(LOCAL_WORLD_SIZE=str(world if scenario != "two_nodes" else max(1, world // 2)))
    if scenario != "off":
        os.environ["HALO_REPLICATED_READ_ONCE"] = "1"
    else:
        os.environ.pop("HALO_REPLICATED_READ_ONCE", None)
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    read_bytes = {"replicated": 0, "expert": 0}
    original = materialization.SafetensorsWeightLoader._read

    def counted(self, disk_key, plan):
        if scenario == "source_fails" and rank == 0 and disk_key == "dense.5":
            raise OSError("injected read failure")
        tensor = original(self, disk_key, plan)
        read_bytes["expert" if plan.action is WeightAction.EXPERT_SHARD else "replicated"] += (
            tensor.numel() * tensor.element_size()
        )
        return tensor

    materialization.SafetensorsWeightLoader._read = counted
    shell = _Shell(world)
    plans = _model_keys(_plans(rank, world))
    guard = DeferredRankFailure("stand-in load")
    if scenario == "guard_failed" and rank == world - 1:
        guard.run(lambda: 1 / 0)
    outcome = "ok"
    try:
        stream_planned_weights(
            shell,
            plans,
            {plan.model_key for plan in plans},
            model_path=root,
            weight_map={key: _FILE for key in (p.disk_key for p in plans)},
            device="cpu",
            dtype=torch.bfloat16,
            keep_fp32=frozenset(),
            run=guard.run,
            label="stand-in",
        )
        guard.reject()
    except RuntimeError as failure:
        outcome = f"raised: {failure}"
    finally:
        materialization.SafetensorsWeightLoader._read = original
    state = {k: v for k, v in shell.state_dict().items() if not v.is_meta}
    torch.save(state, Path(out_dir) / f"state{rank}.pt")
    (Path(out_dir) / f"rank{rank}.json").write_text(json.dumps({"outcome": outcome, "read_bytes": read_bytes}))
    dist.destroy_process_group()


def _run(world: int, scenario: str) -> tuple[list[dict], list[dict], dict[str, torch.Tensor]]:
    with tempfile.TemporaryDirectory() as tmp:
        root, out = Path(tmp) / "ckpt", Path(tmp) / "out"
        root.mkdir()
        out.mkdir()
        tensors = _checkpoint(root)
        mp.spawn(_worker, args=(world, str(root), scenario, str(Path(tmp) / "pg"), str(out)), nprocs=world, join=True)
        results = [json.loads((out / f"rank{r}.json").read_text()) for r in range(world)]
        states = [torch.load(out / f"state{r}.pt") for r in range(world)]
        return results, states, tensors


def _assert_loaded_like_the_checkpoint(states, tensors, world) -> None:
    per_rank = _EXPERTS // world if _EXPERTS % world == 0 else 1
    for rank, state in enumerate(states):
        for i in range(_DENSE):
            assert torch.equal(state[f"dense_{i}"], tensors[f"dense.{i}"]), (rank, i)
        assert torch.equal(state["dense_int"], tensors["dense.int"])
        assert torch.equal(state["experts"], tensors["experts"][rank * per_rank : (rank + 1) * per_rank])


@pytest.mark.parametrize("world", [2, 3, 8])
def test_rank_zero_reads_the_replicated_tensors_and_every_rank_gets_them(world):
    results, states, tensors = _run(world, "on")
    _assert_loaded_like_the_checkpoint(states, tensors, world)
    replicated = sum(t.numel() * t.element_size() for k, t in tensors.items() if k.startswith("dense"))
    assert [r["read_bytes"]["replicated"] for r in results] == [replicated] + [0] * (world - 1)
    expert_slice = _EXPERT_ELEMENTS * 2 * (_EXPERTS // world if _EXPERTS % world == 0 else 1)
    assert [r["read_bytes"]["expert"] for r in results] == [expert_slice] * world
    assert {r["outcome"] for r in results} == {"ok"}


@pytest.mark.parametrize("scenario", ["off", "two_nodes"])
def test_the_per_rank_read_stays_when_the_knob_is_off_or_the_run_spans_nodes(scenario):
    results, states, tensors = _run(4, scenario)
    _assert_loaded_like_the_checkpoint(states, tensors, 4)
    replicated = sum(t.numel() * t.element_size() for k, t in tensors.items() if k.startswith("dense"))
    assert [r["read_bytes"]["replicated"] for r in results] == [replicated] * 4


def test_a_failing_read_on_rank_zero_rejects_the_load_on_every_rank_without_a_hang():
    results, _, _ = _run(4, "source_fails")
    assert all(r["outcome"].startswith("raised:") and "injected read failure" in r["outcome"] for r in results), results


def test_a_rank_whose_guard_failed_takes_part_and_the_others_read_per_rank():
    results, _, tensors = _run(4, "guard_failed")
    assert all(r["outcome"].startswith("raised:") and "ZeroDivisionError" in r["outcome"] for r in results), results
    replicated = sum(t.numel() * t.element_size() for k, t in tensors.items() if k.startswith("dense"))
    # The failed rank reads nothing; the three others, finding the set emptied, each read their own copy.
    assert sorted(r["read_bytes"]["replicated"] for r in results) == [0, replicated, replicated, replicated]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
