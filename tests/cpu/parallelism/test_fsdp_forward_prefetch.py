#!/usr/bin/env python
"""The forward-prefetch schedule ``apply_fsdp2_per_layer`` installs under ``HALO_FSDP_FORWARD_PREFETCH=1``: each trunk
unit names one target, the next unit's representative, in forward execution order; the MTP head, a looped model or a
run that sets the switch to 0 schedules nothing. On real FSDP2 units over gloo ranks the schedule is installed and
the weights, gradients and loss are bit equal to the unscheduled wrap."""

import datetime
import json
import logging
import os

import pytest
import torch
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh

from halo.distributed import fsdp
from halo.distributed.fsdp import IdentityParamSet, apply_fsdp2_per_layer, mixed_precision_policy
from tests.common.gloo import run_gloo_ranks
from tests.cpu.parallelism.test_fsdp2_layer_units import Case, _train
from tests.cpu.parallelism.test_fsdp2_layer_units import _wrap as _wrap_units

SWITCH = "HALO_FSDP_FORWARD_PREFETCH"


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(2))
        self.prefetched: list[list[nn.Module]] = []

    def set_modules_to_forward_prefetch(self, modules):
        self.prefetched.append(list(modules))


class _Model(nn.Module):
    def __init__(self, count: int):
        super().__init__()
        self.layers = nn.ModuleList(_Layer() for _ in range(count))


def _wrap(model: _Model) -> dict[int, list[list[nn.Module]]]:
    apply_fsdp2_per_layer(
        model,
        dp_mesh=None,
        mp_policy=mixed_precision_policy(torch.bfloat16, fp32_reduce=False, cast_forward_inputs=False),
        reshard_after_forward=False,
        ignored_params=IdentityParamSet(),
    )
    return {index: layer.prefetched for index, layer in enumerate(model.layers)}


@pytest.fixture(autouse=True)
def sharding(monkeypatch):
    """A wrap with no collectives: ``fully_shard`` keeps its groups out, ``_install_unit_hooks`` needs a real group."""
    monkeypatch.setattr(fsdp, "fully_shard", lambda *modules, **kwargs: None)
    monkeypatch.setattr(fsdp, "_install_unit_hooks", lambda unit: None)
    monkeypatch.setenv(SWITCH, "1")


def test_each_unit_prefetches_the_next_units_representative():
    model = _Model(6)

    # Units of two layers: 0 and 1 gather together, then 2 and 3, then 4 and 5, which has nothing after it.
    assert _wrap(model) == {0: [[model.layers[2]]], 1: [], 2: [[model.layers[4]]], 3: [], 4: [], 5: []}


def test_the_mtp_head_is_not_a_prefetch_target(monkeypatch):
    model = _Model(5)
    monkeypatch.setattr(fsdp, "find_mtp_head", lambda wrapped: wrapped.layers[4])

    # The head runs past every trunk layer from the backbone's forward hook, so it keeps its implicit schedule.
    assert _wrap(model) == {0: [[model.layers[2]]], 1: [], 2: [], 3: [], 4: []}


def test_a_looped_model_schedules_nothing(monkeypatch):
    model = _Model(6)
    monkeypatch.setattr(fsdp, "module_calls", lambda wrapped: {id(layer): 2 for layer in wrapped.layers})

    assert _wrap(model) == {index: [] for index in range(6)}


@pytest.mark.parametrize("value", ["0", "false"])
def test_the_switch_is_off_by_zero(monkeypatch, value):
    monkeypatch.setenv(SWITCH, value)

    assert _wrap(_Model(6)) == {index: [] for index in range(6)}


def test_the_switch_is_on_when_unset(monkeypatch):
    monkeypatch.delenv(SWITCH)
    model = _Model(6)

    assert _wrap(model) == {0: [[model.layers[2]]], 1: [], 2: [[model.layers[4]]], 3: [], 4: [], 5: []}


def test_on_is_loud_once_with_the_unit_count(caplog):
    with caplog.at_level(logging.WARNING, logger=fsdp.logger.name):
        _wrap(_Model(6))

    messages = [r.getMessage() for r in caplog.records if f"{SWITCH}=1" in r.getMessage()]
    assert len(messages) == 1 and "2 of 3 trunk units" in messages[0], messages


def test_a_schedule_that_cannot_run_says_so(monkeypatch, caplog):
    monkeypatch.setattr(fsdp, "module_calls", lambda wrapped: {id(layer): 2 for layer in wrapped.layers})
    with caplog.at_level(logging.WARNING, logger=fsdp.logger.name):
        _wrap(_Model(6))
    assert [r.getMessage() for r in caplog.records if "more than once per forward" in r.getMessage()]


def test_a_layer_that_is_not_an_fsdp2_module_stops_the_schedule_loudly(caplog):
    plain = [nn.Linear(2, 2) for _ in range(4)]
    with caplog.at_level(logging.WARNING, logger=fsdp.logger.name):
        fsdp._install_forward_prefetch(plain, [[0, 1], [2, 3]], [1] * 4)
    assert [r.getMessage() for r in caplog.records if "not an FSDP2 module" in r.getMessage()]


def test_a_trailing_single_layer_unit_prefetches_nothing():
    model = _Model(7)

    scheduled = _wrap(model)

    # Layers per unit is two under ZeRO-2, so a trailing single layer also opens a unit.
    assert [index for index, targets in scheduled.items() if targets] == [0, 2, 4]
    assert [len(targets[0]) for targets in scheduled.values() if targets] == [1, 1, 1]


def test_a_layer_the_stand_in_wrap_left_plain_schedules_nothing():
    """A harness that stands in for ``fully_shard`` leaves the layers unwrapped, so no layer names a target and the walk
    the caller runs afterwards is the plain one it was before the schedule existed."""
    plain = [nn.Linear(2, 2) for _ in range(4)]
    scheduling = [_Layer() for _ in range(2)]

    # No target to name: a plain layer raises nothing and takes no schedule.
    fsdp._install_forward_prefetch(plain, [[0, 1], [2, 3]], [1] * 4)
    fsdp._install_forward_prefetch([*plain, *scheduling], [[0, 1], [2, 3]], [1] * 6)

    assert [layer.prefetched for layer in scheduling] == [[], []]


# Real FSDP2 units on two gloo ranks, the layer units harness of ``test_fsdp2_layer_units``.
WORLD = 2
CASES = [Case(layers=4, gc="reentrant"), Case(layers=5, gc="nonreentrant"), Case(layers=4, gc="off"), Case(layers=3)]


def _prefetch_targets(model: nn.Module) -> list[int | None]:
    """Per decoder layer, the index of the layer whose group its state schedules to gather ahead of the forward."""
    layers = list(model.model.layers)
    states = [layer._get_fsdp_state() for layer in layers]
    targets = []
    for state in states:
        scheduled = getattr(state, "_states_to_forward_prefetch", [])
        targets.append(next((i for i, other in enumerate(states) if scheduled and other is scheduled[0]), None))
    return targets


def _worker(rank: int, out: str) -> None:
    mesh = init_device_mesh("cpu", (WORLD,))
    results = {}
    for case in CASES:
        for switch in ("0", "1"):
            os.environ[SWITCH] = switch
            record = _train(case, 2, mesh)
            results[f"{case.name}|{switch}"] = record
    # What the on arm scheduled, read from a fresh wrap.
    os.environ[SWITCH] = "1"
    model, _ = _wrap_units(Case(layers=5, gc="off"), 2, mesh)
    results["targets"] = _prefetch_targets(model)
    os.environ[SWITCH] = "0"
    model, _ = _wrap_units(Case(layers=5, gc="off"), 2, mesh)
    results["targets_off"] = _prefetch_targets(model)
    with open(f"{out}.{rank}", "w") as fh:
        json.dump(results, fh)


@pytest.fixture(scope="module")
def gloo_runs(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("prefetch") / "runs")
    run_gloo_ranks(_worker, WORLD, out, pg_timeout=datetime.timedelta(seconds=120))
    runs = []
    for rank in range(WORLD):
        with open(f"{out}.{rank}") as fh:
            runs.append(json.load(fh))
    return runs


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_the_prefetched_wrap_trains_bit_for_bit_like_the_plain_one(gloo_runs, case):
    for rank_runs in gloo_runs:
        stock, fast = rank_runs[f"{case.name}|0"], rank_runs[f"{case.name}|1"]
        for key in ("loss", "grads", "weights", "layout", "groups", "param_groups"):
            assert fast[key] == stock[key], f"{case.name}: {key} differs with the forward prefetch"


def test_the_prefetched_wrap_schedules_the_next_unit_and_the_plain_one_none(gloo_runs):
    for rank_runs in gloo_runs:
        # Five layers in units of two share a state per unit: the units (0, 1) and (2, 3) name the unit after them
        # (headed by layer 2 and layer 4), the last unit (4) names none.
        assert rank_runs["targets"] == [2, 2, 4, 4, None], rank_runs["targets"]
        assert rank_runs["targets_off"] == [None] * 5, rank_runs["targets_off"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
