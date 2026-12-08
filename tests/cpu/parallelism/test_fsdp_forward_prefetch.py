#!/usr/bin/env python
"""The forward-prefetch schedule ``apply_fsdp2_per_layer`` installs: each trunk unit names one target, the next unit's
representative, in forward execution order, and the MTP head, a looped model or a run that turned the switch off
schedules nothing. The switch is off unless asked for, and only the offline GRPO script asks for it."""

import ast
import inspect
import os
import textwrap

import pytest
import torch
import torch.nn as nn

import scripts.training.grpo.offline as offline_grpo_script
from halo.distributed import fsdp
from halo.distributed.fsdp import IdentityParamSet, apply_fsdp2_per_layer, mixed_precision_policy
from halo.env import env_default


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
    monkeypatch.delenv("HALO_FSDP_FORWARD_PREFETCH", raising=False)


@pytest.fixture
def switched_on(monkeypatch):
    """The variable the offline GRPO script sets; the default is off, so a schedule test asks for it explicitly."""
    monkeypatch.setenv("HALO_FSDP_FORWARD_PREFETCH", "1")


def test_the_default_schedules_nothing():
    """Only the offline GRPO script turns the schedule on: every other row, SFT included, keeps its implicit one."""
    assert _wrap(_Model(6)) == {index: [] for index in range(6)}


def test_each_unit_prefetches_the_next_units_representative(switched_on):
    model = _Model(6)

    # Units of two layers: 0 and 1 gather together, then 2 and 3, then 4 and 5, which has nothing after it.
    assert _wrap(model) == {0: [[model.layers[2]]], 1: [], 2: [[model.layers[4]]], 3: [], 4: [], 5: []}


def test_the_mtp_head_is_not_a_prefetch_target(monkeypatch, switched_on):
    model = _Model(5)
    monkeypatch.setattr(fsdp, "find_mtp_head", lambda wrapped: wrapped.layers[4])

    # The head runs past every trunk layer from the backbone's forward hook, so it keeps its implicit schedule.
    assert _wrap(model) == {0: [[model.layers[2]]], 1: [], 2: [], 3: [], 4: []}


def test_a_looped_model_schedules_nothing(monkeypatch, switched_on):
    model = _Model(6)
    monkeypatch.setattr(fsdp, "module_calls", lambda wrapped: {id(layer): 2 for layer in wrapped.layers})

    assert _wrap(model) == {index: [] for index in range(6)}


def test_an_explicit_zero_turns_the_schedule_off(monkeypatch):
    monkeypatch.setenv("HALO_FSDP_FORWARD_PREFETCH", "0")

    assert _wrap(_Model(6)) == {index: [] for index in range(6)}


def test_the_script_default_is_set_when_unset_and_the_schedule_follows():
    env_default("HALO_FSDP_FORWARD_PREFETCH", "1")

    assert os.environ["HALO_FSDP_FORWARD_PREFETCH"] == "1"
    assert [index for index, targets in _wrap(_Model(7)).items() if targets] == [0, 2, 4]


@pytest.mark.parametrize("preset", ["0", "false", ""])
def test_the_script_default_leaves_a_preset_value_as_it_is(monkeypatch, preset):
    monkeypatch.setenv("HALO_FSDP_FORWARD_PREFETCH", preset)

    env_default("HALO_FSDP_FORWARD_PREFETCH", "1")

    assert os.environ["HALO_FSDP_FORWARD_PREFETCH"] == preset
    assert _wrap(_Model(6)) == {index: [] for index in range(6)}


def test_the_offline_grpo_script_turns_the_schedule_on_before_the_wrap():
    """The step the overlap was measured on, and the only one: ``main`` sets the variable before the model load, which
    is where ``apply_fsdp2_per_layer`` reads it, and ``setdefault`` leaves an explicit ``=0`` on the command line."""
    main = ast.parse(textwrap.dedent(inspect.getsource(offline_grpo_script.main))).body[0]

    switches = [
        index
        for index, statement in enumerate(main.body)
        if ast.unparse(statement) == "env_default('HALO_FSDP_FORWARD_PREFETCH', '1')"
    ]
    model_load = next(
        index for index, statement in enumerate(main.body) if "load_model_and_tokenizer(" in ast.unparse(statement)
    )
    assert len(switches) == 1
    assert switches[0] < model_load


def test_a_trailing_single_layer_unit_prefetches_nothing(switched_on):
    model = _Model(7)

    scheduled = _wrap(model)

    # Layers per unit is two under ZeRO-2, so a trailing single layer also opens a unit.
    assert [index for index, targets in scheduled.items() if targets] == [0, 2, 4]
    assert [len(targets[0]) for targets in scheduled.values() if targets] == [1, 1, 1]


def test_a_layer_the_stand_in_wrap_left_plain_schedules_nothing(switched_on):
    """A harness that stands in for ``fully_shard`` leaves the layers unwrapped, so no layer names a target and the walk
    the caller runs afterwards is the plain one it was before the schedule existed."""
    plain = [nn.Linear(2, 2) for _ in range(4)]
    scheduling = [_Layer() for _ in range(2)]

    # No target to name: a plain layer raises nothing and takes no schedule.
    fsdp._install_forward_prefetch(plain, [[0, 1], [2, 3]], [1] * 4)
    fsdp._install_forward_prefetch([*plain, *scheduling], [[0, 1], [2, 3]], [1] * 6)

    assert [layer.prefetched for layer in scheduling] == [[], []]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
