#!/usr/bin/env python
"""The forward-prefetch schedule ``apply_fsdp2_per_layer`` installs: each trunk unit names one target, the next unit's
representative, in forward execution order, and the MTP head, a looped model or a run that turned the switch off
schedules nothing."""

import pytest
import torch
import torch.nn as nn

from halo.distributed import fsdp
from halo.distributed.fsdp import IdentityParamSet, apply_fsdp2_per_layer, mixed_precision_policy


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


def test_the_switch_turns_the_schedule_off(monkeypatch):
    monkeypatch.setenv("HALO_FSDP_FORWARD_PREFETCH", "0")

    assert _wrap(_Model(6)) == {index: [] for index in range(6)}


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
