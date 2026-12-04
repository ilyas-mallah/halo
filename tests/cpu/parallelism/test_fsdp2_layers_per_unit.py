#!/usr/bin/env python
"""``HALO_FSDP2_LAYERS_PER_UNIT`` sets how many decoder layers a ZeRO-2 shard group holds, the whole trunk at the layer
count, and every gradient shard and updated weight stays bit for bit what units of two give."""

import datetime
import json
import logging
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.distributed.tensor import DTensor

import halo.distributed.fsdp as fsdp
from halo.distributed.fsdp import LAYERS_PER_UNIT, IdentityParamSet, apply_fsdp2_per_layer, mixed_precision_policy
from halo.distributed.rank_uniform_env import rank_uniform_settings
from tests.common.gloo import run_gloo_ranks
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

ENV = "HALO_FSDP2_LAYERS_PER_UNIT"
WORLD = 2
LAYERS = 4
VOCAB = 128
STEPS = 2
LR = 0.05
PG_TIMEOUT = datetime.timedelta(seconds=120)


def _model() -> torch.nn.Module:
    torch.manual_seed(0)
    return tiny_family_model(
        TINY_DENSE_FAMILIES["qwen3"], overrides={"num_hidden_layers": LAYERS, "vocab_size": VOCAB}
    )


def _trunk_groups(model: torch.nn.Module, *, reshard_after_forward: bool = False) -> list[int]:
    """The layer count of each multi-module ``fully_shard`` call: the trunk's units, past their one-layer groups."""
    calls = []
    with (
        patch.object(fsdp, "fully_shard", side_effect=lambda modules, **_: calls.append(modules)),
        patch.object(fsdp, "_install_unit_hooks"),
    ):
        apply_fsdp2_per_layer(model, None, MixedPrecisionPolicy(), reshard_after_forward, IdentityParamSet())
    layers = list(model.model.layers)
    return [
        len(call) if isinstance(call, list) else 1
        for call in calls
        if (call if isinstance(call, list) else [call])[0] in layers
    ]


@pytest.mark.parametrize(("value", "expected"), ((None, LAYERS_PER_UNIT), ("4", 4), ("24", 24)))
def test_the_variable_sets_the_zero2_unit_and_zero3_keeps_one_layer(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, value)
    assert fsdp.layers_per_shard_group(reshard_after_forward=False) == expected
    assert fsdp.layers_per_shard_group(reshard_after_forward=True) == 1


@pytest.mark.parametrize("value", ("0", "-3", "two"))
def test_a_value_below_one_layer_keeps_the_default(monkeypatch, caplog, value):
    monkeypatch.setenv(ENV, value)
    with caplog.at_level(logging.WARNING):
        assert fsdp.layers_per_shard_group(reshard_after_forward=False) == LAYERS_PER_UNIT
    assert ENV in caplog.text


@pytest.mark.parametrize(("value", "groups"), ((None, [2, 2]), (str(LAYERS), [LAYERS]), ("64", [LAYERS])))
def test_the_wrap_groups_the_trunk_by_the_variable(monkeypatch, value, groups):
    if value is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, value)
    assert _trunk_groups(_model()) == groups
    assert _trunk_groups(_model(), reshard_after_forward=True) == [1] * LAYERS


def test_ranks_agree_on_the_unit_before_any_group_forms(monkeypatch):
    """A rank with other units issues another collective sequence, which hangs its peers."""
    monkeypatch.setenv(ENV, "24")
    assert rank_uniform_settings()[ENV] == 24


def _local(tensor: torch.Tensor) -> torch.Tensor:
    return (tensor.to_local() if isinstance(tensor, DTensor) else tensor).detach().clone()


def _train(units: int) -> tuple[list[float], list[torch.Tensor], list[torch.Tensor], int]:
    """Losses, this rank's gradient shards of the last step and its weight shards after it, and the group count."""
    mesh = init_device_mesh("cpu", (WORLD,))
    model = _model().train()
    policy = mixed_precision_policy(torch.float32, fp32_reduce=True, cast_forward_inputs=True)
    groups = apply_fsdp2_per_layer(model, mesh, policy, False, IdentityParamSet(), layers_per_unit=units)
    optimizer = torch.optim.SGD(model.parameters(), lr=LR)
    generator = torch.Generator().manual_seed(100 + torch.distributed.get_rank())
    losses = []
    for _ in range(STEPS):
        ids = torch.randint(0, VOCAB, (2, 9), generator=generator)
        logits = model(input_ids=ids).logits
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), ids[:, 1:].reshape(-1))
        loss.backward()
        losses.append(loss.item())
        grads = [_local(p.grad) for p in model.parameters()]
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return losses, grads, [_local(p) for p in model.parameters()], groups


def _parity_worker(rank: int, output: str) -> None:
    pairs, whole = _train(LAYERS_PER_UNIT), _train(LAYERS)
    verdict = {
        "losses": pairs[0] == whole[0],
        "grads": all(torch.equal(a, b) for a, b in zip(pairs[1], whole[1], strict=True)),
        "weights": all(torch.equal(a, b) for a, b in zip(pairs[2], whole[2], strict=True)),
        "groups": [pairs[3], whole[3]],
    }
    with open(f"{output}.{rank}", "w") as handle:
        json.dump(verdict, handle)


def test_one_group_for_the_trunk_reduces_and_steps_bit_for_bit_as_units_of_two(tmp_path):
    """Same values in the same layout, only fewer collectives: each element's reduce-scatter sum runs over the same
    ranks in the same order."""
    output = str(tmp_path / "verdict")
    run_gloo_ranks(_parity_worker, WORLD, output, pg_timeout=PG_TIMEOUT)
    for rank in range(WORLD):
        with open(f"{output}.{rank}") as handle:
            verdict = json.load(handle)
        # Two trunk units plus embedding backbone and root, against one trunk unit plus the same two.
        assert verdict["groups"] == [LAYERS // LAYERS_PER_UNIT + 2, 3], verdict
        assert verdict["losses"] and verdict["grads"] and verdict["weights"], verdict


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
