"""The clip and the sweep ask for the top level model and its parameter walk every step: both are taken once per model
object, still follow a replaced model and a flipped ``requires_grad``, and classify exactly as an uncached walk."""

from types import MethodType, SimpleNamespace
from unittest import mock

import pytest
import torch
from torch import nn

from halo.trainers import distributed_trainer
from halo.trainers.distributed_trainer import DistributedTrainerMixin


def _model() -> nn.Module:
    model = nn.Sequential(nn.Linear(2, 2), nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2)))
    for param in model.parameters():
        param.grad = torch.zeros_like(param)
    return model


def _host(model: nn.Module, expert_ids: set[int]) -> SimpleNamespace:
    host = SimpleNamespace(
        model=model,
        _get_sharded_expert_param_ids=lambda: expert_ids,
        _get_ep_param_ids=lambda: set(),
    )
    host._top_level_model = MethodType(DistributedTrainerMixin._top_level_model, host)
    host._classify_deferred_params = MethodType(DistributedTrainerMixin._classify_deferred_params, host)
    return host


def test_the_unwrap_runs_once_per_model_object():
    first, second = _model(), _model()
    host = _host(first, set())
    with mock.patch.object(
        distributed_trainer, "unwrap_framework_wrappers", wraps=distributed_trainer.unwrap_framework_wrappers
    ) as unwrap:
        assert host._top_level_model() is first
        assert host._top_level_model() is first
        assert unwrap.call_count == 1
        host.model = second
        assert host._top_level_model() is second
        assert unwrap.call_count == 2


def test_the_classification_matches_an_uncached_walk_and_walks_once():
    model = _model()
    expert_ids = {id(param) for param in model[0].parameters()}
    host = _host(model, expert_ids)
    ep_cfg = SimpleNamespace(is_deferred_dp=False)
    with mock.patch.object(nn.Module, "named_parameters", autospec=True, wraps=nn.Module.named_parameters) as walk:
        experts, world, replica = host._classify_deferred_params(ep_cfg)
        again = host._classify_deferred_params(ep_cfg)
        assert sum(call.args[0] is model for call in walk.call_args_list) == 1
    assert [id(p) for p in experts] == [id(p) for p in model[0].parameters()]
    assert [id(p) for p in world] == [id(p) for p in model[1].parameters()]
    assert replica == []
    assert [[id(p) for p in group] for group in again] == [[id(p) for p in group] for group in (experts, world, [])]


def test_a_frozen_parameter_leaves_the_next_classification():
    model = _model()
    host = _host(model, set())
    ep_cfg = SimpleNamespace(is_deferred_dp=False)
    assert len(host._classify_deferred_params(ep_cfg)[1]) == 6
    model[0].weight.requires_grad_(False)
    world = host._classify_deferred_params(ep_cfg)[1]
    assert len(world) == 5 and all(param is not model[0].weight for param in world)


def test_a_replaced_model_is_walked_again():
    first, second = _model(), _model()
    host = _host(first, set())
    ep_cfg = SimpleNamespace(is_deferred_dp=False)
    assert host._classify_deferred_params(ep_cfg)[1][0] is first[0].weight
    host.model = second
    assert host._classify_deferred_params(ep_cfg)[1][0] is second[0].weight


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
