"""Lazy expert loading keeps contiguous rows until runtime placement moves the weights."""

import copy

import pytest
import torch

from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.distributed.expert_parallel.placement import place_lpt
from halo.model_loading.lazy_safetensors.materialization import WeightAction
from halo.model_loading.parallel.lazy_plan import WeightPlanner
from tests.common.ep_stubs import no_ep_dispatcher
from tests.common.parallelism import stubbed_rank_ep_config
from tests.cpu.parallelism.test_ep_vs_reference_equivalence_cpu import E, _gpt_oss

KEY = "model.layers.0.mixer"


@pytest.mark.parametrize("rank", [0, 1])
def test_the_lazy_plan_and_layer_use_the_same_contiguous_experts(rank):
    config = stubbed_rank_ep_config(2, 2, rank, E, use_grouped_gemm=False)
    action, dim, start, end = WeightPlanner(config)._classify(f"{KEY}.experts.gate_up_proj")
    assert action is WeightAction.EXPERT_SHARD
    assert (dim, start, end) == (0, rank * (E // 2), (rank + 1) * (E // 2))

    block = _gpt_oss()
    for parameter in block.experts.parameters():
        torch.nn.init.normal_(parameter)
    sharded = copy.deepcopy(block)
    for name, parameter in block.experts.named_parameters():
        setattr(sharded.experts, name, torch.nn.Parameter(parameter[start:end].clone()))

    with no_ep_dispatcher():
        eager = EPGptOssMoELayer(block, config)
        lazy = EPGptOssMoELayer(sharded, config, weights_already_sharded=True)
    assert lazy._placement is None
    eager_params = dict(eager.expert_named_params())
    lazy_params = dict(lazy.expert_named_params())
    assert lazy_params.keys() == eager_params.keys()
    for name, weight in lazy_params.items():
        torch.testing.assert_close(weight, eager_params[name], rtol=0, atol=0)


@pytest.mark.parametrize("loads", [[0.0] * E, [1.0, 1.0, 1.0, 1000.0, 1.0, 1.0, 1.0, 1.0]])
def test_degenerate_loads_still_place_each_expert_once(loads):
    assert sorted(place_lpt(loads, 2)) == list(range(E))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
