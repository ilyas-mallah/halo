#!/usr/bin/env python
"""W5: a fixed per layer permutation of expert ids moves which experts a rank holds, and nothing else, so a placed
layer's outputs, expert gradients and router gradients equal the contiguous layer's. Off unless a table is loaded."""

from __future__ import annotations

import copy
import json

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.distributed.expert_parallel.families.qwen3 import EPQwen3MoELayer
from halo.distributed.expert_parallel.families.zaya import EPZayaMoELayer
from halo.distributed.expert_parallel.placement import ENV_TABLE, ExpertPlacementTable
from halo.model_loading.lazy_safetensors.materialization import SafetensorsWeightLoader, WeightAction
from halo.model_loading.parallel.lazy_plan import WeightPlanner
from tests.common.parallelism import single_process_ep_config
from tests.cpu.parallelism.test_ep_vs_reference_equivalence_cpu import (
    E,
    _block_inputs,
    _nemotron_h,
    _qwen3_moe,
    _zaya,
)

# The block's module path as the EP patch hands it to a layer, and the block index a table row is keyed by.
KEY = "model.layers.0.mixer"
INDEX = 0
# Reversed ids: every slot lands on the far end of the expert axis, which no contiguous run reaches.
ROW = tuple(reversed(range(E)))
# The sibling harness's band, ~6x its measured worst case: only the order of the weighted sum moves.
_RELATIVE_BAND = 2e-6

_FAMILIES = [
    ("nemotron_h", _nemotron_h, EPNemotronHMoELayer),
    ("qwen3_moe", _qwen3_moe, EPQwen3MoELayer),
]
_DTYPES = (torch.float64, torch.float32)
_DTYPE_IDS = {torch.float64: "fp64", torch.float32: "fp32"}


def _wrapped(factory, wrapper, dtype, row=ROW):
    """The one block wrapped twice, contiguous and placed, off the same drawn weights."""
    torch.manual_seed(0)
    block = factory().to(dtype)
    for parameter in block.parameters():
        nn.init.normal_(parameter, std=0.2)
    for _name, buffer in block.named_buffers():
        if buffer.is_floating_point():
            nn.init.normal_(buffer, std=0.3)
    config = single_process_ep_config(E)
    placed_config = single_process_ep_config(E)
    placed_config.expert_placement = ExpertPlacementTable({INDEX: row}, E, 1)
    return (
        wrapper(copy.deepcopy(block), config, layer_key=KEY).cpu(),
        wrapper(copy.deepcopy(block), placed_config, layer_key=KEY).cpu(),
    )


def _forward_and_backward(layer, args, cotangent=None):
    """The primary output, the input gradient and ``layer``'s own parameters left holding theirs."""
    tokens = args[0].clone().requires_grad_(True)
    output = layer(tokens, *args[1:])
    primary = output[0] if isinstance(output, tuple) else output
    if cotangent is None:
        cotangent = torch.randn(primary.shape, dtype=primary.dtype, generator=torch.Generator().manual_seed(5))
    primary.backward(cotangent)
    return primary, tokens.grad, cotangent


def _compare_gradients(contiguous, placed, rows, tolerance):
    """Every parameter gradient, the expert ones after mapping the placed layer's slots back to their ids."""
    expert_names = {name for name, _ in contiguous.expert_named_params()}
    placed_params = dict(placed.named_parameters())
    for name, param in contiguous.named_parameters():
        got = placed_params[name].grad
        if param.grad is None:
            assert got is None, f"{name} gained a gradient the contiguous layout leaves unset"
            continue
        assert got is not None, f"{name} lost its gradient under the placement"
        reference = param.grad[rows] if name in expert_names else param.grad
        assert torch.allclose(got, reference, rtol=0, atol=tolerance(reference)), (
            f"{name}: gradient differs by {(got - reference).abs().max().item():.3e}"
        )


@pytest.mark.parametrize("dtype", _DTYPES, ids=lambda d: _DTYPE_IDS[d])
def test_one_expert_a_token_is_bit_identical(dtype):
    """Zaya routes one expert a token, so each output has one summand and the accumulation order cannot mask a
    wrong expert: anything but a relabelling shows up bit for bit."""
    contiguous, placed = _wrapped(_zaya, EPZayaMoELayer, dtype)
    args = _block_inputs(dtype)
    expected, expected_tokens, cotangent = _forward_and_backward(contiguous, args)
    actual, actual_tokens, _ = _forward_and_backward(placed, args, cotangent)

    # Anti-vacuity: an all-zero output would make the comparison pass whatever the placement did.
    assert expected.abs().max().item() > 1e-2
    assert torch.equal(actual, expected), "the placed layer's output is not the contiguous layer's"
    assert torch.equal(actual_tokens, expected_tokens)

    rows = torch.tensor(ROW)
    placed_params = dict(placed.expert_named_params())
    for name, param in contiguous.expert_named_params():
        # Slot s holds the original expert ROW[s], so the placed rows map back onto the contiguous ones.
        assert torch.equal(placed_params[name][rows], param), f"{name}: the placed rows are not the table's experts"
    _compare_gradients(contiguous, placed, rows, tolerance=lambda _reference: 0.0)


@pytest.mark.parametrize("dtype", _DTYPES, ids=lambda d: _DTYPE_IDS[d])
@pytest.mark.parametrize("family", _FAMILIES, ids=[family[0] for family in _FAMILIES])
def test_three_experts_a_token_matches_within_the_sum_order_band(family, dtype):
    """Top_k 3 sums three per-expert outputs per token, and the placement reorders those summands, so the band covers
    association alone; a moved expert leaves it by orders of magnitude."""
    _name, factory, wrapper = family
    contiguous, placed = _wrapped(factory, wrapper, dtype)
    args = _block_inputs(dtype)
    expected, expected_tokens, cotangent = _forward_and_backward(contiguous, args)
    actual, actual_tokens, _ = _forward_and_backward(placed, args, cotangent)

    assert expected.abs().max().item() > 1e-2
    band = _RELATIVE_BAND * expected.abs().max().item()
    assert torch.allclose(actual, expected, rtol=0, atol=band), (
        f"{family[0]}: output differs by {(actual - expected).abs().max().item():.3e} (band {band:.3e})"
    )
    assert torch.allclose(actual_tokens, expected_tokens, rtol=0, atol=band)
    _compare_gradients(contiguous, placed, torch.tensor(ROW), tolerance=lambda reference: 2 * band)


def test_the_load_record_sees_routed_ids_and_dispatch_sees_slots():
    """The whole seam: the router's own ids stay with the balancing counter, and DeepEP receives their slots."""
    _contiguous, placed = _wrapped(_zaya, EPZayaMoELayer, torch.float64)
    seen = {}

    def record_dispatch(x, topk_idx, topk_weights, *, owner):
        seen["slots"] = topk_idx.clone()
        return x, topk_idx, topk_weights, None, None

    def record_load(indices):
        seen["routed"] = indices.clone()

    placed.dispatcher.dispatch = record_dispatch
    placed._record_expert_load = record_load

    placed(*_block_inputs(torch.float64))

    assert "slots" in seen and "routed" in seen, "the forward did not reach the dispatch or the load record"
    assert not torch.equal(seen["slots"], seen["routed"]), "the placement did not move any routed id"
    assert torch.equal(torch.tensor(ROW)[seen["slots"]], seen["routed"]), (
        "the dispatched slots are not the placement slots of the routed ids"
    )


def test_a_row_that_is_not_a_permutation_is_refused():
    with pytest.raises(ValueError, match="not a permutation"):
        ExpertPlacementTable({INDEX: (0, 1, 2, 3, 4, 5, 6, 6)}, E, 1)
    with pytest.raises(ValueError, match="not a permutation"):
        ExpertPlacementTable({INDEX: ROW + (E,)}, E, 1)


def test_a_table_for_another_expert_count_or_width_is_refused():
    table = ExpertPlacementTable({INDEX: ROW}, E, 1)
    with pytest.raises(ValueError, match="fitted for"):
        table.check(2 * E, 1)
    with pytest.raises(ValueError, match="fitted for"):
        table.check(E, 2)
    table.check(E, 1)


def test_a_block_the_table_omits_raises_unless_the_table_allows_it():
    table = ExpertPlacementTable({INDEX: ROW}, E, 1)
    with pytest.raises(ValueError, match="no row for MoE block"):
        table.resolve("model.layers.9.mixer")
    # A head beside the tower is a layout the table may leave contiguous, and it says so.
    allowed = ExpertPlacementTable({INDEX: ROW}, E, 1, unlisted_contiguous=True)
    assert allowed.resolve("model.layers.9.mixer") is None


def test_the_switch_reads_a_table_file_and_is_off_when_unset(monkeypatch, tmp_path):
    path = tmp_path / "placement.json"
    path.write_text(
        json.dumps(
            {
                "format": "halo-ep-expert-placement-v2",
                "num_experts": E,
                "ep_size": 1,
                "layers": {str(INDEX): list(ROW)},
            }
        )
    )
    monkeypatch.delenv(ENV_TABLE, raising=False)
    assert ExpertPlacementTable.from_env() is None
    assert single_process_ep_config(E).expert_placement is None

    monkeypatch.setenv(ENV_TABLE, str(path))
    table = single_process_ep_config(E).expert_placement
    assert table is not None and table.resolve(KEY) is not None
    path.write_text(
        json.dumps({"format": "something-else", "num_experts": E, "ep_size": 1, "layers": {str(INDEX): ROW}})
    )
    with pytest.raises(ValueError, match="format is"):
        ExpertPlacementTable.from_env()


def _placed_plan(row=ROW):
    """The plan a placed rank plans for one fused expert tensor, from a real config."""
    config = single_process_ep_config(None)
    config.expert_placement = ExpertPlacementTable({INDEX: row}, E, 1)
    config.finalize_expert_assignment(E)
    key = f"{KEY}.experts.gate_up_proj"
    return WeightPlanner(config).build({key: "model.safetensors"}, {}, {key})[0]


def test_the_planner_asks_the_loader_for_the_tables_rows():
    plan = _placed_plan()
    assert plan.action is WeightAction.EXPERT_SHARD
    assert plan.shard_rows == ROW, "the rank would read the contiguous range instead of its placed experts"
    assert plan.shard_len == E


def test_a_per_expert_checkpoint_is_refused_under_a_placement():
    """Those keys fuse into a contiguous container, so the loader cannot take a table's rows for them."""
    config = single_process_ep_config(None)
    config.expert_placement = ExpertPlacementTable({INDEX: ROW}, E, 1)
    config.finalize_expert_assignment(E)
    key = f"{KEY}.experts.0.gate_proj.weight"
    with pytest.raises(NotImplementedError, match="one key per expert"):
        WeightPlanner(config).build({key: "model.safetensors"}, {}, {key})


def test_the_loader_hands_the_rank_its_placed_rows(tmp_path):
    key = f"{KEY}.experts.gate_up_proj"
    full = torch.arange(E * 6, dtype=torch.float32).reshape(E, 6)
    save_file({key: full}, str(tmp_path / "model.safetensors"))

    # The meta shell holds one rank's rows, so the loader checks the placed shape against it.
    model = nn.Module()
    node = model
    for part in f"{KEY}.experts".split("."):
        child = nn.Module()
        node.add_module(part, child)
        node = child
    node.gate_up_proj = nn.Parameter(torch.zeros(E, 6))
    SafetensorsWeightLoader(str(tmp_path), {key: "model.safetensors"}).load_into_model(model, [_placed_plan()])
    assert torch.equal(model.get_parameter(key), full[list(ROW)])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
