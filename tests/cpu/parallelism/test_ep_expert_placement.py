"""Per layer expert placement for gpt-oss: the greedy fit over routing loads, the id/slot mapping each layer applies,
and that a placed layer keeps the contiguous layer's output and gradients within the sum-order band. Off unless a
table or the warm-up switch arms it."""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn

from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.distributed.expert_parallel.placement import ExpertPlacement, ExpertPlacementTable, place_greedily
from halo.distributed.expert_parallel.moe_layer.layer import finalize_expert_placement
from tests.common.parallelism import single_process_ep_config
from tests.cpu.parallelism.test_ep_vs_reference_equivalence_cpu import E, _gpt_oss, _block_inputs

# The block's module path as the EP patch hands it to a layer. The table keys its rows by this path.
KEY = "model.layers.0.mixer"
# Reversed ids: every slot lands on the far end of the expert axis, which no contiguous run reaches.
ROW = tuple(reversed(range(E)))
_DTYPE_IDS = {torch.float64: "fp64", torch.float32: "fp32"}
# The sibling harness's band; only the order of the weighted sum moves under a placement.
_RELATIVE_BAND = 2e-6


def _wrapped(dtype: torch.dtype, row: tuple[int, ...] = ROW) -> tuple[EPGptOssMoELayer, EPGptOssMoELayer]:
    """One gpt-oss block wrapped twice, contiguous and placed, off the same drawn weights."""
    torch.manual_seed(0)
    block = _gpt_oss().to(dtype)
    for parameter in block.parameters():
        nn.init.normal_(parameter, std=0.2)
    for _name, buffer in block.named_buffers():
        if buffer.is_floating_point():
            nn.init.normal_(buffer, std=0.3)
    config = single_process_ep_config(E)
    placed_config = single_process_ep_config(E)
    placed_config.expert_placement = ExpertPlacementTable({KEY: row}, E, 1)
    return (
        EPGptOssMoELayer(copy.deepcopy(block), config, layer_key=KEY).cpu(),
        EPGptOssMoELayer(copy.deepcopy(block), placed_config, layer_key=KEY).cpu(),
    )


def _forward_and_backward(layer, args, cotangent=None):
    """The primary output, the input gradient, and the layer left holding its own parameter gradients."""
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


def test_place_greedily_is_a_permutation_and_balances_the_heavy_cluster():
    """The round-robin fit from ``rank_loads.deal``: busiest expert to the lightest rank, which turns the contiguous
    split's [8,7,1,1 | 1,1,1,1] (17 vs 4) into [8,1,1,1 | 7,1,1,1] (11 vs 10) for 8 experts on 2 ranks."""
    loads = [8, 7, 1, 1, 1, 1, 1, 1]
    row = place_greedily(loads, 2)
    assert sorted(row) == list(range(8)), "the fit must be a permutation of every expert"
    assert row == (0, 3, 5, 7, 1, 2, 4, 6), "the fit does not match the round-robin reference"
    contiguous = [sum(loads[:4]), sum(loads[4:])]
    assert max(contiguous) / (sum(contiguous) / 2) > 11 / 10.5, "the fixture no longer shows the imbalance"


def test_place_greedily_refuses_an_expert_count_the_width_does_not_divide():
    with pytest.raises(ValueError, match="must divide"):
        place_greedily([1, 1, 1], 2)


def test_expert_placement_maps_slots_to_ids_and_back():
    placement = ExpertPlacement((0, 3, 5, 7, 1, 2, 4, 6), 2)
    assert placement.slot_ids(torch.tensor([1, 2, 4, 6])).tolist() == [4, 5, 6, 7]
    assert placement.local_rows(0) == (0, 3, 5, 7)
    assert placement.local_rows(4) == (1, 2, 4, 6)


@pytest.mark.parametrize("dtype", list(_DTYPE_IDS), ids=lambda d: _DTYPE_IDS[d])
def test_placed_gptoss_matches_contiguous_within_the_sum_order_band(dtype):
    """Top_k 3 sums three per-expert outputs, and the placement only reorders those summands, so the band covers
    association alone; a moved expert leaves it by orders of magnitude."""
    contiguous, placed = _wrapped(dtype)
    args = _block_inputs(dtype)
    expected, expected_tokens, cotangent = _forward_and_backward(contiguous, args)
    actual, actual_tokens, _ = _forward_and_backward(placed, args, cotangent)

    assert expected.abs().max().item() > 1e-2
    band = _RELATIVE_BAND * expected.abs().max().item()
    assert torch.allclose(actual, expected, rtol=0, atol=band), (
        f"output differs by {(actual - expected).abs().max().item():.3e} (band {band:.3e})"
    )
    assert torch.allclose(actual_tokens, expected_tokens, rtol=0, atol=band)
    _compare_gradients(contiguous, placed, torch.tensor(ROW), tolerance=lambda reference: 2 * band)


def test_the_load_record_sees_routed_ids_and_dispatch_sees_slots():
    """The whole seam: the router's own ids stay with the balancing counter, and DeepEP receives their slots."""
    _contiguous, placed = _wrapped(torch.float64)
    seen: dict[str, torch.Tensor] = {}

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


def test_warmup_accumulates_the_routed_id_counts():
    """The runtime path needs no trace: each layer bincounts the ids its own router dispatched during warm-up."""
    config = single_process_ep_config(E)
    config.warmup_placement_steps = 1
    torch.manual_seed(0)
    layer = EPGptOssMoELayer(_gpt_oss().to(torch.float32), config, layer_key=KEY).cpu()
    args = _block_inputs(torch.float32)
    layer(*args)
    assert layer._placement is None, "a warm-up run must keep the contiguous layout until finalize"
    assert layer._placement_loads is not None, "the warm-up run did not accumulate routing loads"
    tokens = args[0].shape[0] * args[0].shape[1]
    assert layer._placement_loads.sum() == tokens * layer.top_k, "the load record missed routed tokens"


def test_finalize_leaves_an_armed_or_idle_layer_alone():
    """Safe to call unconditionally: a static table's layer, an unarmed layer, and a single-rank layer are no-ops."""
    _contiguous, placed = _wrapped(torch.float64)
    finalize_expert_placement([placed])
    assert placed._placement is not None, "finalize dropped an armed layer's placement"

    torch.manual_seed(1)
    idle = EPGptOssMoELayer(_gpt_oss().to(torch.float32), single_process_ep_config(E), layer_key=KEY).cpu()
    finalize_expert_placement([idle])
    assert idle._placement is None, "finalize placed a layer with no accumulated loads"


def test_a_row_that_is_not_a_permutation_is_refused():
    with pytest.raises(ValueError, match="not a permutation"):
        ExpertPlacementTable({KEY: (0, 1, 2, 3, 4, 5, 6, 6)}, E, 1)
    with pytest.raises(ValueError, match="not a permutation"):
        ExpertPlacementTable({KEY: ROW + (E,)}, E, 1)


def test_a_block_the_table_omits_raises_unless_the_table_allows_it():
    table = ExpertPlacementTable({KEY: ROW}, E, 1)
    with pytest.raises(ValueError, match="no row for MoE block"):
        table.resolve("model.layers.9.mixer")
    allowed = ExpertPlacementTable({KEY: ROW}, E, 1, unlisted_contiguous=True)
    assert allowed.resolve("model.layers.9.mixer") is None
