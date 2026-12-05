"""The GPT OSS warm-up fit, ID mapping, output and gradients."""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn

from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.distributed.expert_parallel.moe_layer.layer import finalize_expert_placement
from halo.distributed.expert_parallel.placement import (
    ENV_SLOT_CACHE,
    ExpertPlacement,
    place_greedily,
    placement_memory_plan,
)
from tests.common.parallelism import single_process_ep_config
from tests.cpu.parallelism.test_ep_vs_reference_equivalence_cpu import E, _block_inputs, _gpt_oss

# Reversed ids: every slot lands on the far end of the expert axis, which no contiguous run reaches.
ROW = tuple(reversed(range(E)))
_DTYPE_IDS = {torch.float64: "fp64", torch.float32: "fp32"}
# The sibling harness's band; only the order of the weighted sum moves under a placement.
_RELATIVE_BAND = 2e-6
GIB = 1024**3


@pytest.mark.parametrize("width", [512, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 24576, 32768])
@pytest.mark.parametrize("rows", range(1, 13))
@pytest.mark.parametrize("card_gib", [80, 141, 180])
def test_placement_plan_grid(width, rows, card_gib):
    ok, predicted, limit = placement_memory_plan(width, rows, card_gib * GIB, 0, 0, GIB)
    assert limit == card_gib * GIB * 95 // 100
    assert ok == (predicted < limit)
    assert predicted > GIB


@pytest.mark.parametrize("width,rows,total", [(0, 2, 141), (512, 0, 141), (512, 1, 0), (-1, 2, 141), (512, -1, 141)])
def test_unknown_or_empty_placement_shape_refuses(width, rows, total):
    assert not placement_memory_plan(width, rows, total * GIB, 0, 0, 0)[0]


def test_placement_plan_uses_measured_reserve_and_refuses_at_limit():
    total, runtime_reserve = 141 * GIB, 120 * GIB
    ok, predicted, limit = placement_memory_plan(512, 1, total, runtime_reserve, GIB, GIB)
    assert ok and predicted == runtime_reserve + 2 * GIB
    exact = limit - predicted
    assert placement_memory_plan(512, 1, total, runtime_reserve, GIB, GIB + exact - 1)[0]
    assert not placement_memory_plan(512, 1, total, runtime_reserve, GIB, GIB + exact)[0]


def test_placement_plan_admits_reference_and_refuses_edge_on_h200():
    """The reference point keeps its margin with the exchange a launch carries, four banks of the row's expert plane
    (4 x 5,760 x 2,880 x 2 bytes, 0.12 GiB): a whole gibibyte more than that prices it over the line, and so does
    any point past 16,384 tokens a rank."""
    card = 143771 * 1024**2
    assert placement_memory_plan(8192, 2, card, 0, 0, 4 * 5760 * 2880 * 2)[0]
    assert not placement_memory_plan(8192, 2, card, 0, 0, GIB)[0]
    for width, rows in [(8192, 3), (4096, 6), (2048, 12)]:
        assert not placement_memory_plan(width, rows, card, 0, 0, GIB)[0]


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
    contiguous = EPGptOssMoELayer(copy.deepcopy(block), config).cpu()
    placed = EPGptOssMoELayer(copy.deepcopy(block), config).cpu()
    placed.apply_placement(ExpertPlacement(row, 1), None)
    return contiguous, placed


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
    assert tuple(placement._row[:4].tolist()) == (0, 3, 5, 7)
    assert tuple(placement._row[4:].tolist()) == (1, 2, 4, 6)


def test_slot_ids_copies_its_table_once_per_device(monkeypatch):
    monkeypatch.setenv(ENV_SLOT_CACHE, "1")
    placement = ExpertPlacement((0, 3, 5, 7, 1, 2, 4, 6), 2)
    ids = torch.tensor([[1, 2], [4, 6]])
    first = placement.slot_ids(ids)
    table = placement._slots_on[ids.device]
    assert placement.slot_ids(ids).tolist() == first.tolist() == [[4, 5], [6, 7]]
    assert placement._slots_on[ids.device] is table and len(placement._slots_on) == 1
    assert placement.slot_ids(torch.arange(8)).tolist() == placement._slots.tolist()


def test_slot_ids_copies_every_call_unless_the_cache_switch_is_on(monkeypatch):
    monkeypatch.delenv(ENV_SLOT_CACHE, raising=False)
    placement = ExpertPlacement((0, 3, 5, 7, 1, 2, 4, 6), 2)
    ids = torch.tensor([[1, 2], [4, 6]])
    assert placement.slot_ids(ids).tolist() == [[4, 5], [6, 7]]
    assert placement._slots_on == {}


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
    layer = EPGptOssMoELayer(_gpt_oss().to(torch.float32), config).cpu()
    args = _block_inputs(torch.float32)
    layer(*args)
    assert layer._placement is None, "a warm-up run must keep the contiguous layout until finalize"
    assert layer._placement_loads is not None, "the warm-up run did not accumulate routing loads"
    tokens = args[0].shape[0] * args[0].shape[1]
    assert layer._placement_loads.sum() == tokens * layer.top_k, "the load record missed routed tokens"


def test_finalize_leaves_an_armed_or_idle_layer_alone():
    """Finalization leaves an armed layer or a single-rank layer alone."""
    _contiguous, placed = _wrapped(torch.float64)
    finalize_expert_placement([placed], None)
    assert placed._placement is not None, "finalize dropped an armed layer's placement"

    torch.manual_seed(1)
    idle = EPGptOssMoELayer(_gpt_oss().to(torch.float32), single_process_ep_config(E)).cpu()
    finalize_expert_placement([idle], None)
    assert idle._placement is None, "finalize placed a layer with no accumulated loads"


@pytest.mark.parametrize("row", [(0, 1, 2, 3, 4, 5, 6, 6), ROW + (E,)])
def test_invalid_placement_rows_are_refused(row):
    with pytest.raises(ValueError, match="permute"):
        ExpertPlacement(row, 2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
