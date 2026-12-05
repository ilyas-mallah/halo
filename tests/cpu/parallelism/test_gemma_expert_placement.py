"""Gemma 4 expert placement on one process: the fit, the id to slot map, the memory plan, the layer's output and
gradients under a permutation, the seam where routed ids become slots, and what a checkpoint addresses."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from halo.checkpoint.format import EP_SHARD_KEY_INFIX
from halo.checkpoint.parallel.ep import _rank_shard
from halo.distributed.expert_parallel.families.gemma4 import EPGemma4MoELayer
from halo.distributed.expert_parallel.placement import (
    CAPACITY_PERCENT,
    ENV_WARMUP,
    ExpertPlacement,
    MemoryReading,
    block_totals,
    match_blocks_to_ranks,
    place_greedily,
    place_keeping_rows,
    placement_memory_plan,
    placement_warmup_steps,
)
from halo.distributed.rank_uniform_env import rank_uniform_settings
from halo.trainers.parallelism.expert_placement import ExpertPlacementMixin
from tests.common.parallelism import single_process_ep_config
from tests.cpu.parallelism.test_ep_vs_reference_equivalence_cpu import E, _experts_inputs, _gemma4_experts

GIB = 1024**3
# Reversed ids: every slot lands on the far end of the expert axis, which no contiguous run reaches.
ROW = tuple(reversed(range(E)))
_DTYPE_IDS = {torch.float64: "fp64", torch.float32: "fp32"}
# Only the order of a token's weighted sum moves under a placement; the sibling harness's band is 2e-6 in fp32.
_BAND = {torch.float64: 1e-12, torch.float32: 2e-6}


def _wrapped(dtype: torch.dtype, row: tuple[int, ...] = ROW) -> tuple[EPGemma4MoELayer, EPGemma4MoELayer]:
    """One Gemma 4 expert container wrapped twice, contiguous and placed, off the same drawn weights."""
    torch.manual_seed(0)
    experts = _gemma4_experts().to(dtype)
    for parameter in experts.parameters():
        nn.init.normal_(parameter, std=0.2)
    config = single_process_ep_config(E, experts_fsdp_managed=False)
    contiguous = EPGemma4MoELayer(copy.deepcopy(experts), config).cpu()
    placed = EPGemma4MoELayer(copy.deepcopy(experts), config).cpu()
    placed.apply_placement(ExpertPlacement(row, 1), None)
    return contiguous, placed


def _forward_and_backward(layer, args, cotangent=None):
    tokens = args[0].clone().requires_grad_(True)
    weights = args[2].clone().requires_grad_(True)
    output = layer(tokens, args[1], weights)
    if cotangent is None:
        cotangent = torch.randn(output.shape, dtype=output.dtype, generator=torch.Generator().manual_seed(5))
    output.backward(cotangent)
    return output, tokens.grad, weights.grad, cotangent


def _load(position: str):
    """Hot first experts, as the census reads Gemma's routers: a few experts carry most of a layer's rows."""
    generator = torch.Generator().manual_seed(7 if position == "a" else 8)
    return (torch.rand(128, generator=generator) ** 4 * 1000).tolist()


def test_place_greedily_is_a_permutation_and_balances_the_heavy_cluster():
    """The busiest expert goes to the lightest rank: [8,7,1,1 | 1,1,1,1] (17 against 4) becomes 11 against 10."""
    loads = [8, 7, 1, 1, 1, 1, 1, 1]
    row = place_greedily(loads, 2)
    assert row == (0, 3, 5, 7, 1, 2, 4, 6)
    assert block_totals(row, loads, 2) == [11, 10]
    assert block_totals(range(8), loads, 2) == [17, 4]


def test_place_greedily_refuses_an_expert_count_the_ranks_do_not_divide():
    with pytest.raises(ValueError, match="must divide"):
        place_greedily([1, 1, 1], 2)


@pytest.mark.parametrize("loads", [[0.0] * E, [1.0, 1.0, 1.0, 1000.0, 1.0, 1.0, 1.0, 1.0]])
def test_degenerate_loads_still_place_each_expert_once(loads):
    assert sorted(place_greedily(loads, 2)) == list(range(E))


def test_matching_blocks_keeps_each_layers_busiest_rank_and_levels_the_sum_over_layers():
    """Gemma's census: the fit alone leaves rank 0 the busiest in most layers (1.14 of the mean over 30 layers against
    1.10 contiguous); handing each layer's blocks to ranks by the load carried flattens the sum at no cost to a layer."""
    ep, layers = 8, 30
    carried, greedy_total, matched_total = [0.0] * ep, [0.0] * ep, [0.0] * ep
    for layer in range(layers):
        counts = _load("a") if layer % 2 else _load("b")
        counts = [value * (1 + 0.1 * ((layer * 7 + expert) % 5)) for expert, value in enumerate(counts)]
        row = place_greedily(counts, ep)
        matched = match_blocks_to_ranks(row, counts, carried)
        assert sorted(matched) == list(range(128))
        greedy_blocks, matched_blocks = block_totals(row, counts, ep), block_totals(matched, counts, ep)
        assert max(matched_blocks) == pytest.approx(max(greedy_blocks)), "a layer's busiest rank must not move"
        assert sorted(matched_blocks) == pytest.approx(sorted(greedy_blocks))
        greedy_total = [a + b for a, b in zip(greedy_total, greedy_blocks, strict=True)]
        matched_total = [a + b for a, b in zip(matched_total, matched_blocks, strict=True)]
    assert max(matched_total) / (sum(matched_total) / ep) < max(greedy_total) / (sum(greedy_total) / ep)
    assert max(matched_total) / (sum(matched_total) / ep) < 1.02
    assert carried == pytest.approx(matched_total)


def test_place_keeping_rows_keeps_every_expert_in_its_own_local_row():
    """Expert ``e`` lands in row ``e % per`` of some rank, one expert of each class a rank, so the stochastic rounding
    noise keyed by the local offset is the contiguous layout's."""
    loads = [float((index * 37) % 11) ** 2 for index in range(64)]
    row = place_keeping_rows(loads, 4)
    per = 16
    assert sorted(row) == list(range(64))
    assert all(row[rank * per + local] % per == local for rank in range(4) for local in range(per))
    assert all(len({row[rank * per + local] // per for rank in range(4)}) == 4 for local in range(per))


def test_place_keeping_rows_balances_the_heavy_cluster_and_is_deterministic():
    loads = [8, 7, 1, 1, 1, 1, 1, 1]
    row = place_keeping_rows(loads, 2)
    assert row == place_keeping_rows(loads, 2)
    assert max(block_totals(row, loads, 2)) < max(block_totals(range(8), loads, 2))
    assert [row[rank * 4 + local] % 4 for rank in range(2) for local in range(4)] == [0, 1, 2, 3, 0, 1, 2, 3]


def test_place_keeping_rows_matches_or_beats_the_greedy_fit_on_a_skewed_layer():
    generator = torch.Generator().manual_seed(3)
    loads = (torch.rand(128, generator=generator) ** 4 * 1000).tolist()

    def busiest(row):
        totals = block_totals(row, loads, 8)
        return max(totals) / (sum(totals) / 8)

    assert busiest(place_keeping_rows(loads, 8)) <= busiest(place_greedily(loads, 8)) * 1.1
    assert busiest(place_keeping_rows(loads, 8)) < busiest(tuple(range(128)))


def test_place_keeping_rows_refuses_an_expert_count_the_ranks_do_not_divide():
    with pytest.raises(ValueError, match="must divide"):
        place_keeping_rows([1, 1, 1], 2)


def test_matching_blocks_keeps_every_experts_local_row():
    counts = [float((index * 13) % 7 + 1) for index in range(64)]
    row = place_keeping_rows(counts, 4)
    matched = match_blocks_to_ranks(row, counts, [3.0, 0.0, 1.0, 2.0])
    assert all(matched[rank * 16 + local] % 16 == local for rank in range(4) for local in range(16))


def test_matching_blocks_is_deterministic_and_ties_go_to_the_lower_rank():
    counts = [1.0] * 16
    row = place_greedily(counts, 4)
    first, second = match_blocks_to_ranks(row, counts, [0.0] * 4), match_blocks_to_ranks(row, counts, [0.0] * 4)
    assert first == second == row


def test_expert_placement_maps_ids_to_slots_and_back():
    placement = ExpertPlacement((0, 3, 5, 7, 1, 2, 4, 6), 2)
    ids = torch.tensor([[1, 2, 4], [6, 0, 7]])
    assert placement.slot_ids(ids).tolist() == [[4, 5, 6], [7, 0, 3]]
    assert placement.local_rows(0) == (0, 3, 5, 7)
    assert placement.local_rows(4) == (1, 2, 4, 6)
    inverse = placement.inverse()
    assert inverse.slot_ids(placement.slot_ids(ids)).tolist() == ids.tolist()
    assert placement.canonical_order().tolist() == [0, 4, 5, 1, 6, 2, 7, 3]


def test_a_minus_one_id_stays_minus_one():
    """DeepEP drops an assignment routed to -1; an index read would wrap it onto the last slot."""
    placement = ExpertPlacement(ROW, 1)
    assert placement.slot_ids(torch.tensor([[-1, 0, 7]])).tolist() == [[-1, 7, 0]]


@pytest.mark.parametrize("row", [(0, 1, 2, 3, 4, 5, 6, 6), ROW + (E,)])
def test_invalid_rows_are_refused(row):
    with pytest.raises(ValueError, match="permute"):
        ExpertPlacement(row, 2)


# --- the memory plan ---------------------------------------------------------------------------------------------


def _reading(**fields) -> MemoryReading:
    """The r3 head at 8192x1 on an H200 (S1 sweep: 107.197 GiB reserved of 139.81), with the static
    state derived from the bank sizes (24 GiB), the allocator's outside share at 3.5 GiB and the move's 4 x 127 MB."""
    defaults = {
        "total": int(139.81 * GIB),
        "peak_reserved": int(107.197 * GIB),
        "external": int(3.5 * GIB),
        "static": 24 * GIB,
        "exchange": 4 * 126_877_696,
        "tokens_seen": 8192,
        "tokens_declared": 8192,
    }
    return MemoryReading(**{**defaults, **fields})


def test_the_gemma_bank_arithmetic_behind_the_exchange_term():
    """16 experts a rank, hidden 2816, expert width 704: the gate_up bank is 126,877,696 bytes in bf16."""
    assert 16 * 2816 * (2 * 704) * 2 == 126_877_696
    assert 16 * 704 * 2816 * 2 == 63_438_848


def test_the_plan_admits_the_8192x1_head_with_room_to_spare():
    ok, predicted, limit, why = placement_memory_plan(_reading(), 100.0, 100.0)
    assert ok and not why
    assert limit == int(139.81 * GIB) * CAPACITY_PERCENT // 100
    assert predicted == _reading().peak_reserved + _reading().external + _reading().exchange


def test_the_plan_prices_the_load_a_rank_gains_by_the_activations():
    """The greedy fit alone moves rank 0 from 1.00 to 1.138 of the mean total: +13.8 percent of the load proportional
    activation, 83.2 GiB here, 11.5 GiB. The matched fit stays within 3 percent."""
    flat = placement_memory_plan(_reading(), 100.0, 100.0)[1]
    greedy = placement_memory_plan(_reading(), 100.0, 113.8)[1]
    matched = placement_memory_plan(_reading(), 100.0, 102.7)[1]
    assert greedy - flat == pytest.approx(0.138 * (107.197 * GIB - 24 * GIB), rel=1e-3)
    assert matched - flat == pytest.approx(0.027 * (107.197 * GIB - 24 * GIB), rel=1e-3)
    assert placement_memory_plan(_reading(), 100.0, 90.0)[1] == flat, "a rank that sheds load predicts no saving"


def test_the_plan_refuses_where_the_warm_up_peak_is_already_near_the_card():
    ok, predicted, limit, why = placement_memory_plan(_reading(peak_reserved=int(130 * GIB)), 100.0, 100.0)
    assert not ok and predicted >= limit and "limit" in why


def test_the_plan_scales_the_activations_to_the_forward_the_run_may_carry():
    """The warm-up saw 1,024 token forwards of a run that declares 8,192: nothing the warm-up measured bounds that."""
    ok, _, _, _ = placement_memory_plan(_reading(tokens_seen=1024), 100.0, 100.0)
    assert not ok
    shorter = _reading(peak_reserved=58 * GIB, tokens_seen=4096)
    ok, predicted, _, _ = placement_memory_plan(shorter, 100.0, 100.0)
    assert ok and predicted == 58 * GIB + (58 - 24) * GIB + shorter.external + shorter.exchange
    assert placement_memory_plan(_reading(tokens_seen=16384), 100.0, 100.0)[0], "a longer warm-up never shrinks it"


@pytest.mark.parametrize(
    "fields",
    [
        {"total": 0},
        {"peak_reserved": 0},
        {"tokens_declared": 0},
        {"tokens_seen": 0},
    ],
)
def test_the_plan_refuses_what_it_cannot_measure(fields):
    ok, _predicted, _limit, why = placement_memory_plan(_reading(**fields), 100.0, 100.0)
    assert not ok and why


@pytest.mark.parametrize("stock,placed", [(0.0, 1.0), (-1.0, 1.0), (1.0, -1.0)])
def test_the_plan_refuses_a_missing_load_record(stock, placed):
    assert not placement_memory_plan(_reading(), stock, placed)[0]


def test_the_plan_never_falls_as_any_input_grows():
    base = placement_memory_plan(_reading(), 100.0, 100.0)[1]
    for growth in (
        {"peak_reserved": int(108 * GIB)},
        {"external": int(5 * GIB)},
        {"exchange": GIB},
        {"tokens_seen": 4096},
    ):
        assert placement_memory_plan(_reading(**growth), 100.0, 100.0)[1] >= base, growth


def test_the_declared_forward_is_the_padded_row_length_times_its_rows():
    trainer = SimpleNamespace(
        args=SimpleNamespace(per_device_train_batch_size=1, pad_to_multiple_of=None, max_length=8192),
        FORWARD_ROWS_PER_EXAMPLE=1,
        declared_row_length=lambda *_: 8192,
        _ep_placement_tokens_seen=0,
    )
    assert ExpertPlacementMixin._declared_forward_tokens(trainer) == 8192
    trainer.args = SimpleNamespace(per_device_train_batch_size=3, pad_to_multiple_of=8, max_length=8191)
    trainer.FORWARD_ROWS_PER_EXAMPLE = 2
    trainer.declared_row_length = lambda *_: 8191
    assert ExpertPlacementMixin._declared_forward_tokens(trainer) == 8192 * 3 * 2
    trainer.declared_row_length = lambda *_: None
    assert ExpertPlacementMixin._declared_forward_tokens(trainer) == 0


def test_the_trainer_counts_the_largest_warm_up_forward_and_fits_after_the_window():
    fitted = []
    trainer = SimpleNamespace(
        state=SimpleNamespace(global_step=3),
        _ep_placement_fit_at=None,
        _ep_placement_tokens_seen=0,
        _ep_placement_finalized=False,
        _finish_expert_placement=lambda config, inputs: fitted.append(trainer.state.global_step),
    )
    config = SimpleNamespace(warmup_placement_steps=4)
    advance = ExpertPlacementMixin._advance_expert_placement
    for step, tokens in ((3, 1024), (4, 8192), (5, 512), (6, 8192)):
        trainer.state.global_step = step
        advance(trainer, config, {"input_ids": torch.zeros(1, tokens, dtype=torch.long)})
    assert trainer._ep_placement_fit_at == 7 and trainer._ep_placement_tokens_seen == 8192 and not fitted
    trainer.state.global_step = 7
    advance(trainer, config, {"input_ids": torch.zeros(1, 4, dtype=torch.long)})
    assert fitted == [7] and trainer._ep_placement_finalized
    assert trainer._ep_placement_tokens_seen == 8192, "the forward that decides is not a warm-up forward"


def test_inputs_with_no_token_tensor_count_nothing():
    trainer = SimpleNamespace(
        state=SimpleNamespace(global_step=0), _ep_placement_fit_at=None, _ep_placement_tokens_seen=0
    )
    ExpertPlacementMixin._advance_expert_placement(trainer, SimpleNamespace(warmup_placement_steps=2), {"x": 1})
    ExpertPlacementMixin._advance_expert_placement(trainer, SimpleNamespace(warmup_placement_steps=2), object())
    assert trainer._ep_placement_tokens_seen == 0


# --- the switch --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("raw,expected", [(None, 0), ("", 0), ("0", 0), ("4", 4), ("-3", 0), ("four", 0), (" 2 ", 2)])
def test_the_warmup_switch_reads_a_count_and_is_off_otherwise(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv(ENV_WARMUP, raising=False)
    else:
        monkeypatch.setenv(ENV_WARMUP, raw)
    assert placement_warmup_steps() == expected


def test_the_switch_is_a_rank_uniform_setting(monkeypatch):
    monkeypatch.setenv(ENV_WARMUP, "4")
    assert rank_uniform_settings()["HALO_EP_PLACEMENT_WARMUP"] == 4


def test_with_the_switch_off_a_forward_records_nothing_and_remaps_nothing():
    contiguous, _ = _wrapped(torch.float32)
    assert contiguous.ep_config.warmup_placement_steps == 0
    contiguous(*_experts_inputs(torch.float32))
    assert contiguous._placement is None and contiguous._placement_loads is None


# --- the layer under a permutation --------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", list(_DTYPE_IDS), ids=lambda d: _DTYPE_IDS[d])
def test_placed_gemma_matches_contiguous_within_the_sum_order_band(dtype):
    """Top k 3 sums three expert outputs per token and a placement reorders those summands only (one rank here, so
    only the order inside it; the cross rank grouping is the two rank test). Output, input gradient, routed weight
    gradient and every expert gradient, mapped back to ids, agree within the band; a moved expert would not."""
    contiguous, placed = _wrapped(dtype)
    args = _experts_inputs(dtype)
    expected, expected_dx, expected_dw, cotangent = _forward_and_backward(contiguous, args)
    actual, actual_dx, actual_dw, _ = _forward_and_backward(placed, args, cotangent)

    assert expected.abs().max().item() > 1e-2, "the output is ~zero, nothing was compared"

    def relative(got, want):
        return ((got - want).abs().max() / want.abs().max()).item()

    for name, got, want in (
        ("output", actual, expected),
        ("input gradient", actual_dx, expected_dx),
        ("routed weight gradient", actual_dw, expected_dw),
    ):
        assert relative(got, want) <= _BAND[dtype], name
    placed_params = dict(placed.named_parameters())
    rows = torch.tensor(ROW)
    for name, param in contiguous.expert_named_params():
        got = placed_params[name].grad
        assert got is not None and param.grad is not None, name
        assert relative(got, param.grad[rows]) <= _BAND[dtype], name
        # Anti vacuity: the permutation moved the rows, so a comparison that skips the map must disagree.
        assert relative(got, param.grad) > 1e3 * _BAND[dtype], name


def test_the_load_record_sees_routed_ids_and_dispatch_sees_slots():
    """The whole seam: the router's own ids stay with the balancing counter, DeepEP receives their slots."""
    _contiguous, placed = _wrapped(torch.float64)
    seen: dict[str, torch.Tensor] = {}

    def record_dispatch(x, topk_idx, topk_weights, *, owner):
        seen["slots"] = topk_idx.clone()
        return x, topk_idx, topk_weights, None, None

    def record_load(indices):
        seen["routed"] = indices.clone()

    placed.dispatcher.dispatch = record_dispatch
    placed._record_expert_load = record_load
    placed.dispatcher.combine = lambda output, weights, handle, *, owner: output
    placed(*_experts_inputs(torch.float64))
    assert "slots" in seen and "routed" in seen, "the forward did not reach the dispatch or the load record"
    assert not torch.equal(seen["slots"], seen["routed"]), "the placement did not move any routed id"
    assert torch.equal(torch.tensor(ROW)[seen["slots"]], seen["routed"])


def test_the_warmup_counts_the_routed_ids():
    config = single_process_ep_config(E, experts_fsdp_managed=False)
    config.warmup_placement_steps = 1
    torch.manual_seed(0)
    layer = EPGemma4MoELayer(_gemma4_experts().to(torch.float32), config).cpu()
    args = _experts_inputs(torch.float32)
    layer(*args)
    assert layer._placement is None, "the warm-up keeps the contiguous layout until the fit"
    expected = torch.bincount(args[1].flatten(), minlength=E).float()
    assert torch.equal(layer._placement_loads, expected)
    layer(*args)
    assert torch.equal(layer._placement_loads, 2 * expected)


def test_a_forward_without_grad_is_not_counted():
    config = single_process_ep_config(E, experts_fsdp_managed=False)
    config.warmup_placement_steps = 1
    layer = EPGemma4MoELayer(_gemma4_experts().to(torch.float32), config).cpu()
    with torch.no_grad():
        layer(*_experts_inputs(torch.float32))
    assert layer._placement_loads is None


def test_a_layer_with_unplaceable_rows_names_why():
    _, placed = _wrapped(torch.float32)
    placed._placement = None
    _tensors, _schema, blocker = placed.expert_rows_to_move(None)
    assert blocker == ""
    placed.gate_up_proj.grad = torch.zeros_like(placed.gate_up_proj)
    assert "holds a gradient" in placed.expert_rows_to_move(None)[2]
    placed.gate_up_proj.grad = None
    placed.expert_tp_size = 2
    assert "tensor parallel" in placed.expert_rows_to_move(None)[2]


# --- what a checkpoint addresses ------------------------------------------------------------------------------------


def test_every_export_writes_experts_in_id_order_whatever_the_layout():
    """One process holds every expert, so the gather, the sharded save and the canonical shard must all hand back the
    contiguous tensors, by the slot map, not by the order the rows now sit in."""
    contiguous, placed = _wrapped(torch.float32)
    rows = torch.tensor(ROW)
    for name, param in contiguous.expert_named_params():
        assert not torch.equal(placed.get_parameter(name), param), "the placement must have moved the rows"
        assert torch.equal(placed.get_parameter(name), param[rows])
        torch.testing.assert_close(placed.canonical_expert_shard(placed.get_parameter(name).detach()), param.detach())

    expected = contiguous.gather_layer_state_dict("moe")
    saved = placed.gather_layer_state_dict("moe")
    assert saved.keys() == expected.keys()
    for key in expected:
        torch.testing.assert_close(saved[key], expected[key], rtol=0, atol=0, msg=key)

    shard = _rank_shard(nn.ModuleDict({"moe": placed}), [("moe", placed)], 0, keep_live_dtype=True)
    for name, param in contiguous.expert_named_params():
        torch.testing.assert_close(shard[f"moe.{name}{EP_SHARD_KEY_INFIX}0"], param.detach(), rtol=0, atol=0)


def test_an_unplaced_layer_exports_exactly_what_it_held():
    contiguous, _ = _wrapped(torch.float32)
    for _name, param in contiguous.expert_named_params():
        assert contiguous.canonical_expert_shard(param.detach()) is not None
        assert torch.equal(contiguous.canonical_expert_shard(param.detach()), param.detach())
    shard = _rank_shard(nn.ModuleDict({"moe": contiguous}), [("moe", contiguous)], 0, keep_live_dtype=True)
    for name, param in contiguous.expert_named_params():
        assert torch.equal(shard[f"moe.{name}{EP_SHARD_KEY_INFIX}0"], param.detach())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
