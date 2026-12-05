"""The LPT placement fit: table validity, balance against the greedy fit, determinism and the carried rank load."""

from __future__ import annotations

import itertools
import random
import statistics
from types import SimpleNamespace

import pytest
import torch

from halo.distributed.expert_parallel import placement as placement_module
from halo.distributed.expert_parallel.moe_layer import layer as layer_module
from halo.distributed.expert_parallel.placement import (
    ENV_FIT,
    place_greedily,
    place_lpt,
    placement_fit,
    placement_memory_plan,
    rank_loads,
)

E, EP, LAYERS = 32, 8, 24
GIB = 1024**3
# The head's 4096x5 H200 (139.81 GiB by torch) and the gate's external plus exchange terms.
CARD = 150_123_512_860
EXTERNAL_AND_EXCHANGE = 4_059_000_000


def _skew(rng: random.Random, sigma: float, experts: int = E) -> list[float]:
    """One layer's per expert loads, lognormal, scaled to one mean. sigma 0.8 reads the trace job's contiguous
    busiest over mean (1.76 against the measured 1.771) and its greedy table (1.36 against 1.342)."""
    loads = [rng.lognormvariate(0, sigma) for _ in range(experts)]
    return [x * experts / sum(loads) for x in loads]


def _busiest_over_mean(row, loads, ep_size=EP) -> float:
    per_rank = rank_loads(row, loads, ep_size)
    return max(per_rank) / (sum(per_rank) / ep_size)


@pytest.mark.parametrize("ep_size", [1, 2, 4, 8, 16, 32])
def test_lpt_table_is_a_permutation_of_equal_rank_blocks(ep_size):
    rng = random.Random(ep_size)
    for _ in range(50):
        row = place_lpt(_skew(rng, 1.0), ep_size, [rng.random() for _ in range(ep_size)])
        assert sorted(row) == list(range(E))
        per = E // ep_size
        for rank in range(ep_size):
            block = row[rank * per : (rank + 1) * per]
            assert list(block) == sorted(block), "a rank keeps its experts in id order inside its slots"


def test_lpt_handles_ties_zeros_and_a_dead_layer():
    for loads in ([0.0] * E, [1.0] * E, [0.0] * 31 + [5.0], [float(e % 3) for e in range(E)]):
        assert sorted(place_lpt(loads, EP)) == list(range(E))


def test_lpt_rejects_a_bad_expert_count_and_a_bad_carry():
    with pytest.raises(ValueError, match="divide"):
        place_lpt([1.0] * 30, EP)
    with pytest.raises(ValueError, match="one value per rank"):
        place_lpt([1.0] * E, EP, [0.0] * (EP - 1))


def test_lpt_is_deterministic_for_the_same_counts():
    rng = random.Random(3)
    loads = [float(round(1000 * x)) for x in _skew(rng, 0.8)]
    carried = [float(i % 3) for i in range(EP)]
    first = place_lpt(loads, EP, carried)
    assert all(place_lpt(list(loads), EP, list(carried)) == first for _ in range(5))
    assert place_lpt(tuple(loads), EP, tuple(carried)) == first, "list and tuple input give one table"
    assert place_lpt(loads, EP, None) == place_lpt(loads, EP, [0.0] * EP)


def test_lpt_busiest_over_mean_is_never_worse_than_greedy_on_1000_random_skews():
    rng = random.Random(11)
    worse = []
    for trial in range(1000):
        loads = _skew(rng, rng.choice([0.3, 0.6, 0.8, 1.0, 1.3]))
        lpt = _busiest_over_mean(place_lpt(loads, EP), loads)
        greedy = _busiest_over_mean(place_greedily(loads, EP), loads)
        if lpt > greedy + 1e-9:
            worse.append((trial, lpt, greedy))
    assert not worse, f"{len(worse)} of 1000 skews read worse than greedy, first {worse[0]}"


def test_lpt_beats_greedy_on_the_measured_skew():
    """Fit and score on one layer's counts, 24 layers, 50 trials at the sigma that reads the trace job."""
    rng = random.Random(5)
    lpt_scores, greedy_scores = [], []
    for _ in range(50):
        carried, lpt_layers, greedy_layers = [0.0] * EP, [], []
        for _ in range(LAYERS):
            loads = _skew(rng, 0.8)
            row = place_lpt(loads, EP, carried)
            carried = [a + b for a, b in zip(carried, rank_loads(row, loads, EP), strict=True)]
            lpt_layers.append(_busiest_over_mean(row, loads))
            greedy_layers.append(_busiest_over_mean(place_greedily(loads, EP), loads))
        lpt_scores.append(statistics.mean(lpt_layers))
        greedy_scores.append(statistics.mean(greedy_layers))
    assert statistics.mean(lpt_scores) < statistics.mean(greedy_scores) - 0.08
    assert all(a < b for a, b in zip(lpt_scores, greedy_scores, strict=True)), (
        "every trial improves, not only the mean"
    )


def test_carried_load_levels_the_rank_totals_over_the_layers():
    """The greedy table hands rank 0 the hottest expert of every layer. Carried through the layers LPT does not."""
    rng = random.Random(9)
    layers = [_skew(rng, 0.8) for _ in range(LAYERS)]
    carried, lpt_total, greedy_total = [0.0] * EP, [0.0] * EP, [0.0] * EP
    for loads in layers:
        row = place_lpt(loads, EP, carried)
        mine = rank_loads(row, loads, EP)
        carried = [a + b for a, b in zip(carried, mine, strict=True)]
        lpt_total = [a + b for a, b in zip(lpt_total, mine, strict=True)]
        greedy_total = [
            a + b for a, b in zip(greedy_total, rank_loads(place_greedily(loads, EP), loads, EP), strict=True)
        ]
    mean = LAYERS * E / EP
    assert max(greedy_total) / mean > 1.2 and greedy_total.index(max(greedy_total)) == 0
    assert max(lpt_total) / mean < 1.05 and min(lpt_total) / mean > 0.95


def test_the_heaviest_group_goes_to_the_rank_with_the_least_carried_load():
    loads = [8.0, 8.0, 8.0, 8.0] + [1.0] * 28
    hottest = place_lpt(loads, EP, [5.0, 1.0, 4.0, 3.0, 9.0, 6.0, 7.0, 8.0])
    assert {0, 1, 2, 3} & set(hottest[1 * 4 : 2 * 4]), "rank 1 carries least, so it takes a hot group"
    assert not {0, 1, 2, 3} & set(hottest[4 * 4 : 5 * 4]), "rank 4 carries most, so it takes a light group"


def test_lpt_stays_close_to_the_best_split_of_a_small_layer():
    """8 experts on 2 ranks: the busiest rank against the best of all 35 equal splits, found by brute force."""
    rng = random.Random(6)
    gaps = []
    for _ in range(300):
        loads = _skew(rng, 0.8, 8)
        halves = (sum(loads[i] for i in c) for c in itertools.combinations(range(8), 4))
        best = min(max(half, sum(loads) - half) for half in halves)
        row = place_lpt(loads, 2)
        gaps.append(max(rank_loads(row, loads, 2)) / best)
    assert max(gaps) < 1.05 and statistics.mean(gaps) < 1.01


@pytest.mark.parametrize("fit,expected", [("lpt", "lpt"), ("greedy", "greedy"), (" LPT ", "lpt")])
def test_placement_fit_env(monkeypatch, fit, expected):
    monkeypatch.setenv(ENV_FIT, fit)
    assert placement_fit() == expected


def test_placement_fit_defaults_to_greedy_and_refuses_an_unknown_name(monkeypatch):
    monkeypatch.delenv(ENV_FIT, raising=False)
    assert placement_fit() == "greedy"
    monkeypatch.setenv(ENV_FIT, "copies")
    with pytest.raises(ValueError, match=ENV_FIT):
        placement_fit()


class _FakeLayer:
    """Just what ``finalize_expert_placement`` reads from a multi rank layer, with the all-reduce stubbed out."""

    def __init__(self, loads):
        self._placement = None
        self._placement_loads = torch.tensor(loads)
        self.ep_size = EP
        self.num_experts = E
        self.ep_config = SimpleNamespace(dispatch_ep_group=object(), dp_scope_group=object())
        self.rows = None

    def parameters(self):
        return iter([torch.zeros(1)])

    def apply_placement(self, placement, optimizer):
        self.rows = tuple(placement._row.tolist())


@pytest.fixture
def stub_all_reduce(monkeypatch):
    monkeypatch.setattr(layer_module.dist, "all_reduce", lambda tensor, group=None: tensor)


def test_finalize_carries_the_rank_load_through_the_layers_in_model_order(stub_all_reduce, monkeypatch):
    rng = random.Random(2)
    counts = [[float(round(1000 * x)) for x in _skew(rng, 0.8)] for _ in range(LAYERS)]
    monkeypatch.setenv(ENV_FIT, "lpt")
    layers = [_FakeLayer(c) for c in counts]
    layer_module.finalize_expert_placement(layers, None)
    carried, expected = [0.0] * EP, []
    for c in counts:
        row = place_lpt(c, EP, carried)
        expected.append(row)
        carried = [a + b for a, b in zip(carried, rank_loads(row, c, EP), strict=True)]
    assert [layer.rows for layer in layers] == expected
    assert layers[0].rows != place_greedily(counts[0], EP) or layers[1].rows != place_greedily(counts[1], EP)


def test_finalize_with_the_greedy_fit_places_each_layer_alone(stub_all_reduce, monkeypatch):
    monkeypatch.setenv(ENV_FIT, "greedy")
    rng = random.Random(4)
    counts = [[float(round(1000 * x)) for x in _skew(rng, 0.8)] for _ in range(4)]
    layers = [_FakeLayer(c) for c in counts]
    layer_module.finalize_expert_placement(layers, None)
    assert [layer.rows for layer in layers] == [place_greedily(c, EP) for c in counts]


def test_two_ranks_that_hold_the_same_counts_build_the_same_tables(stub_all_reduce, monkeypatch):
    monkeypatch.setenv(ENV_FIT, "lpt")
    rng = random.Random(8)
    counts = [[float(round(1000 * x)) for x in _skew(rng, 0.9)] for _ in range(LAYERS)]
    first, second = [_FakeLayer(c) for c in counts], [_FakeLayer(list(c)) for c in counts]
    layer_module.finalize_expert_placement(first, None)
    layer_module.finalize_expert_placement(second, None)
    assert [layer.rows for layer in first] == [layer.rows for layer in second]


def test_the_gate_stays_where_it_was_until_a_launch_sets_the_lpt_saving():
    """The saving constant ships at 0.0: 4096x5 and 32768x1 stay refused, 8192x2 admitted, on the head's own card."""
    assert placement_module._LPT_PLACEMENT_SAVED_GIB_PER_1K_TOKENS == 0.0

    def admitted(width, rows):
        return placement_memory_plan(width, rows, CARD, 0, 0, EXTERNAL_AND_EXCHANGE, fused_head=True)[0]

    assert admitted(8192, 2) and not admitted(4096, 5) and not admitted(32768, 1)


def test_a_proposed_saving_of_0_70_gib_admits_4096x5_and_still_refuses_32768x1(monkeypatch):
    monkeypatch.setattr(placement_module, "_LPT_PLACEMENT_SAVED_GIB_PER_1K_TOKENS", 0.70)
    ok, predicted, limit = placement_memory_plan(4096, 5, CARD, 0, 0, EXTERNAL_AND_EXCHANGE, fused_head=True)
    assert ok and 5 * GIB < limit - predicted < 9 * GIB
    assert not placement_memory_plan(32768, 1, CARD, 0, 0, EXTERNAL_AND_EXCHANGE, fused_head=True)[0]


def test_the_gate_credit_env_lowers_the_head_line_and_unset_leaves_it(monkeypatch):
    from halo.distributed.expert_parallel import placement as placement_module

    total = 141 * 1024**3
    monkeypatch.delenv(placement_module.ENV_GATE_CREDIT, raising=False)
    plain = placement_module._head_reserved_bytes(8192, total, True)
    monkeypatch.setenv(placement_module.ENV_GATE_CREDIT, "0")
    assert placement_module._head_reserved_bytes(8192, total, True) == plain
    monkeypatch.setenv(placement_module.ENV_GATE_CREDIT, "0.5")
    assert plain - placement_module._head_reserved_bytes(8192, total, True) == int(0.5 * 8 * 1024**3)
