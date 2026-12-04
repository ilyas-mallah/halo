"""GPT OSS expert placement admission over the shape grid a judged point reaches: the memory plan over every width,
row count and card, against the head reserved measured on the row (the plan refuses where the head OOMed and holds
every unmeasured point to the pessimistic bound of its nearest measured anchor above); and through the real trainer
boundary on two Gloo ranks, where an admitted point moves the expert rows and a refused one keeps the stock path
output for output."""

from __future__ import annotations

import copy
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch.multiprocessing.spawn import spawn

from halo.distributed.expert_parallel.placement import placement_memory_plan
from tests.cpu.parallelism import test_ep_expert_placement_training as training

GIB = 1024**3
# The judged sequence lengths, the batch range of the kit (1 to 12) and the two cards of the row.
_WIDTHS = (1, 7, 512, 1024, 1537, 2048, 4096, 8192, 16384, 32768, 49152, 65535, 65536)
_ROWS = range(1, 13)
_CARDS = (141, 268)


def _plan(width, rows, card_gib, peak_reserved=0, external=0, exchange=0):
    return placement_memory_plan(width, rows, card_gib * GIB, peak_reserved, external, exchange)


@pytest.mark.parametrize("card_gib", _CARDS)
@pytest.mark.parametrize("rows", _ROWS)
@pytest.mark.parametrize("width", _WIDTHS)
def test_the_plan_over_the_judged_grid(width, rows, card_gib):
    """No exception at any point; the limit is 95 percent of the card; and a verdict follows its own prediction."""
    ok, predicted, limit = _plan(width, rows, card_gib, GIB, GIB)
    assert limit == card_gib * GIB * 95 // 100
    assert ok is (predicted < limit)


@pytest.mark.parametrize("card_gib", _CARDS)
def test_every_point_past_the_measured_fit_refuses(card_gib):
    """The head OOMed at 20,480 tokens and nothing past the 16,384 token fit is measured, so the pessimistic
    bound refuses every point above 16,384 tokens per rank on both cards: a refusal scores 1.0, an OOM voids."""
    for width in _WIDTHS:
        for rows in _ROWS:
            if width * rows > 16384:
                ok, predicted, _ = _plan(width, rows, card_gib)
                assert not ok and predicted >= card_gib * GIB, (width, rows, card_gib)


@pytest.mark.parametrize("card_gib", _CARDS)
def test_the_measured_fit_points_admit(card_gib):
    """Every judged point at or under 16,384 tokens per rank admits at its measured bound: 24.0 GiB at 1,024
    tokens, 123.2 at the measured 8192x2 fit, and the pessimistic 132.6 above (the 2048x8 fit, 94.1 percent of the
    141 GiB card)."""
    for width, rows, held in (
        (1024, 1, 24.0),
        (1024, 16, 132.6),
        (1537, 5, 132.6),
        (2048, 1, 132.6),
        (2048, 8, 132.6),
        (4096, 1, 132.6),
        (8192, 1, 132.6),
        (8192, 2, 123.2),
        (16384, 1, 132.6),
    ):
        ok, predicted, limit = _plan(width, rows, card_gib)
        assert ok and int(held * GIB) <= predicted < limit, (width, rows, card_gib)


@pytest.mark.parametrize("card_gib", _CARDS)
def test_admission_falls_monotonically_as_the_point_grows(card_gib):
    """Across each row's ladder and each width's ladder admission is a downward closed set: more tokens per rank, a
    larger external load or a larger exchange never turns a refusal into admission, and the prediction never falls
    as the point grows."""
    for width in _WIDTHS:
        verdicts = [_plan(width, rows, card_gib)[0] for rows in _ROWS]
        assert verdicts == sorted(verdicts, reverse=True), width
    for rows in _ROWS:
        verdicts = [_plan(width, rows, card_gib)[0] for width in _WIDTHS]
        assert verdicts == sorted(verdicts, reverse=True), rows
    small = _plan(8192, 2, card_gib)
    assert _plan(8192, 2, card_gib, external=GIB, exchange=GIB)[1] == small[1] + 2 * GIB
    assert _plan(8192, 2, card_gib, external=GIB, exchange=GIB)[0] <= small[0]


def test_a_past_reserve_lifts_the_prediction_and_never_lowers_it():
    """``peak_reserved`` lifts the head bound from below only: a past peak over the limit refuses a small point."""
    fresh = _plan(1024, 1, 141)
    assert fresh[0]
    assert placement_memory_plan(1024, 1, 141 * GIB, 10 * GIB, 0, 0) == fresh
    lifted = placement_memory_plan(1024, 1, 141 * GIB, 100 * GIB, 0, 0)
    assert lifted[0] and lifted[1] == 100 * GIB
    refused = placement_memory_plan(1024, 1, 141 * GIB, 134 * GIB, 0, 0)
    assert not refused[0] and refused[1] == 134 * GIB


def test_the_measured_oom_point_refuses_on_every_card():
    """4096x5 holds 20,480 tokens, the measured OOM anchor where the head failed three of three repeats: the plan
    refuses it on both cards, and the unseen 5120x4 at the same tokens with it."""
    for card_gib in _CARDS:
        for width, rows in ((4096, 5), (5120, 4)):
            ok, predicted, _ = _plan(width, rows, card_gib)
            assert not ok and predicted >= card_gib * GIB, (width, rows, card_gib)


@pytest.mark.parametrize(("width", "rows"), ((4096, 6), (3072, 7), (8192, 3)))
def test_an_unseen_shape_past_the_measured_fit_refuses(width, rows):
    """The unseen shapes hold 21,504 to 24,576 tokens per rank, past the last measured fit: the pessimistic bound
    prices them at the measured OOM and refuses on both cards."""
    for card_gib in _CARDS:
        ok, predicted, _ = _plan(width, rows, card_gib)
        assert not ok and predicted >= card_gib * GIB, (width, rows, card_gib)


def test_the_line_holds_the_measured_fit_margin():
    """The measured fits peak at 132.6 of 141 GiB, 94.1 percent: the 95 percent line the gate refuses at sits just
    past the measurement, so the fraction is justified by the data and the fits keep their margin."""
    for width, rows, held in ((1024, 1, 24.0), (2048, 8, 132.6)):
        ok, predicted, limit = _plan(width, rows, 141)
        assert ok and int(held * GIB) <= predicted < limit, (width, rows)
        assert held / 141 < 0.95


def test_the_grid_never_prices_a_point_below_a_smaller_one():
    """Across the whole grid the prediction never falls as the point grows: no sawtooth from the table lookup."""
    seen = {}
    for width in _WIDTHS:
        for rows in _ROWS:
            _ok, predicted, _ = _plan(width, rows, 268)
            seen.setdefault(width * rows, predicted)
    ordered = sorted(seen.items())
    for index in range(1, len(ordered)):
        assert ordered[index][1] >= ordered[index - 1][1], (ordered[index - 1], ordered[index])


# (width, rows, card GiB, engaged): the fit at off block widths and odd batches, the reference point, the measured
# OOM point on both cards, a batch heavy point past the measured fit, the 32k long sequence point and a point past
# the card.
_POINTS = (
    (1024, 1, 141, True),
    (1537, 5, 141, True),
    (8192, 2, 141, True),
    (4096, 5, 141, False),
    (4096, 5, 268, False),
    (8192, 6, 268, False),
    (32768, 1, 268, False),
    (65535, 12, 268, False),
)


class _Shaped(training._Trainer):
    """The branch's trainer model with the memory plan read at one judged point."""

    def __init__(self, layer, width, rows, card_gib):
        super().__init__(layer, card_gib=card_gib)
        self._point = width, rows

    def _expert_placement_memory_plan(self, ep_config, layers):
        return placement_memory_plan(*self._point, self.card_gib * GIB, 0, 0, 0)


def _at_point(width, rows, card_gib, engaged):
    assert placement_memory_plan(width, rows, card_gib * GIB, 0, 0, 0)[0] is engaged
    block = training._block(torch.float32)
    base = training._Trainer(training._layer(copy.deepcopy(block), 0))
    gated = _Shaped(training._layer(block, training.WARMUP), width, rows, card_gib)
    fitted = None
    for step in range(training.WARMUP + 3):
        expected, dx = base.step(step, 0)
        actual, dy = gated.step(step, 0)
        if engaged and step >= training.WARMUP:
            torch.testing.assert_close(actual, expected, rtol=4e-5, atol=1e-6, msg=f"loss at step {step + 1}")
            torch.testing.assert_close(dy, dx, rtol=4e-5, atol=1e-6)
            fitted = gated.layer._placement if fitted is None else fitted
            assert fitted is not None and gated.layer._placement is fitted
            training._assert_experts_match(base, gated)
        else:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=f"loss at step {step + 1}")
            torch.testing.assert_close(dy, dx, rtol=0, atol=0)
            if step >= training.WARMUP:
                assert gated.layer._placement is None
                assert gated.layer._placement_loads is None
                assert gated.layer.ep_config.warmup_placement_steps == 0
        if step < training.WARMUP:
            assert gated.layer._placement_loads is not None
        base.update()
        gated.update()
    training._assert_experts_match(base, gated, state=True, exact=not engaged)


def _worker(rank, rendezvous, point):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", rank=rank, world_size=training.WORLD, init_method=f"file://{rendezvous}", timeout=timedelta(seconds=60)
    )
    try:
        with patch.object(training.EPGptOssMoELayer, "_grouped_mm", training._cpu_grouped_mm):
            _at_point(*point)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("point", _POINTS, ids=[f"{w}x{r}-{c}-{int(e)}" for w, r, c, e in _POINTS])
def test_the_trainer_takes_the_placed_or_the_stock_path_as_admitted(tmp_path, point):
    """Every rank agrees on the verdict; a refusal clears the gathered loads and leaves the stock path bit equal."""
    spawn(_worker, args=(tmp_path / "rendezvous", point), nprocs=training.WORLD)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
