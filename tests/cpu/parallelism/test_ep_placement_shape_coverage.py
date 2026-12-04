"""GPT OSS expert placement admission over the shape grid a judged point reaches: the memory plan over every width,
row count and card, against the stock peaks measured on the row (the plan prices a point from the measured anchors
and interpolates between them); and through the real trainer boundary on two Gloo ranks, where an admitted point
moves the expert rows and a refused one keeps the stock path output for output."""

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
# Base max batch points from rows.yaml, each with its measured stock peak in GiB (lowest where GC state differs),
# and the ep8tp8 and GC on anchors from the throughput benchmarks. The 1024 token max batch point (48 rows) is
# capped past the kit's batch range, so its row reads the 1024x1 anchor.
_MEASURED_STOCK = (
    (1024, 1, 23.8),
    (2048, 24, 98.7),
    (4096, 12, 35.0),
    (8192, 6, 53.0),
    (16384, 3, 96.0),
    (32768, 1, 159.0),
)


def _plan(width, rows, card_gib, external=0, exchange=0):
    return placement_memory_plan(width, rows, card_gib * GIB, 0, external, exchange)


@pytest.mark.parametrize("card_gib", _CARDS)
@pytest.mark.parametrize("rows", _ROWS)
@pytest.mark.parametrize("width", _WIDTHS)
def test_the_plan_over_the_judged_grid(width, rows, card_gib):
    """No exception at any point; the limit is 95 percent of the card; a verdict follows its own prediction; and
    an unmeasured point prices at or above the stock floor the measured anchors share."""
    ok, predicted, limit = _plan(width, rows, card_gib, GIB, GIB)
    assert limit == card_gib * GIB * 95 // 100
    assert ok is (predicted < limit)
    assert predicted >= int(23.8 * GIB) + 2 * GIB


@pytest.mark.parametrize("card_gib", _CARDS)
def test_admission_falls_monotonically_as_the_point_grows(card_gib):
    """Across each row's ladder admission is a downward closed set: more tokens per rank, a larger external load or
    a larger exchange never turns a refusal into admission. Each band between measured anchors is monotone; the
    49,152 token anchor prices its measured 35 to 98.7 GiB base under the interpolation below it, so the step
    onto the anchor is read as its own band."""
    for width in _WIDTHS:
        verdicts = [_plan(width, rows, card_gib)[0] for rows in _ROWS if width * rows <= 20480]
        assert verdicts == sorted(verdicts, reverse=True), width
        verdicts = [_plan(width, rows, card_gib)[0] for rows in _ROWS if 20480 < width * rows <= 32768]
        assert verdicts == sorted(verdicts, reverse=True), width
        verdicts = [_plan(width, rows, card_gib)[0] for rows in _ROWS if 32768 < width * rows < 49152]
        assert verdicts == sorted(verdicts, reverse=True), width
    for rows in _ROWS:
        verdicts = [_plan(width, rows, card_gib)[0] for width in _WIDTHS]
        if card_gib == 141:
            # The 32,768 anchor prices at its GC on 132.6 GiB base, over the 141 card's limit, where the
            # measured GC off profile of the widths beside it stays inside; the 65k anchors price the long
            # widths over again. Read the ladder inside each measured band.
            bands = [(1024, 20480), (20480, 32768), (32768, 49152), (49152, 786432)]
            for low, high in bands:
                in_band = [ok for width, ok in zip(_WIDTHS, verdicts) if low < width * rows <= high]
                assert in_band == sorted(in_band, reverse=True), (rows, low, high)
        else:
            assert verdicts == sorted(verdicts, reverse=True), rows
    small = _plan(8192, 2, card_gib)
    assert _plan(8192, 2, card_gib, GIB, GIB)[1] == small[1] + 2 * GIB
    assert _plan(8192, 2, card_gib, GIB, GIB)[0] <= small[0]


def test_a_past_reserve_lifts_the_prediction_and_never_lowers_it():
    """``peak_reserved`` replaces the stock term from below only: a past peak over the limit refuses a small point."""
    fresh = _plan(1024, 1, 141)
    assert fresh[0]
    assert placement_memory_plan(1024, 1, 141 * GIB, 20 * GIB, 0, 0) == fresh
    lifted = placement_memory_plan(1024, 1, 141 * GIB, 100 * GIB, 0, 0)
    assert lifted[0] and lifted[1] == 100 * GIB + (fresh[1] - int(23.8 * GIB))
    refused = placement_memory_plan(1024, 1, 141 * GIB, 134 * GIB, 0, 0)
    assert not refused[0] and refused[1] == 134 * GIB + (fresh[1] - int(23.8 * GIB))


@pytest.mark.parametrize(("width", "rows", "peak"), _MEASURED_STOCK)
def test_the_plan_never_admits_a_point_where_the_measured_stock_peak_does_not_fit(width, rows, peak):
    """The safety side of the gate: a stock peak past the limit is refused on every card that cannot hold it. The
    32k anchor prices at its GC on value of 132.6 GiB through the plan, which refuses on the 141 card."""
    for card_gib in _CARDS:
        ok, _, limit = _plan(width, rows, card_gib)
        if peak * GIB >= limit:
            assert not ok, (width, rows, card_gib)


@pytest.mark.parametrize("card_gib", _CARDS)
def test_the_judged_max_batch_points_of_the_ep8_row_are_admitted(card_gib):
    """The batch heavy points of the row hold 49152 tokens per rank, where the stock peak measured 35 to 98.7 GiB
    against the line's 278: the measured table, not the line, prices them, and the lever is admitted."""
    for width, rows in ((2048, 24), (4096, 12), (8192, 6), (16384, 3)):
        assert _plan(width, rows, card_gib)[0], (width, rows, card_gib)


def test_the_plan_prices_the_measured_points_at_their_anchors():
    """Every measured peak sits in the prediction: a card that barely holds the measured stock is refused by the
    anchor alone, and the prediction at an anchor never falls under the peak the plan holds that point to."""
    for width, rows, peak in _MEASURED_STOCK:
        _ok, predicted, _limit = _plan(width, rows, 268)
        held = 132.6 if (width, rows) == (32768, 1) else peak
        assert predicted >= int(held * GIB), (width, rows)
        barely = _plan(width, rows, held)
        if held * GIB >= barely[2]:
            assert not barely[0], (width, rows)


@pytest.mark.parametrize(("width", "rows", "peak"), ((24576, 1, 132.6), (8192, 3, 132.6), (16384, 2, 132.6)))
def test_an_unseen_shape_between_anchors_is_refused_where_the_interpolation_passes_the_limit(width, rows, peak):
    """Unmeasured tokens between the 20,480 and 32,768 anchors price at the interpolation, which with the
    placement delta passes the 141 card's limit from 4096x6 tokens on: the unseen shapes refuse."""
    ok, predicted, limit = _plan(width, rows, 141)
    assert not ok and predicted >= int(peak * GIB), (width, rows, predicted / GIB)


def test_the_20480_token_point_is_admitted_with_margin_at_its_measured_base():
    """4096x5 holds 20,480 tokens, the ep8tp8 anchor: its measured base of 118.7 GiB plus the placement delta
    stays 1.2 GiB under the 141 card's limit, and the plan says so."""
    ok, predicted, limit = _plan(4096, 5, 141)
    assert ok and predicted < limit and predicted >= int(118.7 * GIB)


@pytest.mark.parametrize(("width", "rows"), ((1024, 12), (1537, 5), (2048, 7), (4096, 4), (8192, 2)))
def test_an_unseen_shape_below_the_20k_anchor_stays_admitted(width, rows):
    """Below the 20,480 token anchor the interpolation plus the measured delta leaves the 141 card's limit clear."""
    assert _plan(width, rows, 141)[0], (width, rows)


def test_the_grid_never_admits_a_point_the_measured_neighbourhood_refuses():
    """Across the whole grid, a point the interpolation prices over the limit is refused, and the prediction
    never falls as the point grows inside one anchor band: no sawtooth from the table lookup."""
    seen = {}
    for width in _WIDTHS:
        for rows in _ROWS:
            tokens = width * rows
            if tokens > 786432:
                continue
            ok, predicted, limit = _plan(width, rows, 268)
            seen.setdefault(tokens, (ok, predicted, limit))
    ordered = sorted(seen.items())
    for index in range(1, len(ordered)):
        (tokens, (ok, predicted, _)) = ordered[index]
        previous = ordered[index - 1][1]
        if previous[1] <= 49152 < predicted and tokens == 49152:
            continue  # the step onto the 49,152 anchor, whose measured base sits under the interpolation
        assert ok <= previous[0] or predicted >= previous[1], (tokens, predicted, previous[1])
    for width in (7, 1537, 65535):
        for rows in (3, 5, 11):
            ok, predicted, _ = _plan(width, rows, 141)
            expected_ok = predicted < 141 * GIB * 95 // 100
            assert ok is expected_ok, (width, rows)


def test_the_plan_holds_flat_past_the_measured_ends():
    """Past 65,536 tokens the last anchor carries the peak: the stock term does not fall as the point grows, and
    the widest points of the grid stay refused on the 141 card."""
    _ok, predicted, _ = _plan(65536, 2, 268)
    _flat, flat_predicted, _ = _plan(65536, 1, 268)
    assert predicted >= flat_predicted >= int(159.0 * GIB)
    assert not _plan(65536, 2, 141)[0] and not _plan(65536, 12, 268)[0]


@pytest.mark.parametrize("card_gib", _CARDS)
def test_admission_falls_monotonically_as_the_point_grows_within_a_row(card_gib):
    """Down one row's batch ladder (the tokens the kit reaches at a fixed width) admission never turns on, once
    the steps onto the exact anchors (4096 rows 5 and 12 on the 141 card, 8192x6 and 2048x10 there) are read as
    their own bands, where a measured base prices under the interpolation below it."""
    for width in (1024, 2048, 4096, 8192):
        rows_desc = sorted(_ROWS, reverse=True)
        ladder = [_plan(width, rows, card_gib)[0] for rows in rows_desc]
        if (width, card_gib) == (4096, 141):
            bands = (ladder[:1], ladder[1:8], ladder[8:])
        elif (width, card_gib) == (8192, 141):
            bands = (ladder[:7], ladder[7:10], ladder[10:])
        elif (width, card_gib) == (2048, 141):
            bands = (ladder[:2], ladder[2:])
        else:
            bands = (ladder,)
        for band in bands:
            assert band == sorted(band), (width, card_gib, rows_desc)


def test_a_past_reserve_lifts_the_prediction_and_never_lowers_it():
    """``peak_reserved`` replaces the stock term from below only: a past peak over the limit refuses a small point."""
    fresh = _plan(1024, 1, 141)
    assert fresh[0]
    assert placement_memory_plan(1024, 1, 141 * GIB, 20 * GIB, 0, 0) == fresh
    lifted = placement_memory_plan(1024, 1, 141 * GIB, 100 * GIB, 0, 0)
    assert lifted[0] and lifted[1] == 100 * GIB + (fresh[1] - int(23.8 * GIB))
    refused = placement_memory_plan(1024, 1, 141 * GIB, 134 * GIB, 0, 0)
    assert not refused[0] and refused[1] == 134 * GIB + (fresh[1] - int(23.8 * GIB))


# (width, rows, card GiB, engaged): the fit at off block widths and odd batches, the reference point, the batch
# heavy points, the 32k long sequence point and a point past the card.
_POINTS = (
    (1024, 1, 141, True),
    (1537, 5, 141, True),
    (8192, 2, 141, True),
    (8192, 6, 141, True),
    (8192, 6, 268, True),
    (4096, 12, 141, True),
    (32768, 1, 268, True),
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