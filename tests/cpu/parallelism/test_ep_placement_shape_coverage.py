"""GPT OSS expert placement admission: the memory plan over every width, row count and card, as a line in the tokens
a rank trains rather than a lookup of the judged shapes, and through the real trainer boundary on two Gloo ranks,
where an admitted point moves the expert rows and a refused one keeps the stock path output for output.
"""

from __future__ import annotations

import copy
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch.multiprocessing.spawn import spawn

from halo.distributed.expert_parallel import placement
from halo.distributed.expert_parallel.placement import (
    _FUSED_HEAD_GIB_SAVED_PER_1K_TOKENS,
    _HEAD_FIXED_GIB,
    _HEAD_GIB_PER_1K_TOKENS,
    _RESERVE_SHARE_PERCENT,
    placement_memory_plan,
)
from tests.cpu.parallelism import test_ep_expert_placement_training as training

GIB = 1024**3
CARD = 143771 * 1024**2  # the 8x H200 node's reported total, 140.40 GiB; the limit is 133.38 GiB
# The judged sequence lengths, the batch range of the kit (1 to 12) and the two cards of the row.
_WIDTHS = (1, 7, 512, 1000, 1024, 1537, 2048, 2880, 3000, 4096, 5120, 6144, 8192, 16384, 32768, 49152, 65535, 65536)
_ROWS = range(1, 13)
_CARDS = (141, 268)
# The row's ten judged points and the verdict each one keeps: admitted up to 16,384 tokens a rank, refused above it.
# These are the decisions the shape table gave, so the line changes no verdict on the judged row.
_JUDGED = (
    (1024, 1, True),
    (1024, 16, True),
    (2048, 1, True),
    (2048, 8, True),
    (4096, 1, True),
    (4096, 5, False),
    (8192, 1, True),
    (8192, 2, True),
    (16384, 1, True),
    (32768, 1, False),
)


def _plan(width, rows, card_gib, peak_reserved=0, external=0, exchange=0, fused_head=False):
    return placement_memory_plan(width, rows, card_gib * GIB, peak_reserved, external, exchange, fused_head=fused_head)


@pytest.mark.parametrize("card_gib", _CARDS)
@pytest.mark.parametrize("rows", _ROWS)
@pytest.mark.parametrize("width", _WIDTHS)
def test_the_plan_over_the_judged_grid(width, rows, card_gib):
    """No exception at any point; the limit is 95 percent of the card; and a verdict follows its own prediction."""
    ok, predicted, limit = _plan(width, rows, card_gib, GIB, GIB)
    assert limit == card_gib * GIB * 95 // 100
    assert ok is (predicted < limit)


@pytest.mark.parametrize(("width", "rows", "admitted"), _JUDGED)
def test_the_judged_points_keep_their_verdicts(width, rows, admitted):
    """Every judged point admits or refuses as the measured shape table had it, on the row's own 8x H200 card: the
    eight points at or under 16,384 tokens a rank admit, 4096x5 at 20,480 and 32768x1 at 32,768 refuse."""
    assert placement_memory_plan(width, rows, CARD, 0, 0, 0)[0] is admitted, (width, rows)


@pytest.mark.parametrize("card_gib", _CARDS)
def test_every_shape_at_the_same_tokens_gets_the_same_plan(card_gib):
    """The plan is a function of the tokens a rank trains and the card, never of the shape that holds them: shapes at
    one token count get one prediction and one verdict, neighbours the table never listed included. A plan that named
    a judged shape, or looked its reserved peak up by width and rows, splits one of these groups."""
    groups = {
        4608: ((1536, 3), (2304, 2), (4608, 1)),
        12288: ((1536, 8), (2048, 6), (4096, 3), (12288, 1)),
        16384: ((1024, 16), (2048, 8), (8192, 2), (16384, 1)),
        20480: ((4096, 5), (5120, 4), (10240, 2), (2048, 10)),
        32768: ((16384, 2), (8192, 4), (32768, 1)),
    }
    for tokens, shapes in groups.items():
        plans = {_plan(width, rows, card_gib) for width, rows in shapes}
        assert len(plans) == 1, (tokens, shapes, plans)


def test_the_h200_card_admits_up_to_16384_tokens_a_rank():
    """On the row's own card one verdict covers every shape: 16,384 tokens a rank admits and 20,480 refuses,
    whatever width and row count hold them."""
    for width, rows in ((1024, 16), (2048, 8), (8192, 2), (16384, 1), (4096, 4), (5120, 3)):
        assert placement_memory_plan(width, rows, CARD, 0, 0, 0)[0], (width, rows)
    for width, rows in ((4096, 5), (5120, 4), (8192, 3), (16384, 2)):
        assert not placement_memory_plan(width, rows, CARD, 0, 0, 0)[0], (width, rows)


def test_neighbouring_shapes_the_table_never_listed():
    """Shapes no reading ever priced follow the line on the H200 card: 5120x3 at 15,360 tokens, 3000x5 at 15,000,
    1000x16 at 16,000 and 1537x10 at 15,370 admit with room, while 5120x4 at 20,480 refuses exactly as 4096x5 does,
    and 6144x3 at 18,432 refuses where 5120x3 admits."""
    for width, rows in ((5120, 3), (3000, 5), (1000, 16), (1537, 10)):
        ok, predicted, limit = placement_memory_plan(width, rows, CARD, 0, 0, 0)
        assert ok and predicted < limit, (width, rows)
    for width, rows in ((5120, 4), (6144, 3), (2880, 6), (1024, 17)):
        ok, predicted, limit = placement_memory_plan(width, rows, CARD, 0, 0, 0)
        assert not ok and predicted >= limit, (width, rows)


def test_the_line_holds_the_measured_anchors():
    """The allocated part of the line stands at the head peaks the placement run measured, and the reserved part never
    under the widest reserved reading at that token count: 23.98 allocated at 1,024 tokens a rank, 63.88 at 8,192 and
    109.86 at 16,384, against 24.0 GiB reserved at 1,024 tokens and 132.6 at 16,384 (the 2,048x8 reading, above the
    123.2 GiB one at 8,192x2). The line is the row's measurement, not a shape's."""
    share = CARD * _RESERVE_SHARE_PERCENT // 100
    for tokens, allocated in ((1024, 23.98), (8192, 63.88), (16384, 109.86)):
        modeled = (_HEAD_FIXED_GIB + _HEAD_GIB_PER_1K_TOKENS * tokens / 1024) * GIB
        assert abs(modeled / GIB - allocated) < 1.1, (tokens, modeled / GIB, allocated)
    for tokens, reserved in ((1024, 24.0), (16384, 132.6)):
        modeled = (_HEAD_FIXED_GIB + _HEAD_GIB_PER_1K_TOKENS * tokens / 1024) * GIB
        assert (modeled + share) / GIB >= reserved, (tokens, (modeled + share) / GIB, reserved)


def test_every_point_past_the_line_refuses():
    """Past the token count the line prices at the limit, about 16,500 a rank on the H200 card, every point refuses:
    a refusal scores 1.0 and keeps the contiguous layout, an OOM voids the entry."""
    for width in _WIDTHS:
        for rows in _ROWS:
            if width * rows > 16600:
                assert not placement_memory_plan(width, rows, CARD, 0, 0, 0)[0], (width, rows)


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


def test_the_line_holds_the_fit_margin_on_h200():
    """At 16,384 tokens a rank the line prices 132.8 of 140.40 GiB, just over the 132.6 GiB reserved peak measured
    there and inside the 133.38 GiB limit: the 95 percent line keeps the margin the measurement showed."""
    ok, predicted, limit = placement_memory_plan(16384, 1, CARD, 0, 0, 0)
    assert ok and 132.6 * GIB <= predicted < limit
    assert predicted / CARD < 0.95


def test_the_grid_never_prices_a_point_below_a_smaller_one():
    """Across the whole grid the prediction never falls as the point grows: no sawtooth from a table lookup."""
    seen = {}
    for width in _WIDTHS:
        for rows in _ROWS:
            _ok, predicted, _ = _plan(width, rows, 268)
            seen.setdefault(width * rows, predicted)
    ordered = sorted(seen.items())
    for index in range(1, len(ordered)):
        assert ordered[index][1] >= ordered[index - 1][1], (ordered[index - 1], ordered[index])


# Job 6b12eaf8, the head at 8192x2 on an 8x H200 node, logged ``predicted device peak=146508310118 bytes,
# limit=142604386304 bytes`` and refused. The card reads 142604386304 / 0.95 bytes there, and the memory outside the
# allocator plus the exchange the gate added were 3.78 GiB.
_JOB_TOTAL = 142604386304 * 100 // 95
_JOB_PREDICTED = 146508310118
_JOB_OUTSIDE = _JOB_PREDICTED - placement._head_reserved_bytes(16384, _JOB_TOTAL, False)


def test_the_unfused_line_reproduces_the_logged_refusal():
    """The line as it stood, with the outside memory the job's gate read, gives the job's own prediction to the byte:
    136.45 GiB against 132.81, over by 3.64 GiB at every shape holding 16,384 tokens a rank."""
    for width, rows in ((1024, 16), (2048, 8), (8192, 2), (16384, 1)):
        ok, predicted, limit = placement_memory_plan(width, rows, _JOB_TOTAL, 0, _JOB_OUTSIDE, 0)
        assert (ok, predicted, limit) == (False, _JOB_PREDICTED, 142604386304), (width, rows)


@pytest.mark.parametrize("card", (_JOB_TOTAL, CARD))
def test_the_fused_head_admits_the_16384_token_points_with_room(card):
    """With the fused head the four points holding 16,384 tokens a rank admit with over 10 GiB to the limit on the
    job's own outside memory, where the unfused line refused them; 4096x5 and 32768x1 still refuse."""
    for width, rows in ((1024, 16), (2048, 8), (8192, 2), (16384, 1)):
        ok, predicted, limit = placement_memory_plan(width, rows, card, 0, _JOB_OUTSIDE, 0, fused_head=True)
        assert ok and limit - predicted > 10 * GIB, (width, rows, (limit - predicted) / GIB)
    for width, rows in ((4096, 5), (32768, 1)):
        assert not placement_memory_plan(width, rows, card, 0, _JOB_OUTSIDE, 0, fused_head=True)[0], (width, rows)


@pytest.mark.parametrize("card", (_JOB_TOTAL, CARD))
def test_the_judged_verdicts_hold_with_the_fused_head_and_the_outside_memory(card):
    for width, rows, admitted in _JUDGED:
        ok = placement_memory_plan(width, rows, card, 0, _JOB_OUTSIDE, 0, fused_head=True)[0]
        assert ok is admitted, (width, rows)


def test_the_fused_line_stands_at_the_measured_head_peaks():
    """The fused line is never under what the submitted head measured contiguous plus placement's own cost, 11.23 GiB
    (109.82 placed against 98.59 contiguous at 8192x2): 82.18 GiB at 16,384 tokens a rank and 98.1 at 20,480, and it
    is the unfused line less the fused head's 1.0 GiB a 1,024 tokens."""
    for tokens, contiguous in ((16384, 82.18), (20480, 98.1)):
        line = placement._head_reserved_bytes(tokens, 0, True) / GIB
        assert contiguous + 11.23 <= line, (tokens, line)
        unfused = placement._head_reserved_bytes(tokens, 0, False) / GIB
        assert abs(unfused - line - _FUSED_HEAD_GIB_SAVED_PER_1K_TOKENS * tokens / 1024) < 1e-9


@pytest.mark.parametrize("card_gib", _CARDS)
def test_the_fused_head_never_prices_a_point_above_the_unfused_line(card_gib):
    for width in _WIDTHS:
        for rows in _ROWS:
            fused = _plan(width, rows, card_gib, fused_head=True)
            unfused = _plan(width, rows, card_gib)
            assert fused[1] <= unfused[1] and fused[0] >= unfused[0], (width, rows)


# (width, rows, card GiB, engaged): the fit at off block widths and odd batches, the reference point, the refused
# points of the row's own card, batch heavy and 32k points past the line on a larger one, and a point past the card.
_POINTS = (
    (1024, 1, 141, True),
    (1537, 5, 141, True),
    (5120, 3, 141, True),
    (8192, 2, 141, True),
    (4096, 5, 141, False),
    (6144, 3, 141, False),
    (4096, 5, 268, True),
    (8192, 6, 268, False),
    (32768, 2, 268, False),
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
