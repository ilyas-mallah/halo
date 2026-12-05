"""The SFT step at the inputs a judge's hidden point can write from our code: token counts off every multiple of 16, a
batch of one short row, a batch of rows of unequal length, an odd last micro batch, a window whose labels are all
ignored, a batch of rows with one label each, and rows longer than ``max_length``. Each runs the real
``DistributedSFTTrainer`` on a tiny Qwen3, once on the stock decoder and once with the stack's armed levers; the stack's
step has to finish with finite numbers and a first step loss inside the reference kit's step 1 band of the stock step's.
The metrics a later step logs must never hold a NaN."""

import math

import pytest

from scripts.benchmarks.reference.judging import check_step1_loss
from tests.common.hidden_point_step import run_rows, token_row

# The token counts of the hidden point matrix, one row at batch 1.
TOKEN_ROWS = [1, 2, 3, 7, 15, 16, 17, 127, 128, 129, 1000, 1023, 2049, 4097]
STEPS = 3


def _both(rows, batch, tmp_path, **kwargs):
    stock = run_rows(rows, batch, stack=False, output_dir=str(tmp_path / "stock"), **kwargs)
    stack = run_rows(rows, batch, stack=True, output_dir=str(tmp_path / "stack"), **kwargs)
    return stock, stack


def _assert_sound(record, steps):
    assert len(record.history) == steps, record.history
    assert all(math.isfinite(value) for value in record.losses + record.grad_norms), (
        record.losses,
        record.grad_norms,
    )
    assert record.non_finite_metrics() == []


def _assert_first_step_in_the_kit_band(stock, stack):
    """The reference kit's step 1 check (``judging.check_step1_loss``): one base repeat's loss, widened by 1 percent."""
    verdict = check_step1_loss([stock.losses[0]], [stack.losses[0]])
    assert verdict["pass"], verdict["outside"]


@pytest.mark.parametrize("length", TOKEN_ROWS)
def test_a_row_of_any_token_count_steps_finite_and_matches_the_stock_first_step(length, tmp_path):
    rows = [token_row(length, seed) for seed in range(STEPS)]
    stock, stack = _both(rows, 1, tmp_path)
    for record in (stock, stack):
        _assert_sound(record, STEPS)
    assert stack.fp8_projections > 0
    if length > 1:
        _assert_first_step_in_the_kit_band(stock, stack)
    else:
        # A one token row has no target: loss and gradient are exactly zero, not NaN.
        assert stack.losses == [0.0] * STEPS and stack.grad_norms == [0.0] * STEPS


@pytest.mark.parametrize("lengths", [[3], [1, 3], [3, 17, 129], [129, 3, 3]])
def test_a_batch_of_unequal_rows_pads_and_steps_finite(lengths, tmp_path):
    """A padded batch carries an attention mask, which the step graph refuses with a reason and the step still runs."""
    rows = [token_row(length, index) for step in range(STEPS) for index, length in enumerate(lengths)]
    stock, stack = _both(rows, len(lengths), tmp_path)
    for record in (stock, stack):
        _assert_sound(record, STEPS)
    _assert_first_step_in_the_kit_band(stock, stack)


@pytest.mark.parametrize("batch", [2, 3, 16])
def test_an_odd_last_micro_batch_steps_finite_and_a_fresh_layout_does_not_raise(batch, tmp_path):
    """Rows that do not fill the last batch: its row count and so its token count are the odd ones of the run."""
    rows = [token_row(100 + index, index) for index in range(2 * batch + 1)]
    stock, stack = _both(rows, batch, tmp_path)
    for record in (stock, stack):
        _assert_sound(record, 3)
    _assert_first_step_in_the_kit_band(stock, stack)


def test_a_window_with_no_supervised_label_scores_zero_and_the_steps_after_it_are_finite(tmp_path):
    """The Gemma audit's 0 / 0: every label of the first window ignored. Loss and gradient are 0 and no logged metric of
    this or any later step is NaN or infinite; the later windows keep the stock step's numbers."""
    rows = [token_row(64, 0, labels="none"), token_row(64, 1), token_row(64, 2)]
    stock, stack = _both(rows, 1, tmp_path)
    for record in (stock, stack):
        _assert_sound(record, 3)
    # The sampler fixes which row opens the run, in both arms alike: the step holding the all ignored row scores 0.
    assert 0.0 in stack.losses and 0.0 in stack.grad_norms
    assert stack.losses.index(0.0) == stock.losses.index(0.0)
    for stock_loss, stack_loss in zip(stock.losses, stack.losses, strict=True):
        assert abs(stock_loss - stack_loss) <= 5e-3 * max(1.0, abs(stock_loss))


def test_a_run_of_windows_that_are_all_ignored_never_logs_a_nan(tmp_path):
    rows = [token_row(32, index, labels="none") for index in range(STEPS)]
    for stack in (False, True):
        record = run_rows(rows, 1, stack=stack, output_dir=str(tmp_path / str(stack)))
        _assert_sound(record, STEPS)
        assert record.losses == [0.0] * STEPS and record.grad_norms == [0.0] * STEPS


@pytest.mark.parametrize("length", [2, 3, 17, 129])
def test_a_batch_whose_rows_have_one_label_each_steps_finite(length, tmp_path):
    rows = [token_row(length, index, labels="last") for index in range(2 * STEPS)]
    stock, stack = _both(rows, 2, tmp_path)
    for record in (stock, stack):
        _assert_sound(record, STEPS)
    _assert_first_step_in_the_kit_band(stock, stack)


@pytest.mark.parametrize("length", [100, 129])
def test_rows_longer_than_max_length_step_finite(length, tmp_path):
    """The data preparation drops or cuts an over length conversation before it reaches the trainer; a row that gets
    through anyway (the helper skips the preparation) must still step."""
    rows = [token_row(length, index) for index in range(STEPS)]
    stock, stack = _both(rows, 1, tmp_path, max_length=64)
    for record in (stock, stack):
        _assert_sound(record, STEPS)
    _assert_first_step_in_the_kit_band(stock, stack)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
