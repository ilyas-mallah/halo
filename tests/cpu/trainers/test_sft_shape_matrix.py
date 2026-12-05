"""The SFT step on the stack's armed levers at shapes the reference points never take: an odd or one token row, rows
that are not a multiple of 16, a batch of three, and a length that changes from step to step. Each run is a real
``DistributedSFTTrainer`` on a tiny Qwen3, once on the stock decoder and once with the fused add and norm and the
FP8 projections selected, and the stack's step has to finish with finite numbers equal to the stock step's."""

import math

import pytest
import torch

from tests.common.sft_shape_step import STEPS, run_steps

# (sequence length, batch size): the sequence lengths the hidden points may take at batch 1 and 3, a length one
# above a power of two, and the one 1024 token row of three that is a multiple of 16 in total.
SHAPES = [(length, batch) for length in (3, 100, 1000, 3000, 5000) for batch in (1, 3)] + [(1024, 3), (2049, 1)]
# The stack's bf16 step against the stock bf16 step over the same weights and rows: the fused add and norm rounds the
# residual sum once where the stock chain rounds it twice, which moves a loss in its fourth digit, a gradient norm in
# its third, and a weight by a bf16 step or two.
LOSS_TOLERANCE = 5e-3
GRAD_NORM_TOLERANCE = 5e-2
WEIGHT_TOLERANCE = 1.6e-2
# The first step starts from the same weights on the same rows, so only the fused pair's rounding separates the arms.
FIRST_STEP_TOLERANCE = 2e-3


def _assert_finite(record) -> None:
    assert len(record.losses) == STEPS
    assert all(math.isfinite(value) for value in record.losses + record.grad_norms), (record.losses, record.grad_norms)


@pytest.mark.parametrize(("length", "batch"), SHAPES, ids=lambda value: str(value))
def test_the_stack_step_matches_the_stock_step_at_every_shape(length, batch, tmp_path):
    stock = run_steps([length] * STEPS * batch, batch, stack=False, output_dir=str(tmp_path / "stock"))
    stack = run_steps([length] * STEPS * batch, batch, stack=True, output_dir=str(tmp_path / "stack"))
    _assert_finite(stock)
    _assert_finite(stack)
    assert stack.fp8_projections > 0, "the FP8 projections were selected, so the matrix runs the dispatch they decline"
    assert abs(stock.losses[0] - stack.losses[0]) <= FIRST_STEP_TOLERANCE * max(1.0, abs(stock.losses[0]))
    assert abs(stock.grad_norms[0] - stack.grad_norms[0]) <= FIRST_STEP_TOLERANCE * stock.grad_norms[0]
    for stock_loss, stack_loss in zip(stock.losses, stack.losses, strict=True):
        assert abs(stock_loss - stack_loss) <= LOSS_TOLERANCE * max(1.0, abs(stock_loss)), (stock.losses, stack.losses)
    for stock_norm, stack_norm in zip(stock.grad_norms, stack.grad_norms, strict=True):
        assert abs(stock_norm - stack_norm) <= GRAD_NORM_TOLERANCE * stock_norm, (stock.grad_norms, stack.grad_norms)
    for name, weight in stock.weights.items():
        assert torch.allclose(weight, stack.weights[name], atol=WEIGHT_TOLERANCE), name


def test_a_length_that_changes_after_the_warm_up_steps_trains_on(tmp_path):
    """The step graph captures at the third step on a card and turns off at a batch of another layout; on CPU the
    same row order has to train through every length the matrix takes, in both arms."""
    lengths = [100, 100, 3, 1000, 1, 5000, 2049, 100]
    stock = run_steps(lengths, 1, stack=False, output_dir=str(tmp_path / "stock"))
    stack = run_steps(lengths, 1, stack=True, output_dir=str(tmp_path / "stack"))
    for record in (stock, stack):
        assert len(record.losses) == len(lengths)
    finite = [math.isfinite(value) for value in stack.losses]
    assert finite == [math.isfinite(value) for value in stock.losses]
    assert stack.step_graph_off == "no CUDA device"


def test_a_one_token_row_has_nothing_to_predict_and_the_stack_agrees_with_stock(tmp_path):
    """No row of one token has a target: the stock step's loss and gradient norm are zero, and the stack's are too."""
    stock = run_steps([1] * STEPS, 1, stack=False, output_dir=str(tmp_path / "stock"))
    stack = run_steps([1] * STEPS, 1, stack=True, output_dir=str(tmp_path / "stack"))
    for record in (stock, stack):
        _assert_finite(record)
        assert record.losses == [0.0] * STEPS and record.grad_norms == [0.0] * STEPS


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
