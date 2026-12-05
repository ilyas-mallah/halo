"""The step graph declines loudly and never raises at the steps a hidden point can hand it: a last micro batch of a
different row count, a token count that changes, a padded batch, a window with no supervised token (a count of 0), and
a run whose optimizer step spans micro batches. Each declines with one logged line naming its cause and the run goes
on eager."""

import logging

import pytest
import torch

from halo.trainers.loop.step_graph import EAGER_STEPS
from tests.cpu.trainers.test_step_graph import _batch, _installed, cuda  # noqa: F401  (the fixture)

LOGGER = "halo.trainers.loop.step_graph"


def _rows(batch_rows, length):
    """``batch_rows`` unpadded rows of ``length`` tokens, with the all-ones mask transformers reads back to drop."""
    ids = torch.arange(length).repeat(batch_rows, 1)
    return {"input_ids": ids, "attention_mask": torch.ones(batch_rows, length, dtype=torch.long)}


def _off_lines(caplog):
    return [record for record in caplog.records if record.message.startswith("Step graph off")]


@pytest.mark.parametrize(
    ("first", "second"),
    [((2, 100), (1, 100)), ((2, 129), (2, 3)), ((1, 1000), (1, 1)), ((3, 17), (2, 17))],
    ids=["odd_last_micro_batch", "shorter_rows", "one_token_row", "fewer_rows"],
)
def test_a_changed_layout_declines_with_one_warning_and_the_run_goes_on(cuda, caplog, first, second):  # noqa: F811
    trainer, _ = _installed(cuda)
    trainer.training_step(trainer.model, _rows(*first), torch.tensor(5.0))
    assert trainer._step_graph is not None
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=LOGGER):
        for step in range(3):
            trainer.state.global_step = EAGER_STEPS + 1 + step
            loss = trainer.training_step(trainer.model, _rows(*second), torch.tensor(5.0))
            assert torch.isfinite(loss)
    lines = _off_lines(caplog)
    assert len(lines) == 1 and lines[0].levelno == logging.WARNING and "another layout" in lines[0].message
    assert trainer._step_graph is None and not trainer._step_graph_replayed


def test_a_padded_batch_declines_at_the_capture_with_one_warning(cuda, caplog):  # noqa: F811
    trainer, _ = _installed(cuda)
    padded = _rows(2, 50)
    padded["attention_mask"][1, 30:] = 0
    with caplog.at_level(logging.INFO, logger=LOGGER):
        for step in range(3):
            trainer.state.global_step = EAGER_STEPS + step
            assert torch.isfinite(trainer.training_step(trainer.model, padded, torch.tensor(5.0)))
    lines = _off_lines(caplog)
    assert len(lines) == 1 and "padding" in lines[0].message and trainer._step_graph is None


@pytest.mark.parametrize("count", [0.0, 1.0])
def test_a_window_with_no_supervised_token_replays_or_declines_without_raising(cuda, count):  # noqa: F811
    """A count of 0 is a tensor like any other: the layout holds, the replay copies it in, and the step is finite."""
    trainer, _ = _installed(cuda)
    trainer.training_step(trainer.model, _batch(), torch.tensor(3.0))
    loss = trainer.training_step(trainer.model, _batch(), torch.tensor(count))
    assert torch.isfinite(loss) and trainer._step_graph_off is None
    assert trainer._step_graph_num_items.item() == count


def test_an_optimizer_step_over_several_micro_batches_is_off_from_the_start_with_one_line(cuda, caplog):  # noqa: F811
    trainer, _ = cuda
    trainer.args.gradient_accumulation_steps = 4
    with caplog.at_level(logging.INFO, logger=LOGGER):
        trainer._install_step_graph()
        for step in range(4):
            trainer.state.global_step = step
            trainer.training_step(trainer.model, _batch(4 + step), torch.tensor(5.0))
    lines = _off_lines(caplog)
    assert len(lines) == 1 and "4 micro-batches" in lines[0].message and trainer._step_graph is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
