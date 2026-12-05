"""The step graph at every sequence length and batch the hidden points may take: it captures where the layout is
fixed, turns off without raising where a step's layout changes after the warm-up or the eager step's peak leaves no
room, and a changing token count replays."""

import pytest
import torch

from halo.trainers.loop.step_graph import EAGER_STEPS, PEAK_SHARE
from tests.cpu.trainers.test_step_graph import _installed, cuda  # noqa: F401  (the fixture)

LENGTHS = [1, 3, 100, 1000, 2049, 3000, 5000]
BATCHES = [1, 3]


def _rows(length, batch):
    """One document per row. A batch of one carries the varlen set; a larger batch an all-ones mask."""
    batch_ids = torch.arange(length).repeat(batch, 1)
    inputs = {"input_ids": batch_ids, "attention_mask": torch.ones(batch, length, dtype=torch.long)}
    if batch == 1:
        cu = torch.tensor([0, length], dtype=torch.int32)
        inputs |= {"cu_seq_lens_q": cu, "cu_seq_lens_k": cu, "max_length_q": length, "max_length_k": length}
    return inputs


def _warm(trainer, calls, length, batch):
    trainer._install_step_graph()
    trainer.state.global_step = 0
    for _ in range(EAGER_STEPS):
        trainer.training_step(trainer.model, _rows(length, batch))
        trainer.state.global_step += 1
    calls.clear()


@pytest.mark.parametrize("batch", BATCHES)
@pytest.mark.parametrize("length", LENGTHS)
def test_a_fixed_layout_captures_once_and_replays_at_any_length(cuda, length, batch):  # noqa: F811
    trainer, calls = cuda
    _warm(trainer, calls, length, batch)
    for step in range(3):
        trainer.state.global_step = EAGER_STEPS + step
        trainer.training_step(trainer.model, _rows(length, batch), torch.tensor(float(max(length - 1, 1) * batch)))
    assert trainer._step_graph_off is None
    assert trainer._step_graph.replays == 3
    assert [call for call in calls if call == "captured"] == ["captured"]


@pytest.mark.parametrize("batch", BATCHES)
@pytest.mark.parametrize(
    ("first", "second"), [(100, 3), (3, 1000), (1000, 3000), (3000, 5000), (5000, 2049), (1, 100)]
)
def test_a_layout_that_changes_after_the_capture_runs_eager_without_raising(cuda, first, second, batch):  # noqa: F811
    trainer, calls = cuda
    _warm(trainer, calls, first, batch)
    trainer.state.global_step = EAGER_STEPS
    trainer.training_step(trainer.model, _rows(first, batch), torch.tensor(5.0))
    assert trainer._step_graph is not None
    for step in range(1, 4):
        trainer.state.global_step = EAGER_STEPS + step
        loss = trainer.training_step(trainer.model, _rows(second, batch), torch.tensor(5.0))
        assert torch.isfinite(loss)
    assert "another layout" in trainer._step_graph_off
    assert trainer._step_graph is None and not trainer._step_graph_replayed
    assert not trainer.optimizer.replaying


def test_a_changing_token_count_replays_where_it_is_a_tensor(cuda):  # noqa: F811
    trainer, _ = _installed(cuda)
    trainer.training_step(trainer.model, _rows(3000, 1), torch.tensor(2999.0))
    trainer.training_step(trainer.model, _rows(3000, 1), torch.tensor(2000.0))
    assert trainer._step_graph_off is None and trainer._step_graph_num_items.item() == 2000.0
    assert trainer._step_graph.replays == 2


def test_a_changing_token_count_that_is_a_number_turns_the_graph_off_and_does_not_replay_a_stale_count(cuda):  # noqa: F811
    trainer, _ = _installed(cuda)
    trainer.training_step(trainer.model, _rows(3000, 1), 2999)
    trainer.training_step(trainer.model, _rows(3000, 1), 2000)
    assert "another layout" in trainer._step_graph_off and trainer._step_graph is None


@pytest.mark.parametrize("length", [5000, 20000])
def test_an_eager_peak_past_the_cutoff_leaves_the_step_eager(cuda, length):  # noqa: F811
    trainer, calls = cuda
    trainer._install_step_graph()
    trainer.peak["bytes"] = int(PEAK_SHARE * 2**33) + 1
    trainer.state.global_step = 0
    for _ in range(EAGER_STEPS):
        trainer.training_step(trainer.model, _rows(length, 1))
        trainer.state.global_step += 1
    loss = trainer.training_step(trainer.model, _rows(length, 1), torch.tensor(5.0))
    assert "peaks at" in trainer._step_graph_off and trainer._step_graph is None
    assert torch.isfinite(loss)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
