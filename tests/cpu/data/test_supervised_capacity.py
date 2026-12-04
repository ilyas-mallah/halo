#!/usr/bin/env python
"""The selection a capacity collator adds names each row's trained next-token positions, padded to one count with
untrained positions; the capacity sized from the rows is the largest count any row holds."""

import numpy as np
import pytest
import torch

from halo.data.collators.padded import DataCollatorForLanguageModelingWithVarlen
from halo.data.collators.supervised_capacity import (
    SUPERVISED_POSITIONS_KEY,
    SUPERVISED_TARGETS_KEY,
    SupervisedCapacityCollator,
    count_shifted_supervised,
    find_capacity_selection,
    resolve_supervised_capacity,
)

IGNORE = -100


def _rows(lengths: list[int], seed: int = 0) -> list[dict]:
    """Rows of the given lengths whose labels mask a random prefix and some later runs, as completion masking does."""
    generator = np.random.default_rng(seed)
    rows = []
    for length in lengths:
        ids = generator.integers(1, 50, length)
        labels = ids.copy()
        labels[: generator.integers(0, length // 2 + 1)] = IGNORE
        labels[generator.random(length) < 0.2] = IGNORE
        rows.append({"input_ids": ids.tolist(), "labels": labels.tolist()})
    return rows


def test_each_row_selects_its_trained_next_token_positions_in_order():
    labels = torch.tensor([[IGNORE, 4, IGNORE, 6, 7], [3, IGNORE, IGNORE, 8, IGNORE]])

    selection = find_capacity_selection(labels, 4)
    assert selection is not None
    positions, targets = selection

    # Row 0 trains positions 0, 2 and 3 (labels 4, 6, 7); row 1 trains position 2 (label 8).
    assert positions[0, :3].tolist() == [0, 2, 3] and targets[0, :3].tolist() == [4, 6, 7]
    assert positions[1, :1].tolist() == [2] and targets[1, :1].tolist() == [8]
    assert positions.shape == targets.shape == (2, 4)


def test_the_padding_slots_name_untrained_positions_and_score_nothing():
    labels = torch.tensor([[IGNORE, 4, IGNORE, 6, 7], [3, IGNORE, IGNORE, 8, IGNORE]])

    selection = find_capacity_selection(labels, 5)
    assert selection is not None
    positions, targets = selection

    assert targets[0, 3:].tolist() == [IGNORE, IGNORE] and targets[1, 1:].tolist() == [IGNORE] * 4
    # Every row's positions are distinct, so a gather's backward scatters each position once.
    for row in positions:
        assert row.unique().numel() == row.numel()


def test_the_last_position_of_a_row_is_never_trained():
    labels = torch.tensor([[5, 6, 7], [8, 9, 10]])
    selection = find_capacity_selection(labels, 2)
    assert selection is not None
    positions, targets = selection
    assert positions.tolist() == [[0, 1], [0, 1]]
    assert targets.tolist() == [[6, 7], [9, 10]]


def test_a_batch_the_capacity_cannot_cover_has_no_selection():
    labels = torch.tensor([[5, 6, 7, 8]])
    assert find_capacity_selection(labels, 2) is None
    assert find_capacity_selection(labels, 0) is None
    # A capacity past the row's length names positions that do not exist.
    assert find_capacity_selection(labels, 5) is None
    assert find_capacity_selection(labels, 4) is not None


def test_the_count_of_a_row_leaves_out_its_first_label():
    assert count_shifted_supervised([9, IGNORE, 4, 5]) == 2
    assert count_shifted_supervised(np.array([IGNORE, IGNORE])) == 0


def test_the_capacity_is_the_largest_row_count():
    rows = [[1, 1, 1, 1], [IGNORE, 1, 1, 1], [1, 1, IGNORE, IGNORE], [1, 1, 1, 1], [IGNORE, IGNORE, IGNORE, 2]]
    assert resolve_supervised_capacity(rows) == 3
    assert resolve_supervised_capacity(rows[2:3]) == 1
    assert resolve_supervised_capacity([]) == 0


@pytest.mark.parametrize("batch_size", [1, 2, 3])
def test_a_collated_batch_selects_what_its_own_labels_train(batch_size):
    rows = _rows([12, 9, 15, 12, 7, 14, 11], seed=3)
    capacity = resolve_supervised_capacity(row["labels"] for row in rows)
    collator = SupervisedCapacityCollator(DataCollatorForLanguageModelingWithVarlen(pad_token_id=0), capacity)

    for start in range(0, len(rows), batch_size):
        batch = collator(rows[start : start + batch_size])
        labels = batch["labels"]
        if SUPERVISED_POSITIONS_KEY not in batch:
            # A short batch holds no position count the capacity could name.
            assert capacity > labels.shape[1]
            assert SUPERVISED_TARGETS_KEY not in batch
            continue
        positions, targets = batch[SUPERVISED_POSITIONS_KEY], batch[SUPERVISED_TARGETS_KEY]
        assert positions.shape == targets.shape == (labels.shape[0], capacity)
        shifted = torch.nn.functional.pad(labels, (0, 1), value=IGNORE)[..., 1:]
        # The kept slots are exactly the batch's trained targets, so no trained row is left out.
        assert int((targets != IGNORE).sum()) == int((shifted != IGNORE).sum())
        torch.testing.assert_close(targets, shifted.gather(1, positions), rtol=0, atol=0)


def test_the_collator_adds_no_selection_to_a_batch_past_its_capacity():
    rows = _rows([10, 10], seed=1)
    collator = SupervisedCapacityCollator(DataCollatorForLanguageModelingWithVarlen(pad_token_id=0), 1)
    batch = collator(rows)
    assert SUPERVISED_POSITIONS_KEY not in batch and SUPERVISED_TARGETS_KEY not in batch
    assert batch["labels"].shape == (2, 10)


def test_the_collator_leaves_a_batch_without_labels_alone():
    collator = SupervisedCapacityCollator(lambda examples: {"input_ids": torch.zeros(2, 3, dtype=torch.long)}, 2)
    assert set(collator([{}, {}])) == {"input_ids"}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
