#!/usr/bin/env python
"""The selection of supervised positions names each row's trained next-token positions in order, padded to one count with
untrained positions."""

import pytest
import torch

from halo.data.collators.supervised_capacity import find_capacity_selection

IGNORE = -100


def test_each_row_selects_its_trained_next_token_positions_in_order():
    labels = torch.tensor([[IGNORE, 4, IGNORE, 6, 7], [3, IGNORE, IGNORE, 8, IGNORE]])

    positions, targets = find_capacity_selection(labels, 4)

    # Row 0 trains positions 0, 2 and 3 (labels 4, 6, 7); row 1 trains position 2 (label 8).
    assert positions[0, :3].tolist() == [0, 2, 3] and targets[0, :3].tolist() == [4, 6, 7]
    assert positions[1, :1].tolist() == [2] and targets[1, :1].tolist() == [8]
    assert positions.shape == targets.shape == (2, 4)


def test_the_padding_slots_name_untrained_positions_and_score_nothing():
    labels = torch.tensor([[IGNORE, 4, IGNORE, 6, 7], [3, IGNORE, IGNORE, 8, IGNORE]])

    positions, targets = find_capacity_selection(labels, 5)

    assert targets[0, 3:].tolist() == [IGNORE, IGNORE] and targets[1, 1:].tolist() == [IGNORE] * 4
    # Every row's positions are distinct, so a gather's backward scatters each position once.
    for row in positions:
        assert row.unique().numel() == row.numel()


def test_the_last_position_of_a_row_is_never_trained():
    labels = torch.tensor([[5, 6, 7], [8, 9, 10]])
    positions, targets = find_capacity_selection(labels, 2)
    assert positions.tolist() == [[0, 1], [0, 1]]
    assert targets.tolist() == [[6, 7], [9, 10]]


def test_a_batch_the_capacity_cannot_cover_has_no_selection():
    labels = torch.tensor([[5, 6, 7, 8]])
    assert find_capacity_selection(labels, 2) is None
    assert find_capacity_selection(labels, 0) is None
    # A capacity past the row's length names positions that do not exist.
    assert find_capacity_selection(labels, 5) is None
    assert find_capacity_selection(labels, 4) is not None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
