#!/usr/bin/env python
"""The Arrow validity check says what the per row rejection filter would say, so the filter can be skipped."""

from types import SimpleNamespace

import pytest
from datasets import Dataset

from halo.data.pipeline.rejected_rows import has_only_valid_rows, is_valid_example
from halo.data.preprocessed import tokenization
from halo.runtime.consensus import RankConsensus

_ROWS = {
    "all valid": ([[1, 2], [3]], [[1, 1], [1]]),
    "a rejection row": ([[1, 2], [0]], [[1, 1], [0]]),
    "an empty row": ([[1, 2], []], [[1, 1], []]),
    "a late all zero mask": ([[1]] * 25_000 + [[5, 6]], [[1]] * 25_000 + [[0, 0]]),
    "a zero id with a live mask": ([[0, 0], [1]], [[1, 1], [1]]),
    "a null row": ([[1, 2], None], [[1, 1], None]),
}


@pytest.mark.parametrize("name", _ROWS)
def test_arrow_validity_matches_the_row_filter(name):
    ids, mask = _ROWS[name]
    dataset = Dataset.from_dict({"input_ids": ids, "attention_mask": mask})
    assert has_only_valid_rows(dataset) == all(is_valid_example(row) for row in dataset)


def test_arrow_validity_without_a_mask_column_and_on_a_selected_view():
    dataset = Dataset.from_dict({"input_ids": [[1], [2, 3], []]})
    assert not has_only_valid_rows(dataset)
    assert has_only_valid_rows(dataset.select([0, 1]))


def test_arrow_validity_leaves_other_column_shapes_to_the_filter():
    assert not has_only_valid_rows(Dataset.from_dict({"input_ids": ["a", "b"]}))
    assert not has_only_valid_rows(Dataset.from_dict({"input_ids": []}))


def test_an_all_valid_shard_still_asks_the_other_ranks(monkeypatch):
    """A rank's rows can all be valid where a peer's are not: the skip is a consensus, not a local answer."""
    asked, filtered = [], []

    def disagree(local_ok):
        asked.append(local_ok)
        return RankConsensus(all_ok=False, any_ok=True)

    monkeypatch.setattr(tokenization, "rank_consensus", disagree)
    monkeypatch.setattr(tokenization, "coordinated_filter", lambda data, fn, **kwargs: filtered.append(data) or data)
    valid = Dataset.from_dict({"input_ids": [[1, 2], [3]], "attention_mask": [[1, 1], [1]]})
    config = SimpleNamespace(num_proc=1, max_length=8)
    tokenization._drop_rejected_rows(valid, config, "train", stage="tokenization", cause="", context="")
    assert asked == [True]
    assert filtered == [valid]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
