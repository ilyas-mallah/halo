"""The default map worker count follows the rows the map has; a configured count and the override stand."""

import pytest
from datasets import Dataset, DatasetDict

from halo.data.pipeline import coordinated_map as cm


def _rows(count: int) -> Dataset:
    return Dataset.from_dict({"x": list(range(count))})


@pytest.fixture(autouse=True)
def _default_64(monkeypatch):
    monkeypatch.setattr(cm, "DATASET_NUM_PROC", 64)
    monkeypatch.delenv("HALO_DATASET_NUM_PROC", raising=False)


@pytest.mark.parametrize(
    ("rows", "expected"), [(400, 8), (4096, 8), (4097, 9), (16384, 32), (32768, 64), (500_000, 64)]
)
def test_default_follows_rows(rows, expected):
    assert cm.fit_default_workers(64, _rows(rows)) == expected


def test_default_never_exceeds_the_default(monkeypatch):
    monkeypatch.setattr(cm, "DATASET_NUM_PROC", 4)
    assert cm.fit_default_workers(4, _rows(500_000)) == 4


def test_a_configured_count_stands():
    assert cm.fit_default_workers(24, _rows(100)) == 24


def test_the_override_stands(monkeypatch):
    monkeypatch.setenv("HALO_DATASET_NUM_PROC", "64")
    assert cm.fit_default_workers(64, _rows(100)) == 64


def test_a_split_dict_uses_its_largest_split():
    split = DatasetDict({"train": _rows(16384), "test": _rows(8)})
    assert cm.fit_default_workers(64, split) == 32


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
