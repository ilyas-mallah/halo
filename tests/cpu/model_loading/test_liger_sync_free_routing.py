#!/usr/bin/env python
"""Which Liger cross-entropy calls take the sync-free sum: a plain ``reduction="sum"`` while a step graph has turned it
on and Liger itself would run its Triton kernel; every other call keeps Liger's own loss."""

import pytest
import torch

from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.sync_free_cross_entropy import configure_sync_free_cross_entropy


@pytest.fixture
def routes(monkeypatch):
    """CUDA-looking logits, the sync-free sum and Liger's loss recorded in place of run."""
    taken = []
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(cross_entropy, "sync_free_cross_entropy_sum", lambda logits, target: taken.append("sync_free"))

    class _Liger:
        def __init__(self, **kwargs):
            pass

        def __call__(self, logits, target):
            taken.append("liger")

    monkeypatch.setattr(cross_entropy, "LigerCrossEntropyLoss", _Liger)
    monkeypatch.setattr(cross_entropy, "_default_ce", lambda: _Liger())
    impl = {"name": "nvidia-triton"}
    monkeypatch.setattr(
        cross_entropy, "resolve_impl", lambda op, device=None: type("Impl", (), {"impl_name": impl["name"]})
    )
    configure_sync_free_cross_entropy(True)
    yield taken, impl
    configure_sync_free_cross_entropy(False)


def _call(**kwargs):
    cross_entropy.liger_cross_entropy(torch.zeros(4, 8), torch.zeros(4, dtype=torch.long), **kwargs)


def test_a_plain_sum_takes_the_sync_free_kernels(routes):
    taken, _ = routes
    _call(reduction="sum")
    assert taken == ["sync_free"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"reduction": "mean"},
        {"reduction": "none"},
        {"reduction": "sum", "weight": torch.ones(8)},
        {"reduction": "sum", "ignore_index": 0},
        {"reduction": "sum", "label_smoothing": 0.1},
    ],
    ids=["mean", "none", "weight", "ignore_index", "smoothing"],
)
def test_every_other_call_keeps_liger(routes, kwargs):
    taken, _ = routes
    _call(**kwargs)
    assert taken == ["liger"]


def test_a_sum_liger_would_not_run_on_triton_keeps_liger(routes):
    taken, impl = routes
    impl["name"] = "nvidia-cutedsl"
    _call(reduction="sum")
    assert taken == ["liger"]


def test_without_a_step_graph_every_sum_keeps_liger(routes):
    taken, _ = routes
    configure_sync_free_cross_entropy(False)
    _call(reduction="sum")
    assert taken == ["liger"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
