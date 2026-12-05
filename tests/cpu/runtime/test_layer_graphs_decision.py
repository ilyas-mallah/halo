"""The shape rules of a graphed layer: which path every row count a point can bring takes, and the CPU fallback."""

from __future__ import annotations

import logging

import pytest
import torch

from halo.runtime import layer_graphs as lg

COMMON = {
    "on_cuda": True,
    "plain_arguments": True,
    "shape_known": False,
    "failed": False,
    "graphs_held": 0,
    "max_shapes": 4,
    "max_rows": 4096,
    "in_backward": False,
    "pending": False,
    "held": False,
}


def decide(**changes) -> str:
    return lg.graph_decision(**{**COMMON, **changes})


@pytest.mark.parametrize("rows", [1, 2, 3, 7, 1023, 1025, 2047, 4095, 4096])
def test_short_and_odd_rows_capture_once_then_replay(rows):
    assert decide(rows=rows) == lg.CAPTURE
    assert decide(rows=rows, shape_known=True) == lg.REPLAY


@pytest.mark.parametrize("rows", [4097, 8191, 8192, 16384, 32768, 49152])
def test_rows_past_the_token_limit_run_eagerly(rows):
    assert decide(rows=rows) == lg.EAGER_TOO_MANY_TOKENS


@pytest.mark.parametrize("known", [False, True])
def test_a_layer_with_no_rows_runs_eagerly(known):
    assert decide(rows=0, shape_known=known) == lg.EAGER_EMPTY


@pytest.mark.parametrize("sequence", [1, 3, 1000, 1024, 2048, 4096, 8192, 16384, 32768])
@pytest.mark.parametrize("batch", range(1, 13))
def test_every_batch_and_length_resolves_to_a_path_that_runs(sequence, batch):
    """The audit over the kit's lengths and batches 1 to 12: capture where the rows fit, eager otherwise, never an error."""
    rows = sequence * batch
    path = decide(rows=rows)
    assert path == (lg.CAPTURE if rows <= 4096 else lg.EAGER_TOO_MANY_TOKENS)
    assert path in {lg.CAPTURE, lg.EAGER_TOO_MANY_TOKENS}


def test_the_fifth_distinct_shape_runs_eagerly_and_a_held_one_still_replays():
    assert decide(rows=64, graphs_held=3) == lg.CAPTURE
    assert decide(rows=64, graphs_held=4) == lg.EAGER_SHAPE_BUDGET
    assert decide(rows=64, graphs_held=4, shape_known=True) == lg.REPLAY


def test_a_failed_capture_stays_eager_for_that_shape():
    assert decide(rows=64, shape_known=True, failed=True) == lg.EAGER_CAPTURE_FAILED


def test_a_first_sight_inside_a_backward_is_not_captured():
    assert decide(rows=64, in_backward=True) == lg.EAGER_IN_BACKWARD
    assert decide(rows=64, in_backward=True, shape_known=True) == lg.REPLAY


def test_a_pending_backward_or_a_held_output_turns_the_forward_eager():
    assert decide(rows=64, shape_known=True, pending=True) == lg.EAGER_BACKWARD_PENDING
    assert decide(rows=64, shape_known=True, held=True) == lg.EAGER_OUTPUT_HELD


def test_the_checks_run_in_a_fixed_order():
    assert decide(rows=0, on_cuda=False) == lg.EAGER_NOT_CUDA
    assert decide(rows=0, plain_arguments=False) == lg.EAGER_ARGUMENTS
    assert decide(rows=64, pending=True, held=True) == lg.EAGER_BACKWARD_PENDING


class _Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 4)

    def forward(self, x, scale: float = 1.0):
        return self.linear(x) * scale


def test_on_cpu_the_graphed_layer_is_the_eager_layer_and_the_reason_is_logged_once(caplog, monkeypatch):
    monkeypatch.setattr(lg, "_logged", set())
    module = _Tiny()
    x = torch.randn(3, 4)
    expected = module(x, scale=2.0)
    lg.graph_forward(module)
    with caplog.at_level(logging.WARNING, logger=lg.logger.name):
        first, second = module(x, scale=2.0), module(x, scale=2.0)
    assert torch.equal(first, expected) and torch.equal(second, expected)
    state = vars(module)["graph_replays"]
    assert state["replays"] == 0 and state["eager"] == 2 and state["reasons"][lg.EAGER_NOT_CUDA] == 2
    assert len([r for r in caplog.records if lg.EAGER_NOT_CUDA in r.getMessage()]) == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
