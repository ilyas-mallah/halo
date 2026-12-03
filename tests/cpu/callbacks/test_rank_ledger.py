#!/usr/bin/env python
"""W30: the eight rank arrival ledger records spans on events with no host read inside a step, gathers a step two steps
later, and reports each layer's spread and laggard."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from halo.callbacks import rank_ledger
from halo.callbacks.arm_schedule import ArmSchedule, arm_callbacks
from halo.callbacks.rank_ledger import SPANS, SpanLedger, summarize


class _Clock:
    now = 0.0
    step = -1
    reads: list[tuple[int, int]] = []  # (step the read happens in, step of the event read)


class _Event:
    def __init__(self, enable_timing=False):
        self.at = self.step = None

    def record(self):
        self.at, self.step = _Clock.now, _Clock.step

    def synchronize(self):
        _Clock.reads.append((_Clock.step, self.step))

    def elapsed_time(self, other):
        return other.at - self.at


@pytest.fixture
def clock(monkeypatch):
    _Clock.now, _Clock.step, _Clock.reads = 0.0, -1, []
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    return _Clock


def _layers(monkeypatch, count: int):
    layers = [SimpleNamespace(_perf=None) for _ in range(count)]
    monkeypatch.setattr(
        rank_ledger, "named_ep_layers", lambda model: [(f"l{i}", layer) for i, layer in enumerate(layers)]
    )
    return layers


def _run_step(ledger, layers, clock, step: int, lengths: dict[tuple[int, str], float]):
    clock.step = step
    ledger.on_step_begin(None, None, None, model=object())
    for (layer, label), ms in lengths.items():
        with layers[layer]._perf(label):
            clock.now += ms


def test_the_ledger_is_off_unless_asked_for(monkeypatch):
    monkeypatch.delenv(rank_ledger.LEDGER_ENV, raising=False)
    monkeypatch.delenv("HALO_ARM_SCHEDULE", raising=False)
    assert arm_callbacks() == []
    monkeypatch.setenv(rank_ledger.LEDGER_ENV, "1")
    assert [type(cb) for cb in arm_callbacks()] == [SpanLedger]
    monkeypatch.setenv("HALO_ARM_SCHEDULE", "2:3:off")
    assert [type(cb) for cb in arm_callbacks()] == [ArmSchedule, SpanLedger]


def test_a_step_is_read_two_steps_later_and_never_inside_its_own_window(monkeypatch, clock):
    layers = _layers(monkeypatch, 2)
    ledger = SpanLedger()
    gathered = []
    for step in range(5):
        _run_step(ledger, layers, clock, step, {(0, "ep.dispatch"): 1.0 + step, (1, "ep.combine"): 2.0})
        gathered.append(len(ledger._gathered))
    reads_in_steps = list(clock.reads)
    ledger.on_train_end(None, None, None)

    assert gathered == [0, 0, 1, 2, 3], "step s must be gathered when step s + 2 begins"
    assert all(read_in == event_step + 2 for read_in, event_step in reads_in_steps), reads_in_steps
    assert len(ledger._gathered) == 5


def test_the_gathered_tensor_holds_each_spans_milliseconds_per_layer(monkeypatch, clock):
    layers = _layers(monkeypatch, 2)
    ledger = SpanLedger()
    _run_step(
        ledger, layers, clock, 0, {(0, "ep.dispatch"): 1.5, (0, "ep.expert_compute"): 4.0, (1, "ep.combine"): 2.5}
    )
    ledger.on_train_end(None, None, None)

    (step,) = ledger._gathered
    assert step.shape == (1, 2, len(SPANS))
    assert step[0].tolist() == [[1.5, 4.0, 0.0], [0.0, 0.0, 2.5]]


def test_a_span_entered_twice_in_a_step_sums(monkeypatch, clock):
    """A chunked layer, or a recompute, enters a span once more."""
    layers = _layers(monkeypatch, 1)
    ledger = SpanLedger()
    clock.step = 0
    ledger.on_step_begin(None, None, None, model=object())
    for ms in (1.0, 2.0):
        with layers[0]._perf("ep.dispatch"):
            clock.now += ms
    ledger.on_train_end(None, None, None)
    assert ledger._gathered[0][0, 0, 0].item() == 3.0


def test_the_report_names_the_spread_and_the_laggard(tmp_path, monkeypatch):
    # steps=3, ranks=4, layers=2, spans=(dispatch, expert, combine). Layer 0: rank 2 arrives last (shortest dispatch),
    # rank 3 is the busiest. Layer 1: rank 0 is the laggard on the combine.
    steps = torch.zeros(3, 4, 2, len(SPANS))
    steps[:, :, 0, 0] = torch.tensor([5.0, 4.0, 1.0, 3.0])
    steps[:, :, 0, 1] = torch.tensor([10.0, 11.0, 12.0, 15.0])
    steps[:, :, 1, 2] = torch.tensor([2.0, 9.0, 8.0, 7.0])
    report = summarize(steps)

    assert report["steps"] == 3 and report["ranks"] == 4
    layer0, layer1 = report["layers"]
    assert layer0["ep.dispatch"] == {"spread_ms": 4.0, "rank": 2}
    assert layer0["ep.expert_compute"] == {"spread_ms": 5.0, "rank": 3}
    assert layer1["ep.combine"] == {"spread_ms": 7.0, "rank": 0}
    assert len(report["per_step_ms"]) == 3 and report["per_step_ms"][0][2][0] == [1.0, 12.0, 0.0]
    json.dumps(report)


def test_the_report_takes_the_median_over_steps(monkeypatch):
    """One step with a cold buffer build does not set the spread."""
    steps = torch.zeros(5, 2, 1, len(SPANS))
    steps[:, 1, 0, 0] = torch.tensor([1.0, 1.0, 2.0, 2.0, 90.0])
    assert summarize(steps)["layers"][0]["ep.dispatch"]["spread_ms"] == 2.0
