"""The in process arm schedule: blocks of steps under one arm each, the switches set at the block's first step, and
the medians that leave out a block's first step and the profiled ones."""

from types import SimpleNamespace

import pytest

import halo.distributed.expert_parallel.moe_layer.layer as layer_module
import halo.distributed.expert_parallel.moe_layer.wire_pipeline as wire_module
from halo.callbacks.arm_schedule import (
    ArmSchedule,
    arm_callbacks,
    parse_arm,
    parse_schedule,
    set_bank_overlap,
    summarize,
)


@pytest.fixture(autouse=True)
def restore_switches(monkeypatch):
    monkeypatch.setattr(wire_module, "WIRE_CHUNKS", 1)
    monkeypatch.setattr(layer_module, "_SHARED_OVERLAP_ENABLED", False)


class FakeOptimizer:
    def __init__(self):
        self.calls = []

    def overlap_updates(self, readers):
        self.calls.append("on")

    def stop_overlap(self):
        self.calls.append("off")


def test_the_spec_parses_into_arms():
    assert parse_schedule("5:4:off,o4,wire2+shared") == (5, 4, ["off", "o4", "wire2+shared"])
    assert parse_arm("off") == {"o4": False, "shared": False, "wire": 1}
    assert parse_arm("wire2+shared") == {"o4": False, "shared": True, "wire": 2}
    with pytest.raises(ValueError, match="unknown arm switch"):
        parse_arm("wire")


def test_each_block_sets_its_arm_and_unnamed_switches_go_off(tmp_path):
    schedule = ArmSchedule("2:3:off,wire2+shared,wire4", str(tmp_path))
    seen = []
    state = SimpleNamespace(global_step=0)
    for step in range(11):
        state.global_step = step
        schedule.on_step_begin(None, state, None)
        seen.append((schedule._arm, wire_module.WIRE_CHUNKS, layer_module._SHARED_OVERLAP_ENABLED))
        state.global_step = step + 1
        schedule.on_step_end(None, state, None)
    assert seen[:2] == [("start", 1, False)] * 2
    assert seen[2:5] == [("off", 1, False)] * 3
    assert seen[5:8] == [("wire2+shared", 2, True)] * 3
    assert seen[8:11] == [("wire4", 4, False)] * 3
    schedule.on_train_end(None, state, None)
    assert (tmp_path / "arms-rank0.json").is_file()


def test_the_medians_skip_a_block_s_first_step_and_profiled_steps():
    steps = [
        (0, "start", 99.0, False, False),
        (1, "off", 50.0, False, True),
        (2, "off", 10.0, False, False),
        (3, "off", 12.0, True, False),
        (4, "off", 14.0, False, False),
        (5, "o4", 70.0, False, True),
        (6, "o4", 8.0, False, False),
    ]
    summary = summarize(steps)
    assert summary["median_ms"] == {"off": 12.0, "o4": 8.0}
    assert summary["n"] == {"off": 2, "o4": 1}


def test_the_bank_overlap_switch_reports_an_optimizer_without_it():
    assert set_bank_overlap(None, object(), True) is False
    optimizer = FakeOptimizer()
    assert set_bank_overlap(None, optimizer, False) is True
    assert optimizer.calls == ["off"]


def test_nothing_is_added_without_the_schedule_env(monkeypatch):
    monkeypatch.delenv("HALO_ARM_SCHEDULE", raising=False)
    assert arm_callbacks() == []
    monkeypatch.setenv("HALO_ARM_SCHEDULE", "1:2:off,o4")
    assert [type(cb) for cb in arm_callbacks()] == [ArmSchedule]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
