"""The in process arm schedule: blocks of steps under one arm each, the switches set at the block's first step, and
the medians that leave out a block's first step and the profiled ones."""

import json
import os
from types import SimpleNamespace

import pytest
import torch

import halo.distributed.expert_parallel.moe_layer.layer as layer_module
import halo.distributed.expert_parallel.moe_layer.wire_pipeline as wire_module
from halo.callbacks.arm_schedule import (
    ArmSchedule,
    apply_arm,
    arm_callbacks,
    parse_arm,
    parse_schedule,
    set_bank_overlap,
    summarize,
)
from halo.callbacks.torch_profiler import TorchProfilerCallback
from halo.distributed.expert_parallel.deepep import backends as backends_module
from halo.optimizers import adamw_bf16


@pytest.fixture(autouse=True)
def restore_switches(monkeypatch):
    monkeypatch.setattr(wire_module, "WIRE_CHUNKS", 1)
    monkeypatch.setattr(layer_module, "_SHARED_OVERLAP_ENABLED", False)
    monkeypatch.setattr(backends_module, "PAD_ONCE", True)
    monkeypatch.setattr(adamw_bf16, "MULTI_TENSOR_LAUNCH", True)
    monkeypatch.delenv("HALO_FUSED_EXPERT_DIVIDE", raising=False)


class FakeOptimizer:
    def __init__(self):
        self.calls = []

    def overlap_updates(self, readers):
        self.calls.append("on")

    def stop_overlap(self):
        self.calls.append("off")


def test_the_spec_parses_into_arms():
    assert parse_schedule("5:4:off,o4,wire2+shared") == (5, 4, ["off", "o4", "wire2+shared"])
    off = {"o4": False, "o7": False, "shared": False, "nopad": False, "nomulti": False, "wire": 1}
    assert parse_arm("off") == off
    assert parse_arm("wire2+shared") == {**off, "shared": True, "wire": 2}
    assert parse_arm("o7") == {**off, "o7": True}
    assert parse_arm("nopad+nomulti") == {**off, "nopad": True, "nomulti": True}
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


def test_the_nopad_arm_turns_pad_once_off_and_the_next_arm_back_on():
    apply_arm(parse_arm("nopad+wire2"))
    assert backends_module.PAD_ONCE is False and wire_module.WIRE_CHUNKS == 2
    apply_arm(parse_arm("off"))
    assert backends_module.PAD_ONCE is True and wire_module.WIRE_CHUNKS == 1


def test_the_nomulti_arm_steps_one_tensor_a_launch_and_the_next_arm_restores_it(monkeypatch):
    monkeypatch.setattr(adamw_bf16, "_device_tensors_per_launch", lambda device: 256)
    apply_arm(parse_arm("nomulti"))
    assert adamw_bf16._tensors_per_launch(torch.device("cpu")) == 1
    apply_arm(parse_arm("off"))
    assert adamw_bf16._tensors_per_launch(torch.device("cpu")) == 256


def test_only_the_trace_stack_ranks_record_python_stacks(monkeypatch, tmp_path):
    monkeypatch.setenv("HALO_ARM_SCHEDULE", "1:2:off")
    monkeypatch.setenv("HALO_ARM_TRACE", "20,1,2,1,0,4")

    def with_stack():
        return next(cb for cb in arm_callbacks(str(tmp_path)) if isinstance(cb, TorchProfilerCallback)).with_stack

    monkeypatch.delenv("HALO_ARM_TRACE_STACK", raising=False)
    assert with_stack() is False
    monkeypatch.setenv("HALO_ARM_TRACE_STACK", "0")
    assert with_stack() is True
    monkeypatch.setenv("HALO_ARM_TRACE_STACK", "4")
    assert with_stack() is False


def test_the_o7_arm_sets_the_fused_divide_env_and_the_next_arm_clears_it(tmp_path):
    schedule = ArmSchedule("1:2:o7,off", str(tmp_path))
    state = SimpleNamespace(global_step=0)
    seen = []
    for step in range(5):
        state.global_step = step
        schedule.on_step_begin(None, state, None)
        seen.append(os.environ.get("HALO_FUSED_EXPERT_DIVIDE"))
        state.global_step = step + 1
        schedule.on_step_end(None, state, None)
    assert seen == [None, "1", "1", None, None]


def test_finished_steps_are_appended_as_they_complete(tmp_path):
    schedule = ArmSchedule("1:2:off,wire2", str(tmp_path))
    state = SimpleNamespace(global_step=0)
    for step in range(4):
        state.global_step = step
        schedule.on_step_begin(None, state, None)
        state.global_step = step + 1
        schedule.on_step_end(None, state, None)
    lines = (tmp_path / "arms-rank0.jsonl").read_text().splitlines()
    assert [json.loads(line)[:2] for line in lines] == [[0, "start"], [1, "off"], [2, "off"]]
    assert not (tmp_path / "arms-rank0.json").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
