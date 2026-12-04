#!/usr/bin/env python
"""The step graph: what makes a step unreplayable, and a replayed step's host work against an eager one."""

import types

import pytest
import torch
from torch import nn

from halo.distributed.parallelism_config import ParallelismConfig
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.loop import step_graph
from halo.trainers.loop.step_graph import EAGER_STEPS, StepGraphMixin, unreplayable_reason


class _Graph:
    """A captured graph: records its replays."""

    def __init__(self):
        self.replays = 0

    def replay(self):
        self.replays += 1


class _Eager:
    """The trainer's own step, as the composed class runs it past the graph mixin."""

    def training_step(self, model, inputs, num_items_in_batch=None):
        self.eager_steps += 1
        return inputs["x"].sum()

    def _get_grad_norm(self, model, grad_norm=None):
        self.norms += 1
        return grad_norm

    def _copy_norm_to_host(self, norm):
        self.copied = norm
        return torch.tensor(False)

    def _settle_device_verdict(self):
        self.settled += 1

    def _accumulate_unmasked_output_tokens(self, count):
        self.tokens += count

    def _extract_output_token_count(self, inputs):
        return len(inputs["x"])

    def _accumulate_attention_flops(self, inputs):
        self.flops += 1

    def _set_window_end(self, is_last):
        self.window = is_last

    def _finish_fsdp2_backward(self, model):
        self.finished += 1

    def _eager_clip(self, parameters, max_norm, norm_type=2):
        self.clips += 1
        return torch.tensor(2.0)


class _Trainer(StepGraphMixin, _Eager):
    def __init__(self, **overrides):
        # The training args, as a real SFTConfig has them: no context-parallel field, which is a parallelism one.
        self.args = types.SimpleNamespace(gradient_accumulation_steps=1, max_grad_norm=1.0)
        self.parallelism_config = ParallelismConfig()
        self.state = types.SimpleNamespace(global_step=10)
        self.optimizer = types.SimpleNamespace(step=lambda: None)
        self.accelerator = types.SimpleNamespace(clip_grad_norm_=self._eager_clip)
        self.model = nn.Linear(2, 1)
        self.model_wrapped = self.model
        self._pp_runner = None
        self._device_mesh = None
        self._fsdp_wrapped = False
        self._device_skip = None
        self.eager_steps = self.clips = self.norms = self.settled = 0
        self.tokens = self.flops = self.finished = 0
        self.window = None
        self.accelerator.sync_gradients = True
        for key, value in overrides.items():
            setattr(self, key, value)

    def _ep_layers(self):
        return []


@pytest.fixture
def cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    param = nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
    optimizer = AdamWBF16([("w", param)], lr=1e-3)
    trainer = _Trainer(optimizer=optimizer)
    return trainer, optimizer


def _captured(trainer):
    trainer._step_graph = _Graph()
    trainer._step_graph_inputs = {"x": torch.zeros(3)}
    trainer._step_graph_num_items = None
    trainer._step_graph_loss = torch.tensor(1.0)
    trainer._step_graph_norm = torch.tensor(2.0)
    trainer._install_step_graph()
    return trainer


def test_a_capturable_step_has_no_reason(cuda):
    trainer, _ = cuda
    assert unreplayable_reason(trainer) is None


@pytest.mark.parametrize(
    ("override", "reason_part"),
    [
        ({"optimizer": types.SimpleNamespace()}, "not AdamWBF16"),
        ({"args": types.SimpleNamespace(gradient_accumulation_steps=4)}, "4 micro-batches"),
        ({"_pp_runner": object()}, "pipeline or expert-parallel"),
        ({"_fsdp_wrapped": True}, "sharded or context-parallel"),
        ({"parallelism_config": ParallelismConfig(cp_size=2, gpus_per_node=8, world_size=8)}, "sharded"),
    ],
    ids=["optimizer", "accumulation", "pipeline", "sharded", "context_parallel"],
)
def test_each_uncapturable_step_names_its_reason(cuda, override, reason_part):
    trainer, _ = cuda
    for key, value in override.items():
        setattr(trainer, key, value)
    reason = unreplayable_reason(trainer)
    assert reason is not None and reason_part in reason, reason


def test_a_step_with_an_fp32_parameter_is_unreplayable(cuda):
    trainer, _ = cuda
    fp32 = nn.Parameter(torch.zeros(2))
    trainer.optimizer.param_groups[0]["params"].append(fp32)
    assert "every parameter takes the fused bf16 launch" in unreplayable_reason(trainer)


def test_without_cuda_nothing_replays(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert unreplayable_reason(_Trainer()) == "no CUDA device"


def test_install_hands_the_launches_over_and_keeps_grad_storage(cuda):
    trainer, optimizer = cuda
    trainer._install_step_graph()
    assert trainer._step_graph_off is None
    assert optimizer._replay_launches is True
    trainer.model.zero_grad()
    assert trainer.model.weight.grad is None, "no grad yet, so none to keep"
    trainer.model.weight.grad = torch.ones_like(trainer.model.weight)
    trainer.model.zero_grad()
    assert trainer.model.weight.grad is not None and trainer.model.weight.grad.abs().sum() == 0, (
        "zero_grad keeps the storage a graph replays into"
    )


def test_install_on_an_uncapturable_trainer_leaves_the_optimizer_alone(cuda):
    trainer, optimizer = cuda
    trainer.args.gradient_accumulation_steps = 2
    trainer._install_step_graph()
    assert "micro-batches" in trainer._step_graph_off
    assert optimizer._fixed_tables is None and optimizer._replay_launches is False


def test_a_replayed_step_copies_the_batch_and_skips_the_eager_work(cuda):
    trainer, _ = cuda
    _captured(trainer)
    static = trainer._step_graph_inputs["x"]
    inputs = {"x": torch.ones(3) * 7}
    loss = trainer.training_step(trainer.model, inputs)
    assert trainer._step_graph.replays == 1 and trainer.eager_steps == 0
    assert torch.equal(static, inputs["x"]), "the batch went into the captured buffers ahead of the replay"
    assert loss is trainer._step_graph_loss
    assert trainer.tokens == 3 and trainer.flops == 1 and trainer.finished == 1 and trainer.window is True, (
        "the replayed step keeps the step's host work"
    )
    norm = trainer.accelerator.clip_grad_norm_(trainer.model.parameters(), 1.0)
    assert norm is trainer._step_graph_norm and trainer.clips == 0, "no second pass over the gradients"


def test_a_batch_of_another_shape_runs_eager_and_returns_to_the_graph(cuda):
    trainer, optimizer = cuda
    _captured(trainer)
    inputs = {"x": torch.ones(4)}
    trainer.training_step(trainer.model, inputs)
    assert trainer.eager_steps == 1 and trainer._step_graph.replays == 0
    assert optimizer._replay_launches is False, "the eager step launches its own kernels"
    trainer._device_skip = None
    trainer.training_step(trainer.model, {"x": torch.ones(3)})
    assert trainer._step_graph.replays == 1 and trainer.eager_steps == 1
    assert optimizer._replay_launches is True, "then the launches go back to the graph"


def test_a_replayed_step_under_an_armed_skip_flag_replays(cuda):
    """The graph computes the skip flag itself, so an armed verdict sends no step eager."""
    trainer, optimizer = cuda
    _captured(trainer)
    trainer._device_skip = (11, torch.tensor(True))
    trainer.training_step(trainer.model, {"x": torch.zeros(3)})
    assert trainer._step_graph.replays == 1 and trainer.eager_steps == 0


def test_steps_before_the_warm_up_run_eager(cuda):
    trainer, _ = cuda
    trainer.state.global_step = EAGER_STEPS - 1
    trainer.training_step(trainer.model, {"x": torch.zeros(3)})
    assert trainer.eager_steps == 1 and trainer._step_graph is None


def test_an_eager_fallback_clips_itself(cuda):
    trainer, _ = cuda
    _captured(trainer)
    trainer._step_graph_eager = True
    norm = trainer.accelerator.clip_grad_norm_(trainer.model.parameters(), 1.0)
    assert norm.item() == 2.0 and trainer.clips == 1


def test_capture_records_the_step_and_gives_the_counts_back(cuda, monkeypatch):
    trainer, optimizer = cuda
    captured = []
    recording = _Recording(captured)
    monkeypatch.setattr(step_graph.torch.cuda, "CUDAGraph", _Graph)
    monkeypatch.setattr(step_graph.torch.cuda, "graph", lambda graph: recording)
    monkeypatch.setattr(step_graph.torch.cuda, "max_memory_allocated", lambda: 2**30)
    monkeypatch.setattr(step_graph.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        step_graph.torch.cuda, "get_device_properties", lambda device: types.SimpleNamespace(total_memory=2**33)
    )
    for name, label in (("training_step", "forward"),):
        original = getattr(_Eager, name)

        def record(self, *args, _original=original, _label=label, **kwargs):
            if recording.active:
                captured.append(_label)
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(_Eager, name, record)
    armed_at_step = []
    trainer.optimizer.step = (
        lambda: (
            captured.append("step"),
            armed_at_step.append(optimizer._armed_skip is not None),
        )
        if recording.active
        else None
    )
    trainer.accelerator.clip_grad_norm_ = lambda *args, **kwargs: (
        captured.append("clip") if recording.active else None
    ) or torch.tensor(2.0)
    param = optimizer.param_groups[0]["params"][0]
    param.grad = torch.ones_like(param)
    optimizer.state[param] = {"step": 7}
    trainer._device_skip = (11, torch.tensor(True))
    trainer.training_step(trainer.model, {"x": torch.zeros(3)})
    assert captured == ["forward", "clip", "step"], "the graph holds the whole step"
    assert armed_at_step == [True], "the captured step found the graph's own skip flag armed"
    assert trainer.eager_steps == 2, "the capture ran one, the step itself then runs eager"
    assert trainer._step_graph is not None and optimizer._replay_launches is True
    assert next(iter(optimizer.state.values()))["step"] == 7, "the capture's step count is returned"
    assert trainer._device_skip == (11, torch.tensor(True)), "the armed flag stays for the eager step"
    assert torch.equal(trainer._step_graph_inputs["x"], torch.zeros(3)), "the captured batch has its own storage"
    assert param.grad is not None and param.grad.abs().sum() == 0, "the capture zeroed the fixed grad storage"


class _Recording:
    """The capture's context manager: marks what runs inside it."""

    def __init__(self, captured):
        self.captured, self.active = captured, False

    def __enter__(self):
        self.active = True

    def __exit__(self, *args):
        self.active = False
        return False


def test_a_step_peaking_past_the_free_share_turns_the_graph_off(cuda, monkeypatch):
    trainer, optimizer = cuda
    monkeypatch.setattr(step_graph.torch.cuda, "max_memory_allocated", lambda: 3 * 2**30)
    monkeypatch.setattr(step_graph.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        step_graph.torch.cuda, "get_device_properties", lambda device: types.SimpleNamespace(total_memory=4 * 2**30)
    )
    trainer._install_step_graph()
    trainer._capture_step_graph(trainer.model, {"x": torch.zeros(3)}, None)
    assert "memory pool" in trainer._step_graph_off
    assert optimizer._replay_launches is False
    assert trainer.accelerator.clip_grad_norm_ == trainer._eager_clip, "the installed clip is the trainer's again"
    assert "zero_grad" not in vars(trainer.model)
    assert trainer.eager_steps == 0
