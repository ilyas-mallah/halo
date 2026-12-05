#!/usr/bin/env python
"""The step graph: what makes a step unreplayable, the capture, and a replayed step's host work against an eager one."""

import contextlib
import logging
import types

import pytest
import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch import nn
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.distributed.parallelism_config import ParallelismConfig
from halo.kernels.lowp import fp8_linear
from halo.model_loading.liger import sync_free_cross_entropy
from halo.trainers.loop import step_graph
from halo.trainers.loop.step_graph import EAGER_STEPS, StepGraphMixin, unreplayable_reason
from halo.trainers.metrics.world_metrics import WorldMetrics
from halo.trainers.sft import DistributedSFTTrainer


class _Graph:
    """A captured graph: records its replays, and writes the captured buffers on a replay the way a device does."""

    def __init__(self):
        self.replays = 0
        self.resets = 0
        self.write = None

    def replay(self):
        self.replays += 1
        if self.write is not None:
            self.write()

    def reset(self):
        self.resets += 1


class _Optimizer:
    """AdamWBF16's graph surface, recording what the trainer asks of it."""

    CAPTURES_STEP_GRAPH = True

    def __init__(self, calls):
        self.calls = calls
        self.param_groups = [{"params": []}]
        self._use_triton = True
        self.replaying = False

    def capture_graph_step(self, skip):
        self.calls.append(("capture_step", bool(skip)))

    def stage_graph_step(self):
        self.calls.append("stage")

    def replay_graph_steps(self):
        self.replaying = True

    def release_graph_step(self):
        self.calls.append("release")
        self.replaying = False

    def zero_grad(self, set_to_none=True):
        self.calls.append(("zero_grad", set_to_none))


class _Eager:
    """The trainer's own step and verdict, as the composed class runs them past the graph mixin."""

    def training_step(self, model, inputs, num_items_in_batch=None):
        self.calls.append(("forward", sorted(inputs)))
        model.weight.grad = torch.ones_like(model.weight)
        self.sink.fraction("accuracy", inputs["input_ids"].float().sum(), 2)
        return inputs["input_ids"].float().sum()

    def _settle_device_verdict(self):
        self.calls.append("settle")

    def _eager_clip(self, parameters, max_norm, norm_type=2):
        self.calls.append(("clip", max_norm))
        return torch.tensor(2.0)


class _Trainer(StepGraphMixin, _Eager):
    SUPPORTS_STEP_GRAPH = True

    def __init__(self, calls):
        self.calls = calls
        self.args = types.SimpleNamespace(gradient_accumulation_steps=1, max_grad_norm=1.0)
        self.parallelism_config = ParallelismConfig()
        self.state = types.SimpleNamespace(global_step=EAGER_STEPS)
        self.optimizer = _Optimizer(calls)
        self.accelerator = types.SimpleNamespace(clip_grad_norm_=self._eager_clip)
        self.model = nn.Linear(2, 1)
        self.model_wrapped = self.model
        self._pp_runner = None
        self._device_mesh = None
        self._fsdp_wrapped = False
        self.sink = WorldMetrics()

    def _ep_layers(self):
        return []

    def _step_graph_metric_sinks(self):
        return (self.sink,)


@pytest.fixture
def cuda(monkeypatch):
    """A device of 8 GiB whose eager step peaked at 1 GiB, a capture that records, and the optimizer's own type."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    # The dropout self test captures on a device; these tests stand in for it, and its own tests follow below.
    monkeypatch.setattr(step_graph, "dropout_self_test", lambda: None)
    peak = {"bytes": 2**30}
    monkeypatch.setattr(step_graph.torch.cuda, "max_memory_allocated", lambda: peak["bytes"])
    monkeypatch.setattr(step_graph.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        step_graph.torch.cuda, "get_device_properties", lambda device: types.SimpleNamespace(total_memory=2**33)
    )
    monkeypatch.setattr(step_graph.torch.cuda, "CUDAGraph", _Graph)
    calls = []

    @contextlib.contextmanager
    def capture(graph, capture_error_mode="global"):
        calls.append(("capture", capture_error_mode))
        yield
        calls.append("captured")

    monkeypatch.setattr(step_graph.torch.cuda, "graph", capture)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    trainer = _Trainer(calls)
    trainer.peak = peak
    yield trainer, calls
    sync_free_cross_entropy.configure_sync_free_cross_entropy(False)
    # An install declares the run launch free process wide, so the next test in this worker would price a replay.
    fp8_linear.set_launch_free(False)


def _batch(length=4, varlen=True, offset=0):
    ids = torch.arange(offset, offset + length)
    batch = {"input_ids": ids.unsqueeze(0), "attention_mask": torch.ones(1, length, dtype=torch.long)}
    if varlen:
        cu = torch.tensor([0, length], dtype=torch.int32)
        batch |= {"cu_seq_lens_q": cu, "cu_seq_lens_k": cu, "max_length_q": length, "max_length_k": length}
    return batch


def _installed(cuda):
    """Installed, its warm-up steps taken at the device's peak."""
    trainer, calls = cuda
    trainer._install_step_graph()
    trainer.state.global_step = 0
    for _ in range(EAGER_STEPS):
        trainer.training_step(trainer.model, _batch())
        trainer.state.global_step += 1
    calls.clear()
    trainer.sink.take_records()
    return trainer, calls


def test_a_capturable_step_has_no_reason(cuda):
    trainer, _ = cuda
    assert unreplayable_reason(trainer) is None


@pytest.mark.parametrize(
    ("override", "reason_part"),
    [
        ({"args": types.SimpleNamespace(gradient_accumulation_steps=4)}, "4 micro-batches"),
        ({"_pp_runner": object()}, "pipeline or expert-parallel"),
        ({"_fsdp_wrapped": True}, "sharded or context-parallel"),
        ({"parallelism_config": ParallelismConfig(cp_size=2, gpus_per_node=8, world_size=8)}, "sharded"),
    ],
    ids=["accumulation", "pipeline", "sharded", "context_parallel"],
)
def test_each_uncapturable_step_names_its_reason(cuda, override, reason_part):
    trainer, _ = cuda
    for key, value in override.items():
        setattr(trainer, key, value)
    reason = unreplayable_reason(trainer)
    assert reason is not None and reason_part in reason, reason


def test_an_optimizer_that_steps_on_the_host_replays_the_model_alone(cuda):
    """AdamWBF16's fused launch reads a wild address inside a replay, so it steps on the host and the graph holds the
    forward, backward and clip: the trainer replays, and the optimizer is never asked for a captured step."""
    trainer, calls = cuda
    trainer.optimizer.CAPTURES_STEP_GRAPH = False
    assert unreplayable_reason(trainer) is None
    trainer._install_step_graph()
    trainer.state.global_step = EAGER_STEPS
    trainer.training_step(trainer.model, _batch(), torch.tensor(3.0))
    assert ("capture", "thread_local") in calls and trainer._step_graph is not None
    assert "capture_step" not in [call[0] if isinstance(call, tuple) else call for call in calls]
    calls.clear()
    trainer.training_step(trainer.model, _batch(), torch.tensor(3.0))
    assert calls == ["settle"] and trainer._step_graph.replays == 2
    reason = trainer._turn_step_graph_off("done") or trainer._step_graph_off
    assert reason == "done"
    assert ("release", "zero_grad") not in calls and ("zero_grad", True) in calls


def test_only_a_class_declaring_the_graph_itself_replays(cuda):
    """A subclass's own loss may read the host, so the declaration is not inherited."""
    trainer, calls = cuda

    class _Subclass(_Trainer):
        pass

    assert "does not declare SUPPORTS_STEP_GRAPH" in unreplayable_reason(_Subclass(calls))


def test_a_replayed_run_tells_the_fp8_gate_its_casts_are_not_launches(cuda):
    """The FP8 cost gate charges a cast's CPU launches for a step the host runs; a run whose steps replay does not pay
    them, and a run whose capture never installs keeps paying them."""
    trainer, _ = cuda
    try:
        trainer._install_step_graph()
        assert trainer._step_graph_off is None and fp8_linear.launch_free()
        trainer._turn_step_graph_off("done")
        assert trainer._step_graph_off == "done" and not fp8_linear.launch_free()
    finally:
        fp8_linear.set_launch_free(False)


def test_a_trainer_that_never_captures_keeps_the_launch_charge(cuda):
    trainer, _ = cuda
    trainer.args.gradient_accumulation_steps = 2
    trainer._install_step_graph()
    assert "micro-batches" in trainer._step_graph_off and not fp8_linear.launch_free()


def test_without_cuda_nothing_replays(cuda, monkeypatch):
    trainer, _ = cuda
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert unreplayable_reason(trainer) == "no CUDA device"


def test_install_takes_the_sync_free_loss_and_the_clip(cuda):
    trainer, _ = _installed(cuda)
    assert trainer._step_graph_off is None
    assert sync_free_cross_entropy.uses_sync_free_cross_entropy()
    assert trainer.accelerator.clip_grad_norm_ == trainer._clip_or_replayed_norm
    trainer.model.weight.grad = torch.ones_like(trainer.model.weight)
    trainer.model.zero_grad()
    assert trainer.model.weight.grad is None, "an eager step frees its gradients as the stock zero_grad does"


def test_install_on_an_uncapturable_trainer_changes_nothing(cuda):
    trainer, _ = cuda
    trainer.args.gradient_accumulation_steps = 2
    trainer._install_step_graph()
    assert "micro-batches" in trainer._step_graph_off
    assert not sync_free_cross_entropy.uses_sync_free_cross_entropy()
    assert trainer.accelerator.clip_grad_norm_ == trainer._eager_clip and "zero_grad" not in vars(trainer.model)


def test_steps_before_the_warm_up_run_eager_and_keep_their_peak(cuda):
    """A callback may reset the device's peak at each step begin, so the warm-up steps' own peak is kept."""
    trainer, calls = cuda
    trainer._install_step_graph()
    trainer.state.global_step = 0
    for peak in (3 * 2**30, 2**30):
        trainer.peak["bytes"] = peak
        trainer.training_step(trainer.model, _batch())
        trainer.state.global_step += 1
    assert [call for call in calls if call[0] == "forward"] == [("forward", sorted(_batch()))] * EAGER_STEPS
    assert trainer._step_graph is None and trainer._step_graph_peak == 3 * 2**30


def test_an_fp8_warm_up_moves_the_capture_past_the_steps_that_arm_fp8(cuda, caplog):
    """A warm up spends the eager budget: its bf16 step comes before the two armed steps that prime the scales and arm
    the emit caches, so the capture waits out all three and records an armed step."""
    trainer, calls = cuda
    trainer.fp8_warmup_steps = 1
    trainer._install_step_graph()
    trainer.state.global_step = 0
    with caplog.at_level(logging.INFO, logger=step_graph.__name__):
        for _ in range(EAGER_STEPS + 1):
            trainer.training_step(trainer.model, _batch())
            trainer.state.global_step += 1
        assert trainer._step_graph is None, "the warm up's bf16 step and the two armed ones stay eager"
        trainer.training_step(trainer.model, _batch(), torch.tensor(3.0))
    assert trainer._step_graph is not None
    eager = ("forward", sorted(_batch()))
    captured = ("forward", sorted(key for key in _batch() if key != "attention_mask"))
    assert [call for call in calls if call[0] == "forward"] == [eager] * (EAGER_STEPS + 1) + [captured], (
        "three steps ran eager, and the capture's own forward is the fourth"
    )
    assert f"captured step {EAGER_STEPS + 1}" in caplog.text, "the log names the step the capture landed on"


def test_the_capture_records_the_whole_step_then_replays_it(cuda):
    trainer, calls = _installed(cuda)
    trainer.sink.fraction("accuracy", 1.0, 1)
    batch = _batch()
    loss = trainer.training_step(trainer.model, batch, torch.tensor(3.0))

    assert calls == [
        "settle",
        ("zero_grad", True),
        ("capture", "thread_local"),
        ("forward", ["cu_seq_lens_k", "cu_seq_lens_q", "input_ids", "max_length_k", "max_length_q"]),
        ("clip", 1.0),
        ("capture_step", False),
        "captured",
        "settle",
        "stage",
    ], "the capture holds forward, clip and the optimizer launches; the varlen set certifies the mask away"
    assert trainer._step_graph.replays == 1, "the capture executes nothing, so the captured step replays"
    assert trainer.optimizer.replaying and trainer._step_graph_replayed
    assert float(loss) == float(trainer._step_graph_loss), "the replay's loss is the captured step's, copied out"
    assert loss is not trainer._step_graph_loss, "the graph's buffer is written again by the next replay"
    assert ("zero_grad", True) in calls[:2], "the backward allocates every gradient from the graph's pool"
    static = trainer._step_graph_inputs["input_ids"]
    assert static is not batch["input_ids"] and torch.equal(static, batch["input_ids"])
    (kind, rows) = trainer.sink.take_records()["accuracy"]
    assert kind == "fraction" and len(rows) == 2, "the earlier record kept, the replay's added once"
    assert rows[0] == (1.0, 1)


def test_a_replay_settles_copies_and_stages_before_it_runs(cuda):
    trainer, calls = _installed(cuda)
    trainer.training_step(trainer.model, _batch(), torch.tensor(3.0))
    calls.clear()
    trainer.sink.take_records()
    batch = _batch()
    batch["input_ids"] = batch["input_ids"] + 5
    trainer.training_step(trainer.model, batch, torch.tensor(9.0))
    assert calls == ["settle", "stage"] and trainer._step_graph.replays == 2
    assert torch.equal(trainer._step_graph_inputs["input_ids"], batch["input_ids"])
    assert trainer._step_graph_num_items.item() == 9.0
    (_, rows) = trainer.sink.take_records()["accuracy"]
    assert len(rows) == 1 and rows[0][0] is not trainer._step_graph_records[0][1]["accuracy"][1][0][0], (
        "each replay records a copy, which the next replay leaves"
    )


def test_a_replay_re_arms_the_clip_coefficient_the_graph_filled(cuda):
    """A clip that defers its coefficient runs inside the graph, so a replay has to hand the optimizer the buffer that
    replay just filled: the Python that armed it ran once, for the capture, and the optimizer consumes it once a step."""
    trainer, calls = cuda

    class _Deferring(_Optimizer):
        CAPTURES_STEP_GRAPH = False

        def rearm_deferred_grad_scale(self):
            calls.append("rearm")

    trainer.optimizer = _Deferring(calls)
    trainer._install_step_graph()
    trainer.training_step(trainer.model, _batch(), torch.tensor(3.0))
    assert trainer._step_graph.replays == 1
    calls.clear()
    trainer.training_step(trainer.model, _batch(), torch.tensor(3.0))
    assert calls == ["settle", "rearm"], calls


def test_a_replayed_step_clips_nothing_and_keeps_its_gradients(cuda):
    trainer, calls = _installed(cuda)
    trainer.training_step(trainer.model, _batch(), torch.tensor(3.0))
    calls.clear()
    norm = trainer.accelerator.clip_grad_norm_(trainer.model.parameters(), 1.0)
    assert norm is trainer._step_graph_norm and calls == []
    grad = trainer.model.weight.grad
    trainer.model.zero_grad()
    assert trainer.model.weight.grad is grad, "the next replay writes the same gradient storage"


def test_a_batch_of_another_layout_frees_the_graph_and_runs_eager(cuda):
    trainer, calls = _installed(cuda)
    trainer.training_step(trainer.model, _batch(), torch.tensor(3.0))
    calls.clear()
    trainer.training_step(trainer.model, _batch(length=6), torch.tensor(3.0))
    assert calls == [("zero_grad", True), "release", ("forward", sorted(_batch(length=6)))]
    assert "another layout" in trainer._step_graph_off
    assert trainer._step_graph is None and trainer._step_graph_inputs == {} and trainer._step_graph_records == []
    assert not trainer.optimizer.replaying and not trainer._step_graph_replayed
    assert trainer.accelerator.clip_grad_norm_(trainer.model.parameters(), 1.0).item() == 2.0
    trainer.model.zero_grad()
    assert trainer.model.weight.grad is None


def test_padding_in_a_later_batch_frees_the_graph(cuda):
    """Outside the one-document varlen set the mask is read back, as transformers reads it; padding runs eager."""
    trainer, _ = _installed(cuda)
    batch = _batch(varlen=False)
    trainer.training_step(trainer.model, batch, torch.tensor(3.0))
    assert trainer._step_graph is not None
    padded = _batch(varlen=False)
    padded["attention_mask"][0, -1] = 0
    trainer.training_step(trainer.model, padded, torch.tensor(3.0))
    assert "padding" in trainer._step_graph_off and trainer._step_graph is None


@pytest.mark.parametrize(
    "change",
    [
        lambda batch: batch.update(max_length_q=5),
        lambda batch: batch.update(input_ids=batch["input_ids"].int()),
        lambda batch: batch.pop("cu_seq_lens_k"),
    ],
    ids=["value", "dtype", "key"],
)
def test_any_layout_change_runs_eager(cuda, change):
    trainer, _ = _installed(cuda)
    trainer.training_step(trainer.model, _batch(), torch.tensor(3.0))
    graph = trainer._step_graph
    batch = _batch()
    change(batch)
    trainer.training_step(trainer.model, batch, torch.tensor(3.0))
    assert graph.replays == 1 and "another layout" in trainer._step_graph_off


@pytest.mark.parametrize(
    ("batch", "reason_part"),
    [("padding", "holds padding"), ("memory", "peaks at 7 GiB")],
    ids=["padding", "memory"],
)
def test_an_uncapturable_first_step_turns_the_graph_off(cuda, batch, reason_part):
    trainer, calls = cuda
    trainer._install_step_graph()
    if batch == "memory":
        trainer.peak["bytes"] = 7 * 2**30
    trainer.state.global_step = 0
    for _ in range(EAGER_STEPS):
        trainer.training_step(trainer.model, _batch())
        trainer.state.global_step += 1
    calls.clear()
    batch = _batch(varlen=False)
    if reason_part == "holds padding":
        batch["attention_mask"][0, 0] = 0
    trainer.training_step(trainer.model, batch, torch.tensor(3.0))
    assert reason_part in trainer._step_graph_off
    assert [call if isinstance(call, str) else call[0] for call in calls] == ["zero_grad", "release", "forward"], (
        "the step ran eager, nothing was captured"
    )
    assert not sync_free_cross_entropy.uses_sync_free_cross_entropy()
    assert trainer.accelerator.clip_grad_norm_ == trainer._eager_clip and "zero_grad" not in vars(trainer.model)


def test_a_replay_reports_the_loss_its_own_step_computed(cuda):
    """A device writes the graph's loss buffer from the batch the step staged, so each replay carries that step's own
    value: the tensor the trainer returns belongs to its step, and the next replay does not rewrite it behind it. A
    replayed step that reported the capture step's loss would read as a flat line against a base with moving data."""
    trainer, _ = _installed(cuda)
    trainer.training_step(trainer.model, _batch(), torch.tensor(3.0))
    graph = trainer._step_graph
    graph.write = lambda: trainer._step_graph_loss.copy_(trainer._step_graph_inputs["input_ids"].float().sum())
    first = trainer.training_step(trainer.model, _batch(), torch.tensor(3.0))
    second = trainer.training_step(trainer.model, _batch(offset=10), torch.tensor(3.0))
    assert float(first) == 6.0
    assert float(second) == 46.0
    # The step the first tensor belongs to keeps that value, whatever the graph writes afterwards.
    assert float(first) == 6.0


def test_a_failed_capture_returns_its_pool_before_the_eager_step(cuda, monkeypatch):
    """A capture near the card's limit can fail halfway, and the pool it reserved is memory the eager fallback then
    lacks, which would OOM at a point the base fits. The turn off resets the half captured graph and hands the cache
    back to the driver, after the gradients that the failed backward put in the pool are cleared."""
    events = []

    class _Recording(_Graph):
        def reset(self):
            events.append("reset")
            super().reset()

    monkeypatch.setattr(step_graph.torch.cuda, "CUDAGraph", _Recording)
    monkeypatch.setattr(step_graph.torch.cuda, "empty_cache", lambda: events.append("empty_cache"))
    trainer, calls = _installed(cuda)

    @contextlib.contextmanager
    def failing(graph, capture_error_mode="global"):
        yield
        raise torch.AcceleratorError("operation not permitted when stream is capturing")

    monkeypatch.setattr(step_graph.torch.cuda, "graph", failing)
    trainer.training_step(trainer.model, _batch(), torch.tensor(3.0))
    assert events == ["reset", "empty_cache"], "the pool goes back, and only after the graph holding it is reset"
    assert ("zero_grad", True) in calls, "the gradients the failed capture left in the pool are cleared"
    assert "release" in calls, "the optimizer's reserved tables go back too"
    assert trainer._step_graph is None
    trainer.training_step(trainer.model, _batch(), torch.tensor(3.0))
    assert trainer._step_graph_off is not None, "the run stays eager and never tries a second capture"


def test_the_diagnostic_switch_keeps_the_raw_graph(monkeypatch):
    """HALO_GRAPH_KEEP builds the graph with keep_graph: the driver API counts a graph's nodes through the raw nodes,
    and a capture without them drops the handles, so the census reads nothing."""
    built = []

    class _KeepingGraph:
        def __init__(self, **kwargs):
            built.append(kwargs)

    monkeypatch.setattr(step_graph.torch.cuda, "CUDAGraph", _KeepingGraph)
    monkeypatch.setenv("HALO_GRAPH_KEEP", "1")
    step_graph._new_graph()
    monkeypatch.delenv("HALO_GRAPH_KEEP")
    step_graph._new_graph()
    assert built == [{"keep_graph": True}, {}]


def test_a_failed_capture_runs_the_step_eager_and_keeps_the_metrics(cuda, monkeypatch):
    trainer, calls = _installed(cuda)
    trainer.sink.fraction("accuracy", 1.0, 1)

    @contextlib.contextmanager
    def failing(graph, capture_error_mode="global"):
        yield
        raise torch.AcceleratorError("operation not permitted when stream is capturing")

    monkeypatch.setattr(step_graph.torch.cuda, "graph", failing)
    trainer.training_step(trainer.model, _batch(), torch.tensor(3.0))
    assert "the capture failed: AcceleratorError" in trainer._step_graph_off
    assert trainer._step_graph is None and trainer._step_graph_inputs == {}
    (_, rows) = trainer.sink.take_records()["accuracy"]
    assert len(rows) == 2 and rows[0] == (1.0, 1), "the earlier record kept, the eager step's added"


def test_the_sft_trainer_declares_the_step_graph_on_its_own_class():
    """``unreplayable_reason`` reads the class's own dict, so a merge that drops the line turns every SFT run eager."""
    assert vars(DistributedSFTTrainer).get("SUPPORTS_STEP_GRAPH") is True


# The row recipe's adapter targets (examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml).
_ROW_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _tiny_qwen3(attention_dropout=0.0) -> Qwen3ForCausalLM:
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        attention_dropout=attention_dropout,
    )
    return Qwen3ForCausalLM(config)


def _peft_qwen3(lora_dropout):
    config = LoraConfig(
        r=4, lora_alpha=8, lora_dropout=lora_dropout, target_modules=_ROW_TARGETS, task_type=TaskType.CAUSAL_LM
    )
    return get_peft_model(_tiny_qwen3(), config)


def _with_model(trainer, model, checkpointing):
    trainer.model = trainer.model_wrapped = model
    trainer.args = types.SimpleNamespace(gradient_accumulation_steps=1, gradient_checkpointing=checkpointing)
    return trainer


VERIFIED = "2.11.0+cu130"
# The cached self test without its cache, taken before the fixture stands in for it.
_REAL_SELF_TEST = step_graph.dropout_self_test.__wrapped__


@pytest.fixture
def verified_torch(monkeypatch):
    """The torch line the proof ran on, whatever the test image carries."""
    monkeypatch.setattr(torch, "__version__", VERIFIED)


def _checkpointed(model, **kwargs):
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kwargs)
    return model


@pytest.mark.parametrize("use_reentrant", [False, True], ids=["non_reentrant", "reentrant"])
@pytest.mark.parametrize("checkpointing", [True, False], ids=["checkpointed", "plain"])
def test_a_peft_model_with_lora_dropout_is_captured_on_the_verified_torch(
    cuda, verified_torch, checkpointing, use_reentrant
):
    """The row's adapters drop at 0.05 over the real ``get_peft_model`` wrapper: the proof's torch line arms the graph."""
    trainer, _ = cuda
    model = _peft_qwen3(0.05)
    assert any(m.p == 0.05 for m in model.modules() if isinstance(m, nn.Dropout))
    if checkpointing:
        _checkpointed(model, use_reentrant=use_reentrant)
        assert any(getattr(m, "gradient_checkpointing", False) for m in model.modules())
    _with_model(trainer, model, checkpointing)
    assert unreplayable_reason(trainer) is None


@pytest.mark.parametrize("version", ["2.10.1", "2.12.0a0+git1234", "2.1.1", "3.0.0"])
def test_an_unverified_torch_declines_loudly(cuda, monkeypatch, version):
    trainer, _ = cuda
    monkeypatch.setattr(torch, "__version__", version)
    _with_model(trainer, _checkpointed(_peft_qwen3(0.05), use_reentrant=False), True)
    reason = unreplayable_reason(trainer)
    assert reason is not None and "PEFT model with lora_dropout above 0" in reason, reason
    assert f"this is torch {version}" in reason and "2.11." in reason, reason
    _with_model(trainer, _tiny_qwen3(attention_dropout=0.1), True)
    assert f"this is torch {version}" in unreplayable_reason(trainer)


def test_a_version_decline_is_one_log_line_and_an_eager_run(cuda, monkeypatch, caplog):
    trainer, calls = cuda
    monkeypatch.setattr(torch, "__version__", "2.10.1")
    _with_model(trainer, _checkpointed(_peft_qwen3(0.05), use_reentrant=False), True)
    with caplog.at_level(logging.INFO, logger=step_graph.__name__):
        trainer._install_step_graph()
    lines = [r.getMessage() for r in caplog.records if "Step graph" in r.getMessage()]
    assert len(lines) == 1 and lines[0].startswith("Step graph off: a PEFT model with lora_dropout"), lines
    trainer.state.global_step = EAGER_STEPS
    trainer.training_step(nn.Linear(2, 1), _batch(), torch.tensor(3.0))
    assert trainer._step_graph is None and ("capture", "thread_local") not in calls and "settle" not in calls


@pytest.mark.parametrize("on", ["args", "function"])
@pytest.mark.parametrize("use_reentrant", [False, True], ids=["non_reentrant", "reentrant"])
def test_preserve_rng_state_off_declines(cuda, verified_torch, on, use_reentrant):
    """With the RNG not preserved a recompute draws other masks (the proof's negative control)."""
    trainer, _ = cuda
    model = _peft_qwen3(0.05)
    if on == "function":
        _checkpointed(model, use_reentrant=use_reentrant, preserve_rng_state=False)
    else:
        _checkpointed(model, use_reentrant=use_reentrant)
    _with_model(trainer, model, True)
    if on == "args":
        trainer.args.gradient_checkpointing_kwargs = {"use_reentrant": use_reentrant, "preserve_rng_state": False}
    reason = unreplayable_reason(trainer)
    assert reason is not None and "preserve_rng_state off" in reason, reason


@pytest.mark.parametrize("on", ["args", "function"])
def test_a_custom_rng_declines(cuda, verified_torch, on):
    trainer, _ = cuda
    model = _peft_qwen3(0.05)
    generator = {"generator": object()}
    _checkpointed(model, use_reentrant=False, **(generator if on == "function" else {}))
    _with_model(trainer, model, True)
    if on == "args":
        trainer.args.gradient_checkpointing_kwargs = {"use_reentrant": False, **generator}
    reason = unreplayable_reason(trainer)
    assert reason is not None and "generator" in reason, reason


def test_a_checkpoint_function_that_is_not_torchs_declines(cuda, verified_torch):
    trainer, _ = cuda
    model = _checkpointed(_peft_qwen3(0.05), use_reentrant=False)
    for module in model.modules():
        if getattr(module, "gradient_checkpointing", False):
            module._gradient_checkpointing_func = lambda function, *args, **kwargs: function(*args, **kwargs)
    _with_model(trainer, model, True)
    reason = unreplayable_reason(trainer)
    assert reason is not None and "is not torch.utils.checkpoint.checkpoint" in reason, reason


def test_a_failed_self_test_declines_with_its_own_line_and_an_eager_run(cuda, verified_torch, monkeypatch, caplog):
    trainer, calls = cuda
    monkeypatch.setattr(step_graph, "dropout_self_test", lambda: "the recompute drew other masks than the forward")
    _with_model(trainer, _checkpointed(_peft_qwen3(0.05), use_reentrant=False), True)
    with caplog.at_level(logging.INFO, logger=step_graph.__name__):
        trainer._install_step_graph()
    lines = [r.getMessage() for r in caplog.records if "Step graph" in r.getMessage()]
    assert lines == ["Step graph off: dropout self test failed: the recompute drew other masks than the forward"], (
        lines
    )
    trainer.state.global_step = EAGER_STEPS
    trainer.training_step(nn.Linear(2, 1), _batch(), torch.tensor(3.0))
    assert trainer._step_graph is None and ("capture", "thread_local") not in calls and "settle" not in calls


def test_the_self_test_runs_once_per_process_and_after_the_version_check(cuda, verified_torch, monkeypatch):
    trainer, _ = cuda
    runs = []
    monkeypatch.setattr(step_graph, "dropout_self_test", lambda: runs.append(1))
    monkeypatch.setattr(torch, "__version__", "2.10.1")
    _with_model(trainer, _peft_qwen3(0.05), False)
    assert unreplayable_reason(trainer) is not None and runs == [], "an unverified torch never reaches the test"
    monkeypatch.setattr(torch, "__version__", VERIFIED)
    assert unreplayable_reason(trainer) is None and runs == [1]
    _with_model(trainer, _tiny_qwen3(), True)
    assert unreplayable_reason(trainer) is None and runs == [1], "a model that drops nothing needs no test"


def test_the_self_test_without_a_device_declines_with_a_no_cuda_cause_and_never_raises(
    cuda, verified_torch, monkeypatch
):
    trainer, _ = cuda
    monkeypatch.setattr(step_graph, "dropout_self_test", _REAL_SELF_TEST)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert step_graph.dropout_self_test() == "no CUDA device to run it on"
    _with_model(trainer, _peft_qwen3(0.05), False)
    assert step_graph._dropout_reason(trainer) == "dropout self test failed: no CUDA device to run it on"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: (_ for _ in ()).throw(RuntimeError("no driver")))
    assert step_graph.dropout_self_test() == "it could not run: RuntimeError: no driver"


@pytest.mark.parametrize("use_reentrant", [False, True], ids=["non_reentrant", "reentrant"])
def test_the_self_test_checks_pass_on_an_eager_checkpointed_dropout_and_fail_a_wrong_one(use_reentrant):
    """The self test's pair check on CPU, eager: the recompute's mask is the forward's, at the rate p."""
    torch.manual_seed(0)
    w = torch.ones(step_graph.SELF_TEST_NUMEL, dtype=torch.bfloat16, requires_grad=True)
    y = step_graph._dropout_pair(w, use_reentrant)
    assert step_graph._mask_problem(y.detach(), w.grad, use_reentrant) is None
    other = y.detach().flip(0)
    assert "recompute drew other masks" in step_graph._mask_problem(y.detach(), other, use_reentrant)
    kept = torch.ones_like(y.detach())
    assert "of a mask is zero" in step_graph._mask_problem(kept, kept, use_reentrant)


def test_the_real_peft_wrapper_drops_at_its_rate():
    """The fraction of zeros in the adapter's own dropout mask is its p, within the self test's tolerance."""
    torch.manual_seed(0)
    model = _peft_qwen3(0.05).train()
    dropouts = [m for name, m in model.named_modules() if "lora_dropout" in name and isinstance(m, nn.Dropout)]
    assert dropouts and all(m.p == 0.05 for m in dropouts)
    ones = torch.ones(step_graph.SELF_TEST_NUMEL)
    for module in dropouts[:4]:
        zeros = float((module(ones) == 0).float().mean())
        assert abs(zeros - module.p) <= step_graph.SELF_TEST_RATE_TOLERANCE, zeros
    assert dropouts[0].p == step_graph.SELF_TEST_P, "the self test draws at the row's rate"


@pytest.mark.parametrize("checkpointing", [True, False], ids=["checkpointed", "plain"])
def test_a_peft_model_without_lora_dropout_is_captured(cuda, checkpointing):
    trainer, _ = cuda
    _with_model(trainer, _peft_qwen3(0.0), checkpointing)
    assert unreplayable_reason(trainer) is None


def test_the_full_parameter_row_drops_nothing_and_keeps_its_capture(cuda):
    """Qwen3 holds no dropout module and its attention dropout is 0.0, so a checkpointed full row is still captured."""
    trainer, _ = cuda
    model = _tiny_qwen3()
    assert model.config.attention_dropout == 0.0
    assert not [m for m in model.modules() if isinstance(m, nn.modules.dropout._DropoutNd)]
    _with_model(trainer, model, True)
    assert unreplayable_reason(trainer) is None


def test_checkpointing_over_live_dropout_is_captured_on_the_verified_torch(cuda, verified_torch):
    trainer, _ = cuda
    _with_model(trainer, _tiny_qwen3(attention_dropout=0.1), True)
    assert unreplayable_reason(trainer) is None
    _with_model(trainer, _tiny_qwen3(attention_dropout=0.1), False)
    assert unreplayable_reason(trainer) is None
    enabled = _tiny_qwen3(attention_dropout=0.1)
    enabled.gradient_checkpointing_enable()
    _with_model(trainer, enabled, False)
    assert unreplayable_reason(trainer) is None


def test_checkpointing_over_live_dropout_on_an_unverified_torch_declines(cuda, monkeypatch):
    trainer, _ = cuda
    monkeypatch.setattr(torch, "__version__", "2.10.1")
    _with_model(trainer, _tiny_qwen3(attention_dropout=0.1), True)
    reason = unreplayable_reason(trainer)
    assert reason is not None and "gradient checkpointing recomputes" in reason, reason
    _with_model(trainer, _tiny_qwen3(attention_dropout=0.1), False)
    assert unreplayable_reason(trainer) is None, "no recompute, no adapter dropout: nothing to verify"
    enabled = _tiny_qwen3(attention_dropout=0.1)
    enabled.gradient_checkpointing_enable()
    _with_model(trainer, enabled, False)
    assert "gradient checkpointing recomputes" in unreplayable_reason(trainer)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
