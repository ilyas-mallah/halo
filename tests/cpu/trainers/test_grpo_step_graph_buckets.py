#!/usr/bin/env python
"""Offline GRPO's bucketed step graph: the bucket table, a padded row's loss and gradients against the unpadded row's,
the mixin's per bucket graphs and gradients, its decline paths, and the flag that keeps the head's behaviour."""

import contextlib
import logging
import os
import subprocess
import sys
import types

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.data.collators.offline_grpo import REF_PER_TOKEN_LOGPS_COLUMN
from halo.distributed.parallelism_config import ParallelismConfig
from halo.kernels.lowp import fp8_linear
from halo.model_loading.liger import sync_free_cross_entropy
from halo.trainers.grpo.objective.offline_loss import offline_loss, offline_token_objective
from halo.trainers.grpo.offline import step_graph_buckets as buckets
from halo.trainers.grpo.offline.step_graph_buckets import (
    BUCKETS,
    IDS,
    POS,
    TARGETS,
    BucketedStepGraphMixin,
    bucket_batch,
    bucket_for,
    bucket_logps,
    resized,
)
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.loop import step_graph
from halo.trainers.loop.step_graph import EAGER_STEPS, unreplayable_reason
from halo.trainers.metrics.world_metrics import WorldMetrics

PAD = 3
CPU = torch.device("cpu")


def test_a_row_takes_the_smallest_bucket_that_holds_it_and_none_past_the_last():
    lengths = (1, 256, 257, 512, 513, 1024, 1025, 1536)
    assert [bucket_for(n) for n in lengths] == [256, 256, 512, 512, 768, 1024, 1536, 1536]
    assert bucket_for(1537) is None


def _row(prompt=5, completion=7, ref=False):
    gen = torch.Generator().manual_seed(0)
    inputs = {
        "prompt_input_ids": torch.randint(4, 50, (1, prompt), generator=gen),
        "completion_input_ids": torch.randint(4, 50, (1, completion), generator=gen),
        "completion_attention_mask": torch.ones(1, completion, dtype=torch.long),
        "advantage": torch.tensor([0.75]),
        "group_size": torch.tensor([4]),
        "group_id": torch.tensor([9]),
    }
    if ref:
        inputs[REF_PER_TOKEN_LOGPS_COLUMN] = -torch.rand(1, completion, generator=gen)
    return inputs


def test_the_bucket_batch_is_the_row_padded_with_a_mask_that_counts_real_tokens_only():
    inputs = _row(ref=True)
    batch = bucket_batch(inputs, 16, CPU, PAD)
    row = torch.cat([inputs["prompt_input_ids"], inputs["completion_input_ids"]], dim=1)
    assert batch[IDS].shape == (1, 16) and batch[TARGETS].shape == (1, 16)
    assert torch.equal(batch[IDS][0, :12], row[0]) and (batch[IDS][0, 12:] == PAD).all()
    assert (
        torch.equal(batch[TARGETS][0, :7], inputs["completion_input_ids"][0]) and (batch[TARGETS][0, 7:] == PAD).all()
    )
    # The real window first (hidden position t predicts token t + 1), then every other position once.
    assert batch[POS][:7].tolist() == list(range(4, 11)) and sorted(batch[POS].tolist()) == list(range(16))
    assert batch["completion_attention_mask"].tolist() == [[1] * 7 + [0] * 9]
    ref = batch[REF_PER_TOKEN_LOGPS_COLUMN]
    assert (
        ref.shape == (1, 16)
        and torch.equal(ref[0, :7], inputs[REF_PER_TOKEN_LOGPS_COLUMN][0])
        and not ref[0, 7:].any()
    )
    assert "group_id" not in batch
    two_rows = {**inputs, "prompt_input_ids": inputs["prompt_input_ids"].expand(2, -1)}
    with pytest.raises(ValueError, match="one row"):
        bucket_batch(two_rows, 16, CPU, PAD)


def test_an_empty_bucket_batch_has_the_dtypes_and_the_shapes_of_its_bucket():
    batch = bucket_batch(_row(ref=True), 16, CPU, PAD)
    empty = resized(batch, 16, 32)
    assert {k: (v.dtype, tuple(v.shape)) for k, v in empty.items()} == {
        k: (v.dtype, tuple(32 if s == 16 else s for s in v.shape)) for k, v in batch.items()
    }
    assert not any(v.any() for v in empty.values())


class _Head:
    """The scorer's head over a plain linear: the log-prob of each target row."""

    def __init__(self, weight):
        self.weight = weight

    def head_inputs(self, hidden):
        return (hidden,)

    def logprobs(self, inputs, targets, temperature):
        logits = F.linear(inputs[0], self.weight).float() / temperature
        return logits.log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1), None


def _model(dtype):
    config = Qwen3Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, attn_implementation="sdpa", tie_word_embeddings=False,
    )  # fmt: skip
    torch.manual_seed(0)
    return Qwen3ForCausalLM(config).to(dtype).train()


def _loss(logps, batch, loss_type, beta):
    mask, adv, size = batch["completion_attention_mask"], batch["advantage"], batch["group_size"]
    ref = batch.get(REF_PER_TOKEN_LOGPS_COLUMN)
    per_token, _ = offline_token_objective(
        logps,
        logps,
        adv,
        policy_gradient_formulation="prob_weighted",
        beta=beta,
        ref_logps=ref,
        ref_logps_unclamped=ref,
    )
    normalizer = (mask.sum(dim=1, dtype=torch.float32) / size.float()).sum()
    return offline_loss(per_token, mask, size, loss_type=loss_type, max_completion_length=64, normalizer=normalizer)


def _unpadded_loss(model, inputs, loss_type, beta):
    """The dense per row scorer's math on the unpadded row: the backbone over the real tokens, the next-token shift
    dropping the last position, the completion window kept, then the trainer's loss."""
    ids = torch.cat([inputs["prompt_input_ids"], inputs["completion_input_ids"]], dim=1)
    width = inputs["completion_input_ids"].size(1)
    hidden = model.model(input_ids=ids, attention_mask=None, use_cache=False).last_hidden_state[:, :-1][:, -width:]
    head = _Head(model.lm_head.weight)
    logps, _ = head.logprobs((hidden[0],), inputs["completion_input_ids"][0], 1.0)
    return _loss(logps[None], inputs, loss_type, beta)


def _padded_loss(model, inputs, bucket, loss_type, beta, pad=PAD):
    batch = bucket_batch(inputs, bucket, CPU, pad)
    return _loss(bucket_logps(model.model, _Head(model.lm_head.weight), batch, 1.0), batch, loss_type, beta)


def _grads(model, loss):
    model.zero_grad(set_to_none=True)
    loss.backward()
    return {name: p.grad.clone() for name, p in model.named_parameters()}


@pytest.mark.parametrize(("dtype", "tolerance"), [(torch.float32, 1e-5), (torch.bfloat16, 3e-2)], ids=["fp32", "bf16"])
@pytest.mark.parametrize(("loss_type", "beta"), [("dapo", 0.0), ("grpo", 0.1), ("dr_grpo", 0.0)])
def test_padding_a_row_to_its_bucket_leaves_the_loss_and_every_gradient_as_they_were(
    dtype, tolerance, loss_type, beta
):
    """Within ``tolerance`` of the largest gradient entry of each parameter; the tolerance is the CPU kernels' own
    row-count dependence (bf16 rounds a different matmul tiling differently), not an effect of the pads."""
    model, inputs = _model(dtype), _row(ref=beta != 0)
    plain_loss = _unpadded_loss(model, inputs, loss_type, beta)
    plain = _grads(model, plain_loss)
    for bucket in (16, 40):
        padded_loss = _padded_loss(model, inputs, bucket, loss_type, beta)
        padded = _grads(model, padded_loss)
        assert torch.isfinite(padded_loss)
        assert padded_loss.item() == pytest.approx(plain_loss.item(), rel=tolerance, abs=1e-7)
        for name, grad in plain.items():
            assert torch.isfinite(padded[name]).all()
            scale = grad.abs().max().item() or 1.0
            assert (padded[name].float() - grad.float()).abs().max().item() <= tolerance * scale, (name, bucket)


def test_what_a_pad_holds_changes_neither_the_loss_nor_a_gradient():
    """Causal attention: no real position reads a pad, so the pad token's value is never seen."""
    model, inputs = _model(torch.float32), _row()
    first_loss = _padded_loss(model, inputs, 16, "dapo", 0.0, pad=3)
    first = _grads(model, first_loss)
    second_loss = _padded_loss(model, inputs, 16, "dapo", 0.0, pad=11)
    second = _grads(model, second_loss)
    assert torch.equal(first_loss, second_loss)
    assert all(torch.equal(grad, second[name]) for name, grad in first.items())


def test_the_padded_row_skips_the_packed_sequence_probe_and_only_inside_the_block():
    """The probe, a device flag read back at the start of each forward, is the one host read of a plain sdpa forward."""
    seen = []
    real = buckets.masking_utils._preprocess_mask_arguments

    def spy(config, inputs_embeds, attention_mask, cache, position_ids, layer_idx, encoder_hidden_states=None):
        seen.append(position_ids)
        return real(config, inputs_embeds, attention_mask, cache, position_ids, layer_idx, encoder_hidden_states)

    buckets.masking_utils._preprocess_mask_arguments = spy
    try:
        model = _model(torch.float32)
        batch = bucket_batch(_row(), 16, CPU, PAD)
        bucket_logps(model.model, _Head(model.lm_head.weight), batch, 1.0)
        assert seen and all(p is None for p in seen)
        seen.clear()
        model.model(input_ids=batch[IDS], attention_mask=None, use_cache=False)
        assert seen and all(p is not None for p in seen)
        assert buckets.masking_utils._preprocess_mask_arguments is spy
    finally:
        buckets.masking_utils._preprocess_mask_arguments = real


class _Graph:
    def __init__(self):
        self.resets = 0
        self.replays = 0

    def replay(self):
        self.replays += 1

    def reset(self):
        self.resets += 1


class _Optimizer:
    CAPTURES_STEP_GRAPH = False

    def __init__(self, params):
        self.params = params

    def zero_grad(self, set_to_none=True):
        for p in self.params:
            p.grad = None


class _Eager:
    """The step below the mixin: a bucket batch's forward writes its own gradients, as a capture's backward does."""

    def training_step(self, model, inputs, num_items_in_batch=None):
        size = inputs[IDS].size(1) if IDS in inputs else "raw"
        self.calls.append(("forward", size))
        for p in model.parameters():
            p.grad = torch.zeros_like(p)
        return torch.tensor(1.0)

    def _settle_device_verdict(self):
        pass

    def _eager_clip(self, parameters, max_norm, norm_type=2):
        return torch.tensor(1.0)


class _Trainer(BucketedStepGraphMixin, _Eager):
    SUPPORTS_STEP_GRAPH = True
    padding_value = PAD
    beta = 0.0
    _precompute_reference = False
    _trains_rows_densely = True
    temperature = 1.0

    def __init__(self, calls):
        self.calls = calls
        self.model = nn.Linear(2, 2)
        self.model_wrapped = self.model
        self.args = types.SimpleNamespace(
            gradient_accumulation_steps=1,
            max_grad_norm=1.0,
            per_device_train_batch_size=1,
            initial_min_log_prob=None,
            min_log_prob=None,
        )
        self.parallelism_config = ParallelismConfig()
        self.state = types.SimpleNamespace(global_step=0)
        self.optimizer = _Optimizer(list(self.model.parameters()))
        config = types.SimpleNamespace(_attn_implementation="sdpa")
        self.accelerator = types.SimpleNamespace(
            clip_grad_norm_=self._eager_clip,
            device=CPU,
            unwrap_model=lambda model: types.SimpleNamespace(config=config),
        )
        self._pp_runner = None
        self._device_mesh = None
        self._fsdp_wrapped = False
        self._sign_metrics = {"train": WorldMetrics()}

    def _ep_layers(self):
        return []


@pytest.fixture
def cuda(monkeypatch):
    """A device that records its captures: each ``torch.cuda.graph`` block ends with the step's gradients written."""
    calls, captured = [], []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(step_graph, "dropout_self_test", lambda: None)
    monkeypatch.setattr(step_graph.torch.cuda, "max_memory_allocated", lambda: 2**30)
    monkeypatch.setattr(step_graph.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        step_graph.torch.cuda, "get_device_properties", lambda device: types.SimpleNamespace(total_memory=2**33)
    )
    monkeypatch.setattr(step_graph.torch.cuda, "CUDAGraph", _Graph)
    monkeypatch.setattr(step_graph.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(buckets, "effective_attn_implementation", lambda config: config._attn_implementation)

    @contextlib.contextmanager
    def capture(graph, capture_error_mode="global"):
        captured.append(graph)
        yield

    monkeypatch.setattr(step_graph.torch.cuda, "graph", capture)
    trainer = _Trainer(calls)
    trainer.captured = captured
    yield trainer, calls
    sync_free_cross_entropy.configure_sync_free_cross_entropy(False)
    fp8_linear.set_launch_free(False)


def _step(trainer, prompt, completion, step=EAGER_STEPS):
    trainer.state.global_step = step
    return trainer.training_step(trainer.model, _row(prompt, completion), torch.tensor(5.0))


def _forwards(calls):
    return [call[1] for call in calls if call[0] == "forward"]


def test_the_first_graph_step_captures_every_bucket_largest_first_then_replays_the_rows_own(cuda):
    trainer, calls = cuda
    trainer._install_step_graph()
    assert trainer._step_graph_off is None
    _step(trainer, 300, 150)
    assert _forwards(calls) == list(reversed(BUCKETS))
    assert sorted(trainer._banked) == sorted(BUCKETS) and trainer._bucket_key == 512
    assert trainer._step_graph is trainer._banked[512]["_step_graph"] and trainer._step_graph.replays == 1
    assert len({id(state["grads"][0]) for state in trainer._banked.values()}) == len(BUCKETS)
    assert all(p.grad is g for p, g in zip(trainer.model.parameters(), trainer._banked[512]["grads"], strict=True))


def test_a_replay_finds_its_buckets_gradients_in_the_parameters(cuda):
    trainer, calls = cuda
    trainer._install_step_graph()
    _step(trainer, 300, 150)
    graphs = {bucket: state["_step_graph"] for bucket, state in trainer._banked.items()}
    rows = ((300, 200, 512), (20, 30, 256), (500, 400, 1024), (300, 200, 512), (40, 20, 256))
    for prompt, completion, bucket in rows:
        calls.clear()
        _step(trainer, prompt, completion, step=EAGER_STEPS + 1)
        assert calls == [] and trainer._bucket_key == bucket and trainer._step_graph is graphs[bucket]
        grads = trainer._banked[bucket]["grads"]
        assert all(p.grad is g for p, g in zip(trainer.model.parameters(), grads, strict=True))
    assert (graphs[512].replays, graphs[256].replays, graphs[1024].replays) == (3, 2, 1)
    assert [g.resets for g in graphs.values()] == [0] * len(BUCKETS)


def test_the_two_eager_steps_run_the_raw_row(cuda):
    trainer, calls = cuda
    trainer._install_step_graph()
    for step in range(EAGER_STEPS):
        _step(trainer, 100, 150, step=step)
    assert calls == [("forward", "raw")] * EAGER_STEPS and trainer._banked == {}


def test_a_row_past_the_largest_bucket_turns_every_graph_off_and_runs_eager(cuda, caplog):
    trainer, calls = cuda
    trainer._install_step_graph()
    _step(trainer, 300, 150)
    graphs = [state["_step_graph"] for state in trainer._banked.values()]
    calls.clear()
    with caplog.at_level(logging.WARNING):
        _step(trainer, 500, 1100, step=EAGER_STEPS + 1)
        _step(trainer, 100, 150, step=EAGER_STEPS + 2)
    assert "a row of 1600 tokens is past the largest bucket, 1536" in trainer._step_graph_off
    assert all(g.resets >= 1 for g in graphs) and trainer._banked == {} and trainer._step_graph is None
    assert calls == [("forward", "raw")] * 2


def test_a_capture_that_fails_declines_every_bucket_taken_so_far(cuda, monkeypatch):
    trainer, calls = cuda
    trainer._install_step_graph()
    taken = []

    @contextlib.contextmanager
    def failing(graph, capture_error_mode="global"):
        taken.append(graph)
        if len(taken) == 3:
            raise RuntimeError("operation not permitted when stream is capturing")
        yield

    monkeypatch.setattr(step_graph.torch.cuda, "graph", failing)
    _step(trainer, 300, 150)
    assert "the capture failed" in trainer._step_graph_off and trainer._banked == {} and trainer._step_graph is None
    assert [g.resets for g in taken] == [1, 1, 1] and calls[-1] == ("forward", "raw")


@pytest.mark.parametrize(
    ("change", "part"),
    [
        ({"per_device_train_batch_size": 2}, "batch of one"),
        ({"initial_min_log_prob": -0.5, "min_log_prob": -2.0}, "scheduled min_log_prob"),
    ],
)
def test_a_run_the_buckets_do_not_reproduce_is_declined_at_install(cuda, change, part):
    trainer, _ = cuda
    vars(trainer.args).update(change)
    trainer._install_step_graph()
    assert part in trainer._step_graph_off


def test_a_live_reference_the_per_row_path_and_other_attention_are_declined(cuda):
    trainer, _ = cuda
    trainer.beta = 0.1
    assert "live reference" in trainer._bucket_refusal()
    trainer._precompute_reference = True
    assert trainer._bucket_refusal() is None
    trainer._trains_rows_densely = False
    assert "dense" in trainer._bucket_refusal()
    trainer._trains_rows_densely = True
    config = types.SimpleNamespace(_attn_implementation="flash_attention_3")
    trainer.accelerator.unwrap_model = lambda model: types.SimpleNamespace(config=config)
    assert "flash_attention_3" in trainer._bucket_refusal()


def test_the_flag_is_off_by_default_and_the_head_keeps_its_own_reason(monkeypatch):
    stub = object.__new__(OfflineGRPOTrainer)
    assert OfflineGRPOTrainer.SUPPORTS_STEP_GRAPH is False
    assert "does not declare SUPPORTS_STEP_GRAPH" in unreplayable_reason(stub)
    monkeypatch.setattr(OfflineGRPOTrainer, "SUPPORTS_STEP_GRAPH", True)
    assert "does not declare" not in (unreplayable_reason(stub) or "")


@pytest.mark.parametrize(("value", "expected"), [(None, "False"), ("0", "False"), ("1", "True")])
def test_the_flag_reads_the_process_env_when_the_trainer_is_imported(value, expected):
    env = {k: v for k, v in os.environ.items() if k != "HALO_GRPO_STEP_GRAPH"} | (
        {} if value is None else {"HALO_GRPO_STEP_GRAPH": value}
    )
    code = "from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer as T; print(T.SUPPORTS_STEP_GRAPH)"
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
    assert out.split()[-1] == expected
