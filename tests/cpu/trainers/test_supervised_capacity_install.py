#!/usr/bin/env python
"""``DistributedSFTTrainer`` sizes the supervised head's capacity from the run's rows, wraps the collator, and gives a
training forward that slices by position the batch's positions and targets: the loss and logged metrics match the full
projection, and the forward declines, with a logged reason, wherever the batches or the loss do not allow it."""

import logging
import types
from unittest import mock

import pytest
import torch
import torch.nn as nn
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import Qwen3Config, Qwen3ForCausalLM, Trainer

from halo.data.collators.padded import DataCollatorForCompletionOnlyLM, DataCollatorForLanguageModelingWithVarlen
from halo.data.collators.supervised_capacity import (
    SUPERVISED_POSITIONS_KEY,
    SUPERVISED_TARGETS_KEY,
    SupervisedCapacityCollator,
)
from halo.model_loading.liger.cross_entropy import (
    bf16_for_causal_lm_loss,
    build_lce_forward,
    patch_loss_utils_bf16_loss,
    unpatch_loss_utils_bf16_loss,
)
from halo.trainers.metrics.world_metrics import WorldMetrics
from halo.trainers.sft import DistributedSFTTrainer, _forward_slices_by_position
from tests.common.models import TINY_QWEN3_CONFIG
from tests.common.world_metrics import fake_world

IGNORE = -100
# Trained next-token counts per row: 3, 1, 2, 0 and 5, so a row holds at most 5 and the first four hold at most 3.
ROWS = [[1, 2, 3, 4], [IGNORE, IGNORE, 7, IGNORE], [IGNORE, 5, 6, IGNORE], [9, IGNORE, IGNORE, IGNORE], [0] + [1] * 5]
VOCAB = TINY_QWEN3_CONFIG["vocab_size"]


def _qwen3(training: bool = True) -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG))
    return model.train(training)


def make_trainer(model=None, max_steps=2, batch_size=2, collator=None, **overrides):
    trainer = object.__new__(DistributedSFTTrainer)
    trainer.model = model if model is not None else _qwen3()
    args = {
        "use_liger_kernel": False,
        "loss_type": "nll",
        "world_size": 1,
        "train_sampling_strategy": "sequential",
        "max_steps": max_steps,
        "gradient_accumulation_steps": 1,
        **overrides,
    }
    trainer.args = types.SimpleNamespace(**args)
    trainer.parallelism_config = types.SimpleNamespace(is_cp_mode=False, is_pp_mode=False)
    trainer.aux_loss_enabled = False
    trainer._warned_empty_labels = True
    trainer._loss_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}
    trainer._train_batch_size = batch_size
    trainer.train_dataset = Dataset.from_dict({"input_ids": [[1] * len(row) for row in ROWS], "labels": ROWS})
    trainer.data_collator = collator or DataCollatorForLanguageModelingWithVarlen(pad_token_id=0)
    return trainer


def test_the_capacity_is_the_most_any_row_of_the_runs_steps_trains():
    trainer = make_trainer(max_steps=2)
    original = trainer.data_collator
    trainer._install_supervised_capacity()
    assert isinstance(trainer.data_collator, SupervisedCapacityCollator)
    assert trainer.data_collator.collator is original
    # Steps of two rows read rows 0 to 3, which train 3, 1, 2 and 0 targets. The fifth row's 5 is past the last step.
    assert trainer.data_collator.capacity == 3


def test_a_run_that_reaches_the_last_row_counts_it():
    trainer = make_trainer(max_steps=3)
    trainer._install_supervised_capacity()
    assert trainer.data_collator.capacity == 5


def test_steps_past_the_dataset_count_the_whole_dataset():
    trainer = make_trainer(max_steps=50)
    trainer._install_supervised_capacity()
    assert trainer.data_collator.capacity == 5


def test_an_accumulated_step_spans_its_micro_batches():
    trainer = make_trainer(max_steps=1, gradient_accumulation_steps=2)
    trainer._install_supervised_capacity()
    assert trainer.data_collator.capacity == 3


def test_the_installed_collator_adds_the_selection_and_the_run_logs_that_the_head_is_on(caplog):
    trainer = make_trainer(max_steps=3)
    with caplog.at_level(logging.INFO, logger="halo.trainers.sft"):
        trainer._install_supervised_capacity()
    batch = trainer.data_collator([{"input_ids": [1] * 6, "labels": ROWS[4]}])
    assert batch[SUPERVISED_POSITIONS_KEY].shape == batch[SUPERVISED_TARGETS_KEY].shape == (1, 5)
    assert "Supervised head on: 5 positions per row" in caplog.text


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"world_size": 2}, "split across ranks"),
        ({"loss_type": "dft"}, "reads every position's logits"),
        ({"train_sampling_strategy": "random"}, "not the first rows in order"),
        ({"max_steps": -1}, "not the first rows in order"),
    ],
)
def test_the_head_stays_off_where_the_batches_or_the_loss_forbid_it(overrides, reason, caplog):
    trainer = make_trainer(**overrides)
    original = trainer.data_collator
    off_reason = trainer._supervised_capacity_off_reason()
    assert off_reason is not None and reason in off_reason
    with caplog.at_level(logging.INFO, logger="halo.trainers.sft"):
        trainer._install_supervised_capacity()
    assert trainer.data_collator is original
    assert f"Supervised head off: {off_reason}" in caplog.text


@pytest.mark.parametrize("mode", ["is_cp_mode", "is_pp_mode"])
def test_the_head_stays_off_for_split_sequences_and_stages(mode):
    trainer = make_trainer()
    setattr(trainer.parallelism_config, mode, True)
    assert "split across ranks or stages" in trainer._supervised_capacity_off_reason()


def test_the_head_stays_off_where_the_loss_reads_logits():
    trainer = make_trainer()
    trainer.LOSS_READS_LOGITS = True
    assert "reads every position's logits" in trainer._supervised_capacity_off_reason()


def _a_loss_that_shifts_labels_itself(*args, **kwargs):
    """The fused head's own loss signature: it takes no shift labels, so the capacity's targets would go unread."""
    return None


def test_the_head_takes_the_bf16_loss_fork_and_only_a_loss_that_scores_shift_labels():
    trainer = make_trainer()
    assert trainer._supervised_capacity_off_reason() is None
    patch_loss_utils_bf16_loss()
    try:
        # The fork is written into the mapping the model's property reads, so the head follows the mapping.
        assert trainer.model.loss_function is bf16_for_causal_lm_loss
        assert trainer._supervised_capacity_off_reason() is None
    finally:
        unpatch_loss_utils_bf16_loss()
    assert trainer.model.loss_function is not bf16_for_causal_lm_loss
    with mock.patch.object(
        Qwen3ForCausalLM, "loss_function", property(lambda self: _a_loss_that_shifts_labels_itself)
    ):
        off_reason = trainer._supervised_capacity_off_reason()
    assert off_reason is not None and "not the causal LM loss" in off_reason


def test_the_head_stays_off_without_baked_labels():
    trainer = make_trainer()
    trainer.train_dataset = trainer.train_dataset.remove_columns("labels")
    assert "no baked labels" in trainer._supervised_capacity_off_reason()
    trainer.train_dataset = [{"input_ids": [1], "labels": [1]}]
    assert "no baked labels" in trainer._supervised_capacity_off_reason()


def test_the_head_stays_off_for_a_collator_that_masks_or_packs_rows():
    masking = DataCollatorForCompletionOnlyLM.__new__(DataCollatorForCompletionOnlyLM)
    assert "DataCollatorForCompletionOnlyLM" in make_trainer(collator=masking)._supervised_capacity_off_reason()
    flattening = DataCollatorForLanguageModelingWithVarlen(pad_token_id=0, padding_free=True)
    assert "flattens" in make_trainer(collator=flattening)._supervised_capacity_off_reason()
    assert make_trainer()._supervised_capacity_off_reason() is None


class _OwnSlice(nn.Module):
    def forward(self, input_ids=None, logits_to_keep=0, **kwargs):
        return input_ids[:, -logits_to_keep:]


class _FusedLossHead(nn.Module):
    forward = build_lce_forward()


def test_only_a_forward_that_slices_by_position_takes_per_row_positions():
    assert _forward_slices_by_position(_qwen3())
    # A forward that indexes the hidden states itself reads a position tensor as one list for every row.
    assert not _forward_slices_by_position(_OwnSlice())
    # Halo's fused loss forward takes supervised rows through its own parameter.
    assert not _forward_slices_by_position(_FusedLossHead())
    trainer = make_trainer(model=_OwnSlice())
    assert "does not slice its hidden states by logits_to_keep" in trainer._supervised_capacity_off_reason()


def _scored(trainer, inputs, count):
    """The trainer's real ``compute_loss`` and metric records over a Qwen3 forward the base ``Trainer`` would run."""

    def run_forward(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model(**inputs, num_items_in_batch=num_items_in_batch)
        return outputs.loss, outputs

    with mock.patch.object(Trainer, "compute_loss", run_forward):
        loss, outputs = DistributedSFTTrainer.compute_loss(
            trainer, trainer.model, inputs, return_outputs=True, num_items_in_batch=count
        )
    metrics = trainer._loss_metrics["train" if trainer.model.training else "eval"]
    with fake_world(metrics):
        return loss, outputs, metrics.flush()


def _batch_with_selection(capacity):
    labels = torch.tensor([[IGNORE] * 7 + [4, 5, 6, 7, 8, 9, 10, 11, 12], [IGNORE] * 11 + [3, 4, 5, 6, 7]])
    input_ids = torch.randint(0, VOCAB, labels.shape, generator=torch.Generator().manual_seed(2))
    selection = SupervisedCapacityCollator(lambda examples: {"input_ids": input_ids, "labels": labels}, capacity)
    return selection([{}, {}]), int((labels[:, 1:] != IGNORE).sum())


def test_the_forward_scores_the_selected_positions_to_the_same_loss_and_metrics():
    batch, count = _batch_with_selection(capacity=12)
    assert batch[SUPERVISED_POSITIONS_KEY].shape == (2, 12)
    base_inputs = {
        key: value for key, value in batch.items() if key not in (SUPERVISED_POSITIONS_KEY, SUPERVISED_TARGETS_KEY)
    }
    trainer = make_trainer()

    loss, outputs, metrics = _scored(trainer, dict(batch), count)
    trainer_base = make_trainer()
    base_loss, base_outputs, base_metrics = _scored(trainer_base, dict(base_inputs), count)

    assert outputs.logits.shape == (2, 12, VOCAB) and base_outputs.logits.shape == (2, 16, VOCAB)
    torch.testing.assert_close(loss, base_loss, rtol=1e-6, atol=0)
    assert metrics["mean_token_accuracy"] == pytest.approx(base_metrics["mean_token_accuracy"], rel=1e-6)
    assert "entropy" not in metrics and "entropy" not in base_metrics


def test_the_forward_never_sees_the_selection_keys():
    batch, count = _batch_with_selection(capacity=12)
    seen = {}

    def run_forward(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        seen.update(inputs)
        return torch.zeros(()), types.SimpleNamespace(logits=None)

    with mock.patch.object(Trainer, "compute_loss", run_forward):
        DistributedSFTTrainer.compute_loss(make_trainer(), None, dict(batch), return_outputs=True)

    assert SUPERVISED_POSITIONS_KEY not in seen and SUPERVISED_TARGETS_KEY not in seen
    assert seen["logits_to_keep"].shape == seen["shift_labels"].shape == (2, 12)


def test_an_eval_pass_keeps_every_position():
    batch, count = _batch_with_selection(capacity=12)
    trainer = make_trainer(model=_qwen3(training=False))
    _, outputs, _ = _scored(trainer, dict(batch), count)
    assert outputs.logits.shape == (2, 16, VOCAB)


# The row recipe's adapter targets (examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml); random B, so the adapter acts.
_ROW_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _peft(model=None):
    config = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        target_modules=_ROW_TARGETS,
        task_type=TaskType.CAUSAL_LM,
        init_lora_weights=False,
    )
    return get_peft_model(model if model is not None else _qwen3(), config).train()


def test_a_peft_wrapped_model_arms_the_head_and_logs_it(caplog):
    trainer = make_trainer(model=_peft(), max_steps=3)
    assert trainer._supervised_capacity_off_reason() is None
    with caplog.at_level(logging.INFO, logger="halo.trainers.sft"):
        trainer._install_supervised_capacity()
    assert isinstance(trainer.data_collator, SupervisedCapacityCollator)
    assert "Supervised head on: 5 positions per row" in caplog.text


def test_a_peft_wrapped_forward_scores_the_selected_positions_to_the_unarmed_loss():
    batch, count = _batch_with_selection(capacity=12)
    base_inputs = {
        key: value for key, value in batch.items() if key not in (SUPERVISED_POSITIONS_KEY, SUPERVISED_TARGETS_KEY)
    }
    model = _peft()
    loss, outputs, metrics = _scored(make_trainer(model=model), dict(batch), count)
    base_loss, base_outputs, base_metrics = _scored(make_trainer(model=model), dict(base_inputs), count)
    assert outputs.logits.shape == (2, 12, VOCAB) and base_outputs.logits.shape == (2, 16, VOCAB)
    torch.testing.assert_close(loss, base_loss, rtol=1e-6, atol=0)
    assert metrics["mean_token_accuracy"] == pytest.approx(base_metrics["mean_token_accuracy"], rel=1e-6)


class _OwnSliceQwen3(Qwen3ForCausalLM):
    """A forward that does not cut its hidden states through ``slice_logits_to_keep`` itself."""

    def forward(self, *args, **kwargs):
        return super().forward(*args, **kwargs)


def test_a_peft_wrapped_forward_that_cannot_slice_falls_back_loudly_naming_the_base(caplog):
    torch.manual_seed(0)
    base = _OwnSliceQwen3(Qwen3Config(**TINY_QWEN3_CONFIG))
    trainer = make_trainer(model=_peft(base))
    original = trainer.data_collator
    reason = trainer._supervised_capacity_off_reason()
    assert reason is not None and reason.startswith("_OwnSliceQwen3's forward does not slice"), reason
    with caplog.at_level(logging.INFO, logger="halo.trainers.sft"):
        trainer._install_supervised_capacity()
    assert trainer.data_collator is original and f"Supervised head off: {reason}" in caplog.text


def test_a_peft_wrapped_fused_forward_is_seen_to_take_the_supervised_head():
    model = _qwen3()
    assert not make_trainer(model=model)._forward_accepts_supervised_head
    model.forward = types.MethodType(build_lce_forward(), model)
    assert make_trainer(model=model)._forward_accepts_supervised_head
    assert make_trainer(model=_peft(model))._forward_accepts_supervised_head
    assert not make_trainer(model=_peft())._forward_accepts_supervised_head


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
