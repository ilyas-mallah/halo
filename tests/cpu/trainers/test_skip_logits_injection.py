#!/usr/bin/env python
"""``DistributedSFTTrainer``'s eval-mode ``skip_logits`` injection.
Liger's ``lce_forward`` fuses only when ``self.training``, so eval OOMs on logits (~43 GiB at 75k x 155k vocab)."""

import inspect
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from transformers import Trainer

from halo.model_loading.liger.cross_entropy import build_lce_forward
from halo.trainers.sft import DistributedSFTTrainer


class FlcePatchedModel(nn.Module):
    def forward(self, input_ids=None, labels=None, skip_logits=None, **kwargs):
        return None


class UnpatchedModel(nn.Module):
    def forward(self, input_ids=None, labels=None, **kwargs):
        return None


def make_trainer(model=None, use_liger_kernel=True, is_cp_mode=False):
    trainer = object.__new__(DistributedSFTTrainer)
    trainer.model = model if model is not None else FlcePatchedModel()
    trainer.args = SimpleNamespace(use_liger_kernel=use_liger_kernel)
    trainer.parallelism_config = SimpleNamespace(is_cp_mode=is_cp_mode)
    return trainer


def captured_inputs(trainer, inputs, prediction_loss_only=True):
    captured = {}
    original = Trainer.prediction_step

    def recorder(self, model, inputs, prediction_loss_only, ignore_keys=None):
        captured.update(inputs)
        return (None, None, None)

    Trainer.prediction_step = recorder
    try:
        trainer.prediction_step(trainer.model, inputs, prediction_loss_only)
    finally:
        Trainer.prediction_step = original
    return captured


LABELS = torch.tensor([[1, 2, 3]])


def test_injects_for_loss_only_eval():
    captured = captured_inputs(make_trainer(), {"input_ids": LABELS, "labels": LABELS})
    assert captured.get("skip_logits") is True


def test_no_injection_for_shift_labels_only():
    # CP/SP collators pass shift_labels; the FLCE forward takes only labels, so stay unfused.
    captured = captured_inputs(make_trainer(), {"input_ids": LABELS, "shift_labels": LABELS})
    assert "skip_logits" not in captured


def test_no_injection_when_logits_needed():
    # compute_metrics consumes the logits downstream.
    captured = captured_inputs(make_trainer(), {"input_ids": LABELS, "labels": LABELS}, prediction_loss_only=False)
    assert "skip_logits" not in captured


def test_no_injection_without_labels():
    captured = captured_inputs(make_trainer(), {"input_ids": LABELS})
    assert "skip_logits" not in captured


def test_no_injection_for_unpatched_forward():
    captured = captured_inputs(make_trainer(model=UnpatchedModel()), {"input_ids": LABELS, "labels": LABELS})
    assert "skip_logits" not in captured


def test_no_injection_without_liger():
    # Without Liger, TRL computes entropy from outputs.logits.
    captured = captured_inputs(make_trainer(use_liger_kernel=False), {"input_ids": LABELS, "labels": LABELS})
    assert "skip_logits" not in captured


def test_no_injection_in_cp_mode():
    # The CP metrics read local-chunk logits.
    captured = captured_inputs(make_trainer(is_cp_mode=True), {"input_ids": LABELS, "labels": LABELS})
    assert "skip_logits" not in captured


def test_explicit_skip_logits_preserved():
    captured = captured_inputs(make_trainer(), {"input_ids": LABELS, "labels": LABELS, "skip_logits": False})
    assert captured["skip_logits"] is False


def test_signature_detection_cached():
    trainer = make_trainer()
    assert trainer._forward_accepts_skip_logits is True
    # Cached: the patch never changes after init, so a model swap must not re-probe.
    trainer.model = UnpatchedModel()
    assert trainer._forward_accepts_skip_logits is True


def test_toolkit_lce_forward_accepts_skip_logits():
    """Every toolkit applier installs this forward; the probe above finds nothing without it."""
    assert "skip_logits" in inspect.signature(build_lce_forward()).parameters


def test_toolkit_lce_forward_skip_logits_requires_labels():
    try:
        build_lce_forward()(SimpleNamespace(), skip_logits=True)
    except ValueError:
        return
    raise AssertionError("skip_logits=True without labels must raise ValueError")


class SupervisedHeadModel(FlcePatchedModel):
    def forward(self, input_ids=None, labels=None, skip_logits=None, supervised_head=False, **kwargs):
        return None


def add_forward_inputs(model, inputs, loss_type="nll", prediction_loss_only=None):
    trainer = make_trainer(model)
    trainer.aux_loss_enabled = False
    trainer.args.prediction_loss_only = None
    trainer.compute_metrics = None
    trainer.preprocess_logits_for_metrics = None
    trainer.args.loss_type = loss_type
    trainer._add_trl_forward_inputs(inputs, prediction_loss_only)
    return inputs


def test_supervised_head_added_for_a_forward_that_takes_it():
    inputs = add_forward_inputs(SupervisedHeadModel(), {"input_ids": LABELS, "labels": LABELS})
    assert inputs["supervised_head"] is True


def test_supervised_head_left_out_where_it_cannot_apply():
    plain = add_forward_inputs(FlcePatchedModel(), {"input_ids": LABELS, "labels": LABELS})
    shifted = add_forward_inputs(
        SupervisedHeadModel(), {"input_ids": LABELS, "labels": LABELS, "shift_labels": LABELS}
    )
    scaled = add_forward_inputs(SupervisedHeadModel(), {"input_ids": LABELS, "labels": LABELS}, loss_type="dft")
    unfused = add_forward_inputs(
        SupervisedHeadModel().eval(), {"input_ids": LABELS, "labels": LABELS}, prediction_loss_only=False
    )
    assert "supervised_head" not in plain
    assert "supervised_head" not in shifted
    assert "supervised_head" not in scaled
    assert "supervised_head" not in unfused


def test_toolkit_lce_forward_takes_supervised_head():
    assert "supervised_head" in inspect.signature(build_lce_forward()).parameters


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
