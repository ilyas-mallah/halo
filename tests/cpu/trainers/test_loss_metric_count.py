#!/usr/bin/env python
"""The token-accuracy metric's cheap source: the loss counts the rows whose prediction is their target, and the trainer
reads that count off the loss it is handed instead of argmaxing the logits plane a second time. A loss that reports no
count keeps the plane reading, and nothing logs the per-step entropy diagnostic any more.
"""

import types
from unittest import mock

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

import halo.model_loading.liger.cross_entropy as liger_loss
from halo.model_loading.liger.cross_entropy import (
    bf16_for_causal_lm_loss,
    patch_loss_utils_bf16_loss,
    token_accuracy_count,
    unpatch_loss_utils_bf16_loss,
)
from halo.trainers.metrics.world_metrics import WorldMetrics
from halo.trainers.sft import _record_loss_metrics
from tests.common.models import TINY_QWEN3_CONFIG
from tests.common.world_metrics import fake_world

VOCAB = 5


@pytest.fixture(autouse=True)
def _stock_mapping():
    unpatch_loss_utils_bf16_loss()
    yield
    unpatch_loss_utils_bf16_loss()


def _accuracy(metrics: WorldMetrics) -> float:
    with fake_world(metrics):
        return metrics.flush()["mean_token_accuracy"]


def _record(outputs, labels):
    metrics = WorldMetrics()
    inputs = {"input_ids": torch.zeros_like(labels), "attention_mask": torch.ones_like(labels)}
    _record_loss_metrics(metrics, outputs, inputs, labels, None, training=True)
    return metrics


def test_the_count_the_loss_hands_back_is_what_lands():
    """The plane's argmax is column 0 everywhere, so a reading off the plane would report none of the three targets."""
    labels = torch.tensor([[1, 2, 3, 4]])
    logits = torch.zeros(1, 4, VOCAB)
    logits[:, :, 0] = 10.0
    loss = torch.zeros(())
    loss.token_accuracy_count = torch.tensor(2.0)
    metrics = _record(types.SimpleNamespace(logits=logits, loss=loss), labels)
    assert _accuracy(metrics) == pytest.approx(2 / 3)


def test_a_loss_without_a_count_keeps_the_plane_reading():
    """The stock loss, a fused head that reports none and a step whose loss is not the fork's all land here."""
    labels = torch.tensor([[9, 0, 0, 0]])
    logits = torch.zeros(1, 4, VOCAB)
    logits[:, :, 0] = 10.0
    metrics = _record(types.SimpleNamespace(logits=logits, loss=torch.zeros(())), labels)
    assert _accuracy(metrics) == pytest.approx(1.0)


def test_no_entropy_is_recorded_whatever_the_loss():
    labels = torch.tensor([[1, 2, 3, 4]])
    logits = torch.randn(1, 4, VOCAB, generator=torch.Generator().manual_seed(0))
    for outputs in (
        types.SimpleNamespace(logits=logits, loss=torch.zeros(())),
        types.SimpleNamespace(logits=logits, loss=torch.zeros(()), token_accuracy=torch.tensor(1.0)),
    ):
        metrics = _record(outputs, labels)
        with fake_world(metrics):
            assert "entropy" not in metrics.flush()


def test_a_count_for_an_ignored_row_is_not_counted():
    """The kernel writes 0.0 for a row it skipped, and the window's denominator is the labelled positions alone."""
    labels = torch.tensor([[1, 1, -100, -100]])
    logits = torch.zeros(1, 4, VOCAB)
    loss = torch.zeros(())
    loss.token_accuracy_count = torch.tensor(1.0)
    metrics = _record(types.SimpleNamespace(logits=logits, loss=loss), labels)
    assert _accuracy(metrics) == pytest.approx(1.0)


def test_the_count_survives_the_model_output_the_loss_cannot_add_a_field_to():
    """``Qwen3ForCausalLM.forward`` builds its own output object, so the count rides the loss tensor it holds: a stub
    sum stands in for the kernel here, which keeps this test off the Triton interpreter."""
    count = torch.tensor(3.0)

    def _stub(
        logits,
        targets,
        num_items_in_batch,
        *,
        keep_logits=True,
        unit_upstream_scale=False,
        return_token_accuracy=False,
    ):
        assert return_token_accuracy, "the loss must ask the kernel to count"
        return logits.float().sum() / num_items_in_batch, count

    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG)).to(torch.bfloat16)
    input_ids = torch.randint(0, TINY_QWEN3_CONFIG["vocab_size"], (1, 4))
    labels = input_ids.clone()
    patch_loss_utils_bf16_loss()
    with mock.patch.object(liger_loss, "bf16_cross_entropy_sum", _stub):
        # With no item count the stock loss runs, so the count can only appear when HF hands one over.
        outputs = model(input_ids=input_ids, labels=labels, num_items_in_batch=torch.tensor(3), use_cache=False)
    assert token_accuracy_count(outputs.loss) is count
    metrics = _record(outputs, labels)
    assert _accuracy(metrics) == pytest.approx(1.0)


def test_another_loss_reports_no_count():
    assert token_accuracy_count(None) is None
    assert token_accuracy_count(torch.zeros(())) is None
    assert bf16_for_causal_lm_loss.__name__ == "bf16_for_causal_lm_loss"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
