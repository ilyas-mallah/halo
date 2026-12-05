"""``HALO_SFT_SKIP_PLANE_METRICS``: off, the loss metrics read the whole logits plane; on, they never touch it."""

from types import SimpleNamespace

import pytest
import torch
from transformers.modeling_outputs import CausalLMOutputWithPast

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.trainers.metrics.world_metrics import WorldMetrics
from halo.trainers.sft import SKIP_PLANE_METRICS_ENV, _record_loss_metrics
from tests.common.world_metrics import fake_world

LABELS = torch.tensor([[LABEL_IGNORE_INDEX, 2, 1, 0]])
INPUTS = {"input_ids": torch.zeros_like(LABELS), "attention_mask": torch.ones_like(LABELS)}


def _plane() -> torch.Tensor:
    logits = torch.zeros(1, 4, 3)
    logits[0, 0, 2] = 5.0  # position 0 predicts label 2 (a hit)
    logits[0, 1, 0] = 5.0  # position 1 predicts 0, label is 1 (a miss)
    logits[0, 2, 0] = 5.0  # position 2 predicts label 0 (a hit)
    return logits


def _flush(outputs) -> dict:
    metrics = WorldMetrics()
    _record_loss_metrics(metrics, outputs, INPUTS, LABELS, None, training=True)
    with fake_world(metrics):
        return metrics.flush()


class _Tripwire:
    def __getattr__(self, name):
        raise AssertionError(f"the logits plane was read through {name}")


def test_off_records_the_plane_accuracy_and_entropy(monkeypatch):
    monkeypatch.delenv(SKIP_PLANE_METRICS_ENV, raising=False)
    world = _flush(CausalLMOutputWithPast(logits=_plane()))
    assert world["mean_token_accuracy"] == pytest.approx(2 / 3)
    assert world["entropy"] > 0


@pytest.mark.parametrize("value", ["1", "true", "on"])
def test_on_records_neither_and_never_touches_the_plane(monkeypatch, value):
    monkeypatch.setenv(SKIP_PLANE_METRICS_ENV, value)
    world = _flush(SimpleNamespace(logits=_Tripwire()))
    assert "mean_token_accuracy" not in world
    assert "entropy" not in world
    assert world["attended_tokens"] == 4


def test_on_keeps_the_other_metrics(monkeypatch):
    monkeypatch.setenv(SKIP_PLANE_METRICS_ENV, "1")
    outputs = CausalLMOutputWithPast(logits=_plane())
    outputs["aux_loss"] = torch.tensor([0.5, 1.5])
    world = _flush(outputs)
    assert world["aux_loss"] == pytest.approx(1.0)
    assert "entropy" not in world


def test_on_keeps_a_fused_heads_own_counts(monkeypatch):
    monkeypatch.setenv(SKIP_PLANE_METRICS_ENV, "1")
    outputs = CausalLMOutputWithPast(logits=None)
    outputs["token_accuracy"] = torch.tensor(0.5)
    world = _flush(outputs)
    assert world["mean_token_accuracy"] == pytest.approx(0.5)


def test_a_fused_head_with_a_plane_attached_still_reports_its_accuracy_when_on(monkeypatch):
    monkeypatch.setenv(SKIP_PLANE_METRICS_ENV, "1")
    outputs = CausalLMOutputWithPast(logits=_plane())
    outputs["token_accuracy"] = torch.tensor(0.25)
    assert _flush(outputs)["mean_token_accuracy"] == pytest.approx(0.25)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
