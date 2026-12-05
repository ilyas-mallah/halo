#!/usr/bin/env python
"""``HALO_EP_RECOMPUTE_EXPERT_ACT``: the GptOss expert layer saves the GLU's halves and not its output, which backward
recomputes, bit for bit the stock step. Off, the stock path runs untouched; under a low precision compute or an adapter
on ``down_proj`` it declines and says so."""

import logging

import pytest
import torch

from halo.distributed.expert_parallel.families import gpt_oss
from halo.kernels import fused_glu
from tests.common.glu_down_recompute_reference import random_receive
from tests.common.grouped_gemm_layers import gemm_layer
from tests.common.repo import probe_findings

KNOB = "HALO_EP_RECOMPUTE_EXPERT_ACT"
_MARKER = "EXPERT_ACT_RECOMPUTE_FINDINGS:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.glu_down_recompute_reference import layer_saved_bytes_findings
print({marker!r} + "|".join(layer_saved_bytes_findings()))
"""


def _layer(monkeypatch, knob: str | None, fold: bool, layout: str, variant: str):
    monkeypatch.setenv("HALO_EP_FOLD_EXPERT_BIAS", "1" if fold else "0")
    if knob is None:
        monkeypatch.delenv(KNOB, raising=False)
    else:
        monkeypatch.setenv(KNOB, knob)
    return gemm_layer("gpt_oss", layout, variant)


def _step(layer, rows_per_expert: int = 64) -> dict[str, torch.Tensor]:
    tokens, experts, weights, counts = random_receive(layer, rows_per_expert)
    out = layer._compute_experts(tokens, experts, weights, torch.bfloat16, recv_counts=counts)
    out.float().square().sum().backward()
    grads = {name: param.grad for name, param in layer.named_parameters() if param.grad is not None}
    return {"out": out.detach(), "tokens": tokens.grad, "weights": weights.grad, **grads}


def _spy_calls(monkeypatch) -> list[int]:
    calls = []
    real = fused_glu.GluCombine.then_grouped_mm
    monkeypatch.setattr(
        fused_glu.GluCombine, "then_grouped_mm", lambda self, *args: calls.append(len(args)) or real(self, *args)
    )
    return calls


@pytest.mark.parametrize("fold", (False, True))
@pytest.mark.parametrize("layout", ("ep1", "ep2", "etp2"))
@pytest.mark.parametrize("variant", ("defaults", "fp32_experts"))
def test_the_recomputing_layer_trains_bit_for_bit_as_the_stock_one(monkeypatch, layout, variant, fold):
    """Every output and gradient, expert and bias banks included, with the bias folded or added by the projections."""
    stock = _step(_layer(monkeypatch, "0", fold, layout, variant))
    calls = _spy_calls(monkeypatch)
    recomputed = _step(_layer(monkeypatch, "1", fold, layout, variant))
    assert calls, "the switch ran no recompute"
    assert stock.keys() == recomputed.keys() and any(name.endswith("_bias") for name in stock)
    for name, value in stock.items():
        assert torch.equal(value, recomputed[name]), name


@pytest.mark.parametrize("knob", (None, "0", "off"))
def test_the_stock_path_runs_untouched_unless_switched_on(monkeypatch, knob):
    calls = _spy_calls(monkeypatch)
    _step(_layer(monkeypatch, knob, False, "ep2", "defaults"))
    assert calls == []


@pytest.mark.parametrize(("variant", "reason"), (("expert_lora", "adapter on down_proj"), ("mxfp8", "low precision")))
def test_the_switch_declines_where_the_down_projection_saves_more(monkeypatch, caplog, variant, reason):
    """An adapter or a fake-quantized GEMM saves the activation itself, so the layer runs stock and says why."""
    gpt_oss._announced.clear()
    calls = _spy_calls(monkeypatch)
    stock = _step(_layer(monkeypatch, "0", False, "ep2", variant))
    with caplog.at_level(logging.WARNING, logger=gpt_oss.logger.name):
        declined = _step(_layer(monkeypatch, "1", False, "ep2", variant))
    assert calls == []
    assert any(KNOB in r.message and reason in r.message for r in caplog.records)
    for name, value in stock.items():
        assert torch.equal(value, declined[name]), name


def test_the_switch_announces_itself_once(monkeypatch, caplog):
    gpt_oss._announced.clear()
    with caplog.at_level(logging.WARNING, logger=gpt_oss.logger.name):
        for _ in range(2):
            _step(_layer(monkeypatch, "1", False, "ep1", "defaults"))
    assert [r.message for r in caplog.records if KNOB in r.message and "recomputed in backward" in r.message] != []
    assert sum(KNOB in r.message for r in caplog.records) == 1


def test_the_placement_step_can_turn_the_recompute_on_for_a_layer_built_off_and_rearms_its_warmup(monkeypatch):
    """``auto`` builds the layer off; ``enable_expert_act_recompute`` is what the gate's decision calls, and the layer
    then trains bit for bit as the stock one through the recompute path."""
    stock = _step(_layer(monkeypatch, None, False, "ep2", "defaults"))
    layer = _layer(monkeypatch, None, False, "ep2", "defaults")
    layer._expert_kernels_warmed = True
    assert layer.expert_act_recompute_blocker() is None and not layer._recompute_expert_act
    layer.enable_expert_act_recompute()
    assert layer._recompute_expert_act and not layer._expert_kernels_warmed
    calls = _spy_calls(monkeypatch)
    turned_on = _step(layer)
    assert calls and all(torch.equal(value, turned_on[name]) for name, value in stock.items())
    layer.disable_expert_act_recompute()
    assert not layer._recompute_expert_act


def test_the_layer_keeps_one_activation_less_for_backward():
    """On the kernel branch (interpreted), the bytes autograd saves fall by exactly the GLU output's, so the saving is
    the activation and nothing else."""
    assert probe_findings(_PROBE.format(marker=_MARKER), _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
