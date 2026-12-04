#!/usr/bin/env python
"""``HALO_EP_FOLD_EXPERT_BIAS``: GptOss's expert biases added inside the GLU and weighted-unpermute kernels instead of
through a broadcast and an add, bit for bit the eager sum. The kernels run under Triton's interpreter in a fresh
process; the layer runs in this one, where the folded path must hand every bias to exactly one place."""

import pytest
import torch

from halo.distributed.expert_parallel.moe_layer import compute
from halo.kernels import moe_permute
from tests.common.grouped_gemm_layers import gemm_layer, routed_receive
from tests.common.repo import probe_findings

ENV = "HALO_EP_FOLD_EXPERT_BIAS"
_MARKER = "BIAS_FOLD_FINDINGS:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.expert_bias_fold_reference import {check}
print({marker!r} + "|".join({check}()))
"""


@pytest.mark.parametrize("check", ("fold_mismatches", "control_findings", "launch_key_findings"))
def test_the_folded_kernels_match_the_eager_sum_and_bind_the_warm_binaries(check):
    """``control_findings`` fails a fold that skips the bf16 rounding; ``launch_key_findings`` holds every runtime row
    count to the warm-up's binary, since one compiled between dispatch and combine stalls every peer."""
    assert probe_findings(_PROBE.format(check=check, marker=_MARKER), _MARKER) == []


def _layer(monkeypatch, fold: bool, layout: str, variant: str):
    monkeypatch.setenv(ENV, "1" if fold else "0")
    return gemm_layer("gpt_oss", layout, variant)


def _step(layer, rows_per_expert: int) -> dict[str, torch.Tensor]:
    tokens, experts, weights, counts = routed_receive(layer, rows_per_expert)
    tokens.retain_grad()
    out = layer._compute_experts(tokens, experts, weights, torch.bfloat16, recv_counts=counts)
    out.float().square().sum().backward()
    grads = {name: param.grad for name, param in layer.named_parameters() if param.grad is not None}
    return {"out": out.detach(), "tokens": tokens.grad, "weights": weights.grad, **grads}


@pytest.mark.parametrize("layout", ("ep1", "ep2", "etp2"))
@pytest.mark.parametrize("variant", ("defaults", "expert_lora"))
def test_the_folded_layer_trains_bit_for_bit_as_the_stock_one(monkeypatch, layout, variant):
    """Each bias reaches its projection once, whichever kernel adds it; under expert TP only rank 0 holds the down
    bias."""
    stock, folded = (_step(_layer(monkeypatch, fold, layout, variant), 64) for fold in (False, True))
    assert stock.keys() == folded.keys() and any(name.endswith("_bias") for name in stock)
    for name, value in stock.items():
        assert torch.equal(value, folded[name]), name


def _unpermute_args(monkeypatch, layer) -> list[int]:
    counts = []
    apply = moe_permute.MoEWeightedUnpermute.apply
    monkeypatch.setattr(compute.MoEWeightedUnpermute, "apply", lambda *args: counts.append(len(args)) or apply(*args))
    _step(layer, 4)
    return counts


@pytest.mark.parametrize(
    ("fold", "variant", "args"), ((True, "defaults", 6), (False, "defaults", 4), (True, "fp32_experts", 4))
)
def test_the_down_bias_folds_only_when_switched_on_and_of_the_output_dtype(monkeypatch, fold, variant, args):
    """fp32 expert masters keep an fp32 bias, whose eager sum the bf16 kernels would round differently."""
    assert _unpermute_args(monkeypatch, _layer(monkeypatch, fold, "ep2", variant)) == [args]


def test_the_warm_up_runs_the_folded_unpermute(monkeypatch):
    """Its biased binary would otherwise compile at the first dispatch."""
    calls = []
    real = compute.warm_permute_kernels
    monkeypatch.setattr(compute, "warm_permute_kernels", lambda *a, **kw: calls.append(kw) or real(*a, **kw))
    layer = _layer(monkeypatch, True, "ep2", "defaults")
    layer._warm_expert_kernels(torch.device("cpu"), torch.bfloat16, layer.hidden_dim, layer.top_k)
    assert calls == [{"expert_bias": True}]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
