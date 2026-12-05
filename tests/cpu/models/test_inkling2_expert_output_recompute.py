#!/usr/bin/env python
"""``HALO_MOE_EXPERT_OUTPUT_RECOMPUTE`` on Inkling-2-Mini's EP layers over frozen experts: the loss is the default
path's bit for bit, the gradients agree to rounding, and the layer takes the path only where its conditions hold."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

import halo.distributed.expert_parallel.config as ep_config_module
import halo.kernels.moe_expert_combine as combine_module
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.ep_reference import ep_layers
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.parallelism import single_process_ep_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model
from tests.cpu.kernels.test_grouped_mm_backward import _reference_grouped_mm


@pytest.fixture(autouse=True, scope="module")
def _patched():
    apply_inkling2_patches()


@pytest.fixture(autouse=True)
def _cpu_grouped_mm(monkeypatch):
    monkeypatch.setattr(F, "grouped_mm", _reference_grouped_mm)


def _model():
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).train()
    excite_messages(model)
    with patch.object(ep_config_module, "supports_grouped_mm", return_value=True):
        apply_ep_layers(model, single_process_ep_config(use_grouped_gemm=True))
    for layer in ep_layers(model):
        layer.gate_up_proj.requires_grad_(False)
        layer.down_proj.requires_grad_(False)
    return model


def _step(monkeypatch, recompute: bool, calls: list):
    monkeypatch.setattr(combine_module, "_EXPERT_OUTPUT_RECOMPUTE", recompute)
    model = _model()
    ids = torch.randint(0, TINY_INKLING2_LOOP_TEXT["vocab_size"], (2, 24), generator=torch.Generator().manual_seed(1))
    original = combine_module.MoEGluDownUnpermute.apply
    with patch.object(
        combine_module.MoEGluDownUnpermute, "apply", lambda *args: (calls.append(1), original(*args))[1]
    ):
        loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
    return loss.detach(), {name: p.grad for name, p in model.named_parameters() if p.grad is not None}


def test_the_loss_is_the_default_paths_and_the_gradients_agree_to_rounding(monkeypatch):
    default_calls, recompute_calls = [], []
    default_loss, default_grads = _step(monkeypatch, False, default_calls)
    recompute_loss, recompute_grads = _step(monkeypatch, True, recompute_calls)
    assert not default_calls
    assert len(recompute_calls) == sum(
        TINY_INKLING2_LOOP_TEXT["loop_num_passes"] if 2 <= i < 6 else 1 for i in range(8)
    )
    assert torch.equal(default_loss, recompute_loss)
    assert default_grads.keys() == recompute_grads.keys()
    router = [name for name in default_grads if name.endswith("gate.weight")]
    assert router, "premise: the router takes a gradient"
    for name, grad in default_grads.items():
        torch.testing.assert_close(
            recompute_grads[name], grad, rtol=1e-3, atol=1e-5 * grad.abs().max().item(), msg=name
        )


def test_a_trainable_down_projection_keeps_the_default_path(monkeypatch):
    monkeypatch.setattr(combine_module, "_EXPERT_OUTPUT_RECOMPUTE", True)
    model = _model()
    layer = ep_layers(model)[0]
    weights = torch.ones(3, requires_grad=True)
    assert layer._recomputes_expert_output(weights)
    layer.down_proj.requires_grad_(True)
    assert not layer._recomputes_expert_output(weights)
    layer.down_proj.requires_grad_(False)
    assert not layer._recomputes_expert_output(torch.ones(3))
    with torch.no_grad():
        assert not layer._recomputes_expert_output(weights)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
