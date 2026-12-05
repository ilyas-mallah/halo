#!/usr/bin/env python
"""``HALO_GEMMA_DEFERRED_WGRAD`` and ``HALO_EP_PLACEMENT_WARMUP`` on the tiny Gemma 4 text model with real EP layers on
a loopback transport. Both off, the layers run the base projection and no table or queue exists. Both on, a placement's
remapped slots and the deferred weight gradient give the placed run's loss and every gradient bit for bit."""

import os
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from halo.distributed.expert_parallel import config as ep_config_module
from halo.distributed.expert_parallel.deepep import dispatcher as ep_dispatcher
from halo.distributed.expert_parallel.families.gemma4 import EPGemma4MoELayer
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase, named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.expert_parallel.placement import ExpertPlacement, placement_probe_enabled, placement_warmup_steps
from halo.env import apply_max_connections, requested_max_connections
from halo.kernels import deferred_wgrad as dw
from tests.common.ep_stubs import LoopbackBackend
from tests.common.gemma_switch_record import SWITCHES
from tests.common.parallelism import single_process_ep_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEFERRED, PLACEMENT = dw.DEFERRED_WGRAD_ENV, "HALO_EP_PLACEMENT_WARMUP"


def _reference_grouped_mm(mat_a, mat_b, offs=None, **_):
    """The CUDA kernel's contract on a CPU: int32 offsets, one dtype, rows of group g against ``mat_b[g]``."""
    ends = offs.tolist()
    spans = list(zip([0, *ends[:-1]], ends, strict=True))
    if mat_a.dim() == 2 and mat_b.dim() == 3:
        return torch.cat([mat_a[s:e] @ mat_b[g] for g, (s, e) in enumerate(spans)], dim=0)
    return torch.stack([mat_a[:, s:e] @ mat_b[s:e] for s, e in spans], dim=0)


@pytest.fixture(autouse=True)
def _cpu_kernel_and_clean_state(monkeypatch):
    monkeypatch.setattr(F, "grouped_mm", _reference_grouped_mm)
    for name in SWITCHES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(dw, "_queues", {})
    monkeypatch.setattr(dw, "_live_uses", {})
    monkeypatch.setattr(dw, "_warned_reasons", set())
    monkeypatch.setattr(dw, "STATS", dw.Counter())
    monkeypatch.setattr(dw, "runtime_factory", dw.InlineRuntime)
    monkeypatch.setattr(ep_dispatcher, "deep_ep", lambda: SimpleNamespace(topk_idx_t=torch.int64))
    monkeypatch.setattr(ep_dispatcher, "_live_dispatchers", weakref.WeakValueDictionary())


def _step(env: dict[str, str], *, reverse_placement: bool = False):
    """One training step of the tiny model under ``env``. With ``reverse_placement`` every layer first takes the
    placement that reverses its experts, applied as the trainer applies it. Returns loss, gradients and the layers."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["gemma4_text"]).to(torch.bfloat16).train()
    with patch.dict("os.environ", env):
        config = single_process_ep_config(use_grouped_gemm=True, experts_fsdp_managed=False)
        with patch.object(ep_config_module, "supports_grouped_mm", return_value=True):
            apply_ep_layers(model, config)
        layers = [layer for _, layer in named_ep_layers(model)]
        assert layers and all(isinstance(layer, EPGemma4MoELayer) for layer in layers)
        for layer in layers:
            layer.dispatcher._noop = False
            layer.dispatcher.backend = LoopbackBackend(layer.dispatcher, [])
        if reverse_placement:
            for layer in layers:
                assert layer._placement_fit_open == bool(env.get(PLACEMENT))
                row = tuple(reversed(range(layer.num_experts)))
                layer.apply_placement(ExpertPlacement(row, 1), None)
                assert layer._placement is not None and not layer._placement_fit_open
        ids = torch.randint(0, 100, (2, 8), generator=torch.Generator().manual_seed(5))
        loss = model(input_ids=ids).logits.float().square().mean()
        loss.backward()
    grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    return loss.detach(), grads, layers


def test_both_switches_off_leave_the_ep_layers_on_the_base_projection_and_no_table(monkeypatch):
    assert placement_warmup_steps() == 0 and not dw.deferred_wgrad_enabled()
    loss, grads, layers = _step({})
    assert all(layer._placement is None and not layer._placement_fit_open for layer in layers)
    assert not dw.STATS and not dw._queues
    monkeypatch.setattr(EPGemma4MoELayer, "_expert_base_proj", EPMoELayerBase._expert_base_proj)
    base_loss, base_grads, _ = _step({})
    assert torch.equal(loss, base_loss) and grads.keys() == base_grads.keys()
    assert all(torch.equal(grads[name], base_grads[name]) for name in grads)


def test_every_switch_unset_reads_off_and_the_connection_count_writes_nothing(monkeypatch):
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "1")
    assert placement_warmup_steps() == 0 and not placement_probe_enabled() and not dw.deferred_wgrad_enabled()
    assert requested_max_connections() is None and apply_max_connections() is None
    assert os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] == "1"


def test_the_probe_and_the_connection_count_change_no_value_of_a_placed_deferred_step(monkeypatch):
    base_loss, base, _ = _step({PLACEMENT: "2", DEFERRED: "1"}, reverse_placement=True)
    monkeypatch.setenv("HALO_CUDA_MAX_CONNECTIONS", "4")
    assert requested_max_connections() == 4
    loss, grads, _ = _step({PLACEMENT: "2", DEFERRED: "1", "HALO_EP_PLACEMENT_PROBE": "1"}, reverse_placement=True)
    assert placement_probe_enabled() is False, "the probe is read from the step's environment, not the test's"
    assert torch.equal(base_loss, loss) and all(torch.equal(base[name], grads[name]) for name in base)


def test_the_placement_switch_alone_only_opens_the_fit_and_changes_no_value():
    loss, grads, _ = _step({})
    on_loss, on_grads, layers = _step({PLACEMENT: "2"})
    assert all(layer._placement is None and layer._placement_fit_open for layer in layers)
    assert torch.equal(loss, on_loss) and all(torch.equal(grads[name], on_grads[name]) for name in grads)


def test_a_placed_run_with_the_deferred_gradient_equals_the_placed_run_without_it():
    placed_loss, placed, _ = _step({PLACEMENT: "2"}, reverse_placement=True)
    assert not dw.STATS
    both_loss, both, layers = _step({PLACEMENT: "2", DEFERRED: "1"}, reverse_placement=True)
    assert dw.STATS["deferred"] >= 2 * len(layers), dw.STATS
    assert not [key for key in dw.STATS if key.startswith("fused")], dw.STATS
    assert torch.equal(placed_loss, both_loss) and placed.keys() == both.keys()
    assert all(torch.equal(placed[name], both[name]) for name in placed)
    assert all(not queue.pending and not queue.inflight for queue in dw._queues.values())


def test_the_placed_gradients_are_the_unplaced_ones_in_slot_order_and_the_gate_sees_them_held():
    loss, grads, _ = _step({})
    placed_loss, placed, layers = _step({PLACEMENT: "2", DEFERRED: "1"}, reverse_placement=True)
    torch.testing.assert_close(placed_loss, loss, rtol=1e-3, atol=1e-5)
    expert_names = [name for name in grads if grads[name].ndim == 3 and "proj" in name]
    assert expert_names
    for name in expert_names:
        gap = (placed[name].float() - grads[name].flip(0).float()).norm() / grads[name].float().norm()
        assert gap < 2e-2, (name, float(gap))
    # The placement refuses to move rows that hold a gradient, with the deferred gradient on as with it off.
    assert all("holds a gradient" in layer.expert_rows_to_move(None)[2] for layer in layers)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
