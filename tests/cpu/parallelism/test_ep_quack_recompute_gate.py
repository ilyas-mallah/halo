#!/usr/bin/env python
"""``HALO_EP_QUACK_GEMM=hybrid`` beside the expert activation recompute and the placement memory gate under the control
arm ``HALO_EP_QUACK_RECOMPUTE=0``: the recompute takes precedence and the hybrid path says so, every rank alike; an active hybrid layer adds its interleaved weights to the
gate's head line, a layer that is off adds nothing. quack is replaced by torch, as in ``test_ep_quack_gemm.py``."""

import logging
from types import SimpleNamespace
from typing import cast

import pytest
import torch

from halo.distributed.expert_parallel import placement as placement_module
from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.distributed.expert_parallel.placement import (
    ENV_RECOMPUTE_AUTO_MARGIN,
    ENV_RECOMPUTE_EXPERT_ACT,
    placement_memory_plan,
    plan_has_room,
    recompute_auto_margin_bytes,
)
from halo.trainers.distributed_trainer import DistributedTrainerMixin, _quack_saved_bytes
from tests.cpu.parallelism.test_ep_quack_gemm import ENV, _layer, _step, _warm, quack  # noqa: F401

GIB = 1024**3
# The Modal H200 of the lab pair and the outside terms of the gate table (``test_gptoss_final_defaults.py``).
TOTAL = 150_123_511_808
OUTSIDE = 4_061_265_920
# 4 experts a rank, hidden 2880, width 2880, interleaved gate and up, bf16, 24 layers (``2026-12-05-quack-hybrid.md``).
QUACK_BYTES_PER_LAYER = 4 * 2880 * 2 * 2880 * 2
QUACK_BYTES = 24 * QUACK_BYTES_PER_LAYER


@pytest.fixture(autouse=True)
def _no_recompute_env(monkeypatch):
    # The rule of these tests is the control arm's: the recompute takes the layer and quack stays off.
    monkeypatch.setenv("HALO_EP_QUACK_RECOMPUTE", "0")
    monkeypatch.delenv(ENV_RECOMPUTE_EXPERT_ACT, raising=False)
    monkeypatch.delenv(ENV_RECOMPUTE_AUTO_MARGIN, raising=False)
    monkeypatch.delenv(placement_module.ENV_GATE_CREDIT, raising=False)


def test_an_explicit_recompute_keeps_the_layer_and_the_hybrid_path_says_why_at_warning(monkeypatch, caplog, quack):  # noqa: F811
    monkeypatch.setenv(ENV_RECOMPUTE_EXPERT_ACT, "1")
    recompute_only = _layer(monkeypatch, "off")
    hybrid = _layer(monkeypatch, "hybrid")
    assert hybrid._recompute_expert_act
    with caplog.at_level(logging.WARNING):
        _warm(hybrid)
        _warm(recompute_only)
    assert not hybrid._quack_active and hybrid.expert_quack_saved_bytes() == 0
    said = [r for r in caplog.records if "takes precedence over quack" in r.message]
    assert said and all(r.levelno == logging.WARNING for r in said)
    assert not any(r.levelno >= logging.ERROR for r in caplog.records)
    quack.calls.clear()
    expected, got = _step(recompute_only, 8), _step(hybrid, 8)
    assert quack.calls == []
    assert all(torch.equal(got[name], value) for name, value in expected.items())


def test_a_recompute_switched_on_later_takes_the_layer_from_an_active_hybrid_path(monkeypatch, caplog, quack):  # noqa: F811
    layer = _layer(monkeypatch, "hybrid")
    _warm(layer)
    assert layer._quack_active and layer.expert_quack_saved_bytes() > 0
    layer.enable_expert_act_recompute()
    assert not layer._quack_active and layer.expert_quack_saved_bytes() == 0
    with caplog.at_level(logging.WARNING):
        _warm(layer)
    assert not layer._quack_active
    assert any("takes precedence over quack" in r.message for r in caplog.records)
    quack.calls.clear()
    _step(layer, 8)
    assert quack.calls == []


def test_a_recompute_the_gate_takes_back_returns_the_layer_to_the_hybrid_path(monkeypatch, quack):  # noqa: F811
    layer = _layer(monkeypatch, "hybrid")
    _warm(layer)
    layer.enable_expert_act_recompute()
    layer.disable_expert_act_recompute()
    assert layer._quack_active
    _warm(layer)
    assert layer._quack_active
    quack.calls.clear()
    _step(layer, 8)
    assert quack.count("epilogue") == 1


def test_a_recompute_that_cannot_apply_leaves_the_hybrid_path_alone(monkeypatch, quack):  # noqa: F811
    """A layer the recompute declines (an adapter on down_proj, low precision) runs the stock path under it, so it never
    took the hybrid path's place."""
    layer = _layer(monkeypatch, "hybrid")
    monkeypatch.setattr(layer, "expert_act_recompute_blocker", lambda: "frozen quantized expert banks")
    layer.enable_expert_act_recompute()
    layer._quack_active_before_recompute = False
    _warm(layer)
    assert layer._quack_active


def test_the_saved_weight_is_the_interleaved_copy_at_3_19_gb_over_24_layers():
    gate = torch.empty(4, 2880, 2880, dtype=torch.bfloat16, device="meta")
    layer = SimpleNamespace(_quack_active=True, gate_proj_gmm=gate)
    assert EPGptOssMoELayer.expert_quack_saved_bytes(cast(EPGptOssMoELayer, layer)) == QUACK_BYTES_PER_LAYER
    assert QUACK_BYTES == 3_185_049_600 and round(QUACK_BYTES / 1e9, 2) == 3.19
    layer._quack_active = False
    assert EPGptOssMoELayer.expert_quack_saved_bytes(cast(EPGptOssMoELayer, layer)) == 0
    assert _quack_saved_bytes(object()) == 0


def _plan(width, rows, *, recompute, held_bytes=0):
    return placement_memory_plan(
        width, rows, TOTAL, 0, OUTSIDE, 0, fused_head=True, lpt=True, recompute=recompute, held_bytes=held_bytes
    )


@pytest.mark.parametrize(("width", "rows"), [(8192, 2), (4096, 5), (16384, 1), (1024, 1)])
def test_the_gate_adds_the_held_bytes_to_its_head_line_whole(width, rows):
    base, held = _plan(width, rows, recompute=False), _plan(width, rows, recompute=False, held_bytes=QUACK_BYTES)
    assert held[1] - base[1] == QUACK_BYTES and held[2] == base[2]


def test_a_layer_that_holds_nothing_leaves_the_gate_table_as_it_was():
    assert _plan(8192, 2, recompute=False, held_bytes=0) == placement_memory_plan(
        8192, 2, TOTAL, 0, OUTSIDE, 0, fused_head=True, lpt=True
    )


def test_8192x2_still_admits_with_room_under_the_hybrid_path_so_the_recompute_stays_off():
    plan = _plan(8192, 2, recompute=False, held_bytes=QUACK_BYTES)
    assert plan[1] / GIB == pytest.approx(112.3 + 2.97, abs=0.1)
    assert plan_has_room(plan, recompute_auto_margin_bytes())


def test_4096x5_has_no_room_left_under_the_hybrid_path_so_auto_asks_for_the_recompute_as_in_c1():
    head, held = _plan(4096, 5, recompute=False), _plan(4096, 5, recompute=False, held_bytes=QUACK_BYTES)
    margin = recompute_auto_margin_bytes()
    assert head[0] and not plan_has_room(head, margin)
    assert held[0] and not plan_has_room(held, margin) and held[2] - held[1] < GIB
    assert _plan(4096, 5, recompute=True)[0]


class _Layer:
    """The gate's view of a layer: the recompute switches and the hybrid path they take over."""

    def __init__(self, quack_bytes=QUACK_BYTES_PER_LAYER):
        self._recompute_expert_act = False
        self._quack_active = quack_bytes > 0
        self._bytes = quack_bytes
        self._before = False

    def expert_act_recompute_blocker(self):
        return None

    def expert_quack_saved_bytes(self):
        return self._bytes if self._quack_active else 0

    def enable_expert_act_recompute(self):
        self._recompute_expert_act = True
        self._before, self._quack_active = self._quack_active, False

    def disable_expert_act_recompute(self):
        self._recompute_expert_act = False
        self._quack_active = self._before


def _decide(width, rows, layers):
    def plan(ep_config, layers):
        return placement_memory_plan(
            width,
            rows,
            TOTAL,
            0,
            OUTSIDE,
            0,
            fused_head=True,
            lpt=True,
            recompute=all(layer._recompute_expert_act for layer in layers),
            held_bytes=sum(_quack_saved_bytes(layer) for layer in layers),
        )

    trainer = SimpleNamespace(_expert_placement_memory_plan=plan)
    first = plan(None, layers)
    return DistributedTrainerMixin._decide_expert_act_recompute(
        cast(DistributedTrainerMixin, trainer), cast(EPConfig, None), layers, first, first[0]
    )


def test_auto_keeps_the_hybrid_path_where_the_gate_admits_with_room():
    layers = [_Layer() for _ in range(24)]
    plan, engage, why = _decide(8192, 2, layers)
    assert engage and why.startswith("off, auto")
    assert all(layer._quack_active and not layer._recompute_expert_act for layer in layers)
    assert plan[1] / GIB == pytest.approx(115.3, abs=0.1)


def test_auto_turns_the_recompute_on_where_the_hybrid_weights_use_the_room_and_the_hybrid_path_goes_off():
    layers = [_Layer() for _ in range(24)]
    plan, engage, why = _decide(4096, 5, layers)
    assert engage and why.startswith("ON, auto")
    assert all(layer._recompute_expert_act and not layer._quack_active for layer in layers)
    assert plan[1] / GIB == pytest.approx(121.2, abs=0.1)


def test_a_point_the_credit_cannot_admit_gives_the_hybrid_path_back():
    layers = [_Layer() for _ in range(24)]
    plan, engage, why = _decide(32768, 1, layers)
    assert not engage and why == "off, auto: the gate refuses this point even with it"
    assert all(layer._quack_active and not layer._recompute_expert_act for layer in layers)


def test_a_run_with_the_switch_off_prices_the_gate_exactly_as_c1_does():
    layers = [_Layer(quack_bytes=0) for _ in range(24)]
    assert _decide(4096, 5, layers)[0][1] / GIB == pytest.approx(121.2, abs=0.1)
    assert ENV == "HALO_EP_QUACK_GEMM"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
