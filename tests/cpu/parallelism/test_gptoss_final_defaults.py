"""The final gpt-oss head runs the measured winners with no env set: LPT placement, the gate priced with their credits,
the expert activation recompute decided by the gate, the Hopper AdamW lift on, the layout selector off. Every default is
still one env away from its control, and the gate table at the kit's points is pinned here."""

import random
from types import SimpleNamespace
from typing import cast

import pytest
import torch

from halo.distributed.expert_parallel import placement as placement_module
from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.layout_select import ENV_LAYOUT, requested_layout
from halo.distributed.expert_parallel.moe_layer import layer as layer_module
from halo.distributed.expert_parallel.placement import (
    ENV_FIT,
    ENV_RECOMPUTE_AUTO_MARGIN,
    ENV_RECOMPUTE_EXPERT_ACT,
    place_greedily,
    place_lpt,
    placement_fit,
    placement_memory_plan,
    plan_has_room,
    rank_loads,
    recompute_auto_margin_bytes,
    recompute_expert_act_mode,
)
from halo.model_loading.liger.cross_entropy import ROWS_GATHER_ENV, rows_gather_mode
from halo.optimizers import adamw_bf16
from halo.trainers.distributed_trainer import DistributedTrainerMixin

GIB = 1024**3
# The Modal H200 of the lab pair: the logged limit is 142,617,336,217 bytes, 95 percent of this total (139.81 GiB).
TOTAL = 150_123_511_808
# External plus exchange terms, 3.78 GiB: the logged 129,334,881,812 bytes at 8192x2 less the head line there.
OUTSIDE = 4_061_265_920
LIMIT = TOTAL * 95 // 100

ENV_NAMES = (
    ENV_FIT,
    ENV_LAYOUT,
    ROWS_GATHER_ENV,
    placement_module.ENV_GATE_CREDIT,
    placement_module.ENV_SLOT_CACHE,
    ENV_RECOMPUTE_EXPERT_ACT,
    ENV_RECOMPUTE_AUTO_MARGIN,
    adamw_bf16._HOPPER_MULTI_TENSOR_ENV,
    adamw_bf16._MULTI_TENSOR_ENV,
)


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


def _plan(width, rows, *, lpt, recompute):
    return placement_memory_plan(width, rows, TOTAL, 0, OUTSIDE, 0, fused_head=True, lpt=lpt, recompute=recompute)


def test_every_switch_reads_the_final_default_when_unset():
    assert placement_fit() == "lpt"
    assert recompute_expert_act_mode() == "auto"
    assert requested_layout() == "ep8"
    assert rows_gather_mode() == "auto"
    assert recompute_auto_margin_bytes() == 5 * GIB
    assert placement_module.placement_warmup_steps() == 0


@pytest.mark.parametrize(
    "value,mode",
    [("auto", "auto"), ("1", "on"), ("true", "on"), ("ON", "on"), ("0", "off"), ("off", "off"), (" Auto ", "auto")],
)
def test_the_recompute_knob_reads_auto_one_or_zero(monkeypatch, value, mode):
    monkeypatch.setenv(ENV_RECOMPUTE_EXPERT_ACT, value)
    assert recompute_expert_act_mode() == mode


def test_an_unknown_recompute_value_warns_once_and_reads_auto(monkeypatch, caplog):
    placement_module._warned_modes.clear()
    monkeypatch.setenv(ENV_RECOMPUTE_EXPERT_ACT, "maybe")
    with caplog.at_level("WARNING", logger=placement_module.logger.name):
        assert recompute_expert_act_mode() == "auto"
        assert recompute_expert_act_mode() == "auto"
    assert sum(ENV_RECOMPUTE_EXPERT_ACT in r.getMessage() for r in caplog.records) == 1


def test_each_default_has_its_control_one_env_away(monkeypatch):
    monkeypatch.setenv(ENV_FIT, "greedy")
    assert placement_fit() == "greedy"
    monkeypatch.setenv(ENV_LAYOUT, "ep1z3")
    assert requested_layout() == "ep1z3"
    monkeypatch.setenv(ENV_RECOMPUTE_AUTO_MARGIN, "0")
    assert recompute_auto_margin_bytes() == 0


def test_the_credits_are_80_percent_of_the_measured_peaks():
    """93.6, 83.4 and 75.3 GiB peak allocated at 16,384 tokens a rank, Modal pair 20261205-062834 (summary table)."""
    assert pytest.approx(0.8 * 10.2 / 16) == placement_module._LPT_PLACEMENT_SAVED_GIB_PER_1K_TOKENS
    assert pytest.approx(0.8 * 8.1 / 16) == placement_module._RECOMPUTE_SAVED_GIB_PER_1K_TOKENS


def test_the_gate_line_is_the_head_line_less_each_credit_that_applies():
    per_1k = placement_module._HEAD_GIB_PER_1K_TOKENS - placement_module._FUSED_HEAD_GIB_SAVED_PER_1K_TOKENS
    lpt, recompute = (
        placement_module._LPT_PLACEMENT_SAVED_GIB_PER_1K_TOKENS,
        placement_module._RECOMPUTE_SAVED_GIB_PER_1K_TOKENS,
    )
    for tokens in (1024, 8192, 20480, 49152):
        for use_lpt, use_recompute in ((False, False), (True, False), (False, True), (True, True)):
            slope = per_1k - lpt * use_lpt - recompute * use_recompute
            expected = int((placement_module._HEAD_FIXED_GIB + slope * tokens / 1024) * GIB) + TOTAL * 16 // 100
            got = placement_module._head_reserved_bytes(tokens, TOTAL, True, lpt=use_lpt, recompute=use_recompute)
            assert got == expected


def test_the_gate_function_alone_is_the_head_line_so_the_old_gate_tests_keep_their_meaning():
    for tokens in (1024, 16384, 32768):
        assert placement_module._head_reserved_bytes(tokens, TOTAL, True) == placement_module._head_reserved_bytes(
            tokens, TOTAL, True, lpt=False, recompute=False
        )


# (width, rows, tokens a rank, predicted GiB on the head line, with LPT, with LPT and recompute, admitted by each, auto)
KIT_POINTS = [
    (1024, 1, (49.2, 48.7, 48.3), (True, True, True), "off"),
    (2048, 1, (54.0, 52.9, 52.1), (True, True, True), "off"),
    (4096, 1, (63.5, 61.4, 59.8), (True, True, True), "off"),
    (8192, 1, (82.5, 78.4, 75.1), (True, True, True), "off"),
    (16384, 1, (120.5, 112.3, 105.8), (True, True, True), "off"),
    (32768, 1, (196.5, 180.1, 167.2), (False, False, False), "refused"),
    (1024, 16, (120.5, 112.3, 105.8), (True, True, True), "off"),
    (2048, 8, (120.5, 112.3, 105.8), (True, True, True), "off"),
    (4096, 5, (139.5, 129.3, 121.2), (False, True, True), "on"),
    (8192, 2, (120.5, 112.3, 105.8), (True, True, True), "off"),
]


@pytest.mark.parametrize("width,rows,predicted,admitted,auto", KIT_POINTS, ids=lambda v: str(v))
def test_the_gate_table_at_every_kit_point(width, rows, predicted, admitted, auto):
    plans = [_plan(width, rows, lpt=False, recompute=False), _plan(width, rows, lpt=True, recompute=False)]
    plans.append(_plan(width, rows, lpt=True, recompute=True))
    assert [p[0] for p in plans] == list(admitted)
    for plan, expected in zip(plans, predicted, strict=True):
        assert plan[1] / GIB == pytest.approx(expected, abs=0.06)
        assert plan[2] == LIMIT
    roomy = plan_has_room(plans[1], recompute_auto_margin_bytes())
    decided = "off" if roomy else ("on" if plans[2][0] else "refused")
    assert decided == auto


def test_8192x2_on_the_head_line_reproduces_the_logged_prediction():
    """The lab pair's logs read predicted device peak=129334881812 bytes at 8192x2 under the greedy table."""
    assert _plan(8192, 2, lpt=False, recompute=False)[1] == 129_334_881_812


def test_4096x5_is_where_the_gate_would_otherwise_refuse_and_32768x1_stays_refused():
    assert not _plan(4096, 5, lpt=False, recompute=False)[0]
    assert _plan(4096, 5, lpt=True, recompute=True)[0]
    assert not _plan(32768, 1, lpt=True, recompute=True)[0]


def test_a_measured_peak_stays_under_the_credited_prediction_at_4096x5():
    """Modal launch 14: LPT with recompute at 4096x5 held 87.8 GiB allocated and 107.5 reserved, and the gate with its
    credits predicts 121.2 GiB of device pressure there, so the credits are not above what was measured."""
    credited = _plan(4096, 5, lpt=True, recompute=True)[1] / GIB
    assert credited > 107.5 + 3.78 and credited > 87.8


class _Layer:
    def __init__(self, blocker=None):
        self._recompute_expert_act = False
        self._blocker = blocker
        self.warmed = True

    def expert_act_recompute_blocker(self):
        return self._blocker

    def enable_expert_act_recompute(self):
        self._recompute_expert_act = True
        self.warmed = False

    def disable_expert_act_recompute(self):
        self._recompute_expert_act = False


def _trainer(width, rows, total=TOTAL):
    def plan(ep_config, layers):
        recompute = all(getattr(layer, "_recompute_expert_act", False) for layer in layers)
        return placement_memory_plan(width, rows, total, 0, OUTSIDE, 0, fused_head=True, lpt=True, recompute=recompute)

    return SimpleNamespace(_expert_placement_memory_plan=plan)


def _decide(width, rows, layers, total=TOTAL):
    trainer = _trainer(width, rows, total)
    plan = trainer._expert_placement_memory_plan(None, layers)
    return DistributedTrainerMixin._decide_expert_act_recompute(
        cast(DistributedTrainerMixin, trainer),
        cast(EPConfig, None),
        layers,
        plan,
        plan[0],  # type: ignore[arg-type]
    )


def test_auto_leaves_the_recompute_off_where_the_gate_admits_with_room():
    layers = [_Layer() for _ in range(3)]
    plan, engage, why = _decide(8192, 2, layers)
    assert engage and not any(layer._recompute_expert_act for layer in layers)
    assert why.startswith("off, auto") and "5 GiB to spare" in why


def test_auto_turns_it_on_where_the_gate_admits_with_under_the_margin():
    layers = [_Layer() for _ in range(3)]
    plan, engage, why = _decide(4096, 5, layers)
    assert engage and all(layer._recompute_expert_act and not layer.warmed for layer in layers)
    assert why.startswith("ON, auto") and "admits with under 5 GiB" in why
    assert plan[1] / GIB == pytest.approx(121.2, abs=0.1)


def test_auto_turns_it_on_where_the_gate_would_refuse_and_the_credit_admits(monkeypatch):
    monkeypatch.setenv(ENV_RECOMPUTE_AUTO_MARGIN, "0")
    layers = [_Layer() for _ in range(3)]
    plan, engage, why = _decide(4096, 5, layers, total=int(TOTAL * 0.935))
    assert engage and all(layer._recompute_expert_act for layer in layers)
    assert "refuses this point" in why


def test_auto_keeps_the_stock_path_where_even_the_credit_refuses():
    layers = [_Layer() for _ in range(3)]
    plan, engage, why = _decide(32768, 1, layers)
    assert not engage and not any(layer._recompute_expert_act for layer in layers)
    assert why == "off, auto: the gate refuses this point even with it"


def test_auto_leaves_layers_that_cannot_run_it_alone():
    layers = [_Layer(), _Layer("a low precision expert compute")]
    plan, engage, why = _decide(4096, 5, layers)
    assert engage and not any(layer._recompute_expert_act for layer in layers)
    assert why == "off, auto: these layers cannot run it"


@pytest.mark.parametrize("value,fragment", [("0", "the knob is 0"), ("1", "the knob is 1 but")])
def test_an_explicit_knob_is_never_overridden_by_the_gate(monkeypatch, value, fragment):
    monkeypatch.setenv(ENV_RECOMPUTE_EXPERT_ACT, value)
    layers = [_Layer() for _ in range(3)]
    plan, engage, why = _decide(4096, 5, layers)
    assert not any(layer._recompute_expert_act for layer in layers)
    assert fragment in why


def test_a_knob_that_built_the_layers_on_is_reported_on_and_priced_with_the_credit():
    layers = [_Layer() for _ in range(3)]
    for layer in layers:
        layer._recompute_expert_act = True
    plan, engage, why = _decide(4096, 5, layers)
    assert engage and why == "ON, the knob is 1"


def test_the_slot_table_is_copied_on_every_call_by_default():
    placement = placement_module.ExpertPlacement((0, 3, 5, 7, 1, 2, 4, 6), 2)
    placement.slot_ids(torch.tensor([[1, 2]]))
    assert placement._slots_on == {}


@pytest.mark.parametrize("major_minor", [(9, 0), (10, 0), (10, 3)], ids=["sm90", "sm100", "sm103"])
def test_hopper_and_blackwell_step_many_tensors_a_launch_by_default(monkeypatch, major_minor):
    adamw_bf16._tensors_per_launch.cache_clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: major_minor)
    assert adamw_bf16._tensors_per_launch(torch.device("cuda", 0)) == adamw_bf16._MAX_TENSORS_PER_LAUNCH
    adamw_bf16._tensors_per_launch.cache_clear()


def test_other_gpus_keep_one_tensor_a_launch(monkeypatch):
    adamw_bf16._tensors_per_launch.cache_clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 0))
    assert adamw_bf16._tensors_per_launch(torch.device("cuda", 0)) == 1
    adamw_bf16._tensors_per_launch.cache_clear()


@pytest.mark.parametrize("env", [adamw_bf16._HOPPER_MULTI_TENSOR_ENV, adamw_bf16._MULTI_TENSOR_ENV])
def test_the_hopper_lift_turns_off_with_its_env_and_the_all_gpu_env(monkeypatch, env):
    adamw_bf16._tensors_per_launch.cache_clear()
    monkeypatch.setenv(env, "0")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    assert adamw_bf16._tensors_per_launch(torch.device("cuda", 0)) == 1
    adamw_bf16._tensors_per_launch.cache_clear()


class _FakeEPLayer:
    def __init__(self, loads):
        self._placement, self._placement_loads = None, torch.tensor(loads)
        self.ep_size, self.num_experts = 8, 32
        self.ep_config = SimpleNamespace(dispatch_ep_group=object(), dp_scope_group=object())
        self.rows = None

    def parameters(self):
        return iter([torch.zeros(1)])

    def apply_placement(self, placement, optimizer):
        self.rows = tuple(placement._row.tolist())


def _fit(monkeypatch, counts):
    monkeypatch.setattr(layer_module.dist, "all_reduce", lambda tensor, group=None: tensor)
    layers = [_FakeEPLayer(c) for c in counts]
    layer_module.finalize_expert_placement(layers, None)
    return [layer.rows for layer in layers]


def _counts():
    rng = random.Random(3)
    return [[float(rng.randint(1, 1000)) for _ in range(32)] for _ in range(6)]


def test_finalize_with_no_env_fits_lpt_with_the_load_carried_through_the_layers(monkeypatch):
    counts = _counts()
    carried, expected = [0.0] * 8, []
    for c in counts:
        row = place_lpt(c, 8, carried)
        expected.append(row)
        carried = [a + b for a, b in zip(carried, rank_loads(row, c, 8), strict=True)]
    assert _fit(monkeypatch, counts) == expected


def test_finalize_with_the_greedy_control_places_each_layer_alone(monkeypatch):
    monkeypatch.setenv(ENV_FIT, "greedy")
    counts = _counts()
    assert _fit(monkeypatch, counts) == [place_greedily(c, 8) for c in counts]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
