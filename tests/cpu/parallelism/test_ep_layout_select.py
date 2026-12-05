"""The GPT-OSS 20B expert layout selector: which layout each shape resolves to on the 8x H200 card, the edge it refuses
at, the same answer on every rank, an audit over off-sweep and short shapes, and the stock path with the switch off."""

from __future__ import annotations

import types
from unittest.mock import patch

import pytest

from halo.configs import parallelism_arguments as pa
from halo.configs.parallelism_arguments import ParallelismArguments, parallelism_config_from_args
from halo.distributed.expert_parallel import layout_select as ls
from halo.distributed.expert_parallel.layout_select import (
    ENV_LAYOUT,
    LayoutDecision,
    ep1_reserved_bytes,
    requested_layout,
    select_layout,
)
from halo.model_loading.parallel import loader
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.parallelism import simulated_world

GIB = 1024**3
CARD = 143771 * 1024**2  # the 8x H200 node's reported total, 140.40 GiB; the limit is 133.38 GiB
LIMIT = CARD * 95 // 100
_PROFILE = {
    "model": "openai/gpt-oss-20b",
    "world_size": 8,
    "ep_size": 8,
    "other_axes": False,
    "use_peft": False,
    "checkpointing": False,
    "rows_per_example": 1,
    "fp32": False,
    "frozen_or_lora": False,
    "shard_ep1_experts": True,
    "fsdp_flags": False,
    "grouped_and_lazy": True,
    "lowp": False,
    "fused_head": True,
}
# The kit's twelve points as sequence x batch (max resolved on the base: 16, 8, 5, 2 and 1 on the H200 reading), the
# layout the selector gives each on the 8x H200 card, and the tokens a rank they carry.
_KIT_POINTS = (
    (1024, 1, "config"),
    (2048, 1, "config"),
    (4096, 1, "ep1"),
    (8192, 1, "ep1"),
    (16384, 1, "ep1z3"),
    (32768, 1, "config"),
    (1024, 16, "ep1z3"),
    (2048, 8, "ep1z3"),
    (4096, 5, "config"),
    (8192, 2, "ep1z3"),
)


def _auto(tokens, total=CARD, **profile):
    return select_layout("auto", {**_PROFILE, **profile}, tokens=tokens, total=total)


@pytest.mark.parametrize(("width", "batch", "layout"), _KIT_POINTS)
def test_the_kit_points_resolve_to_the_layouts_the_memory_line_gives(width, batch, layout):
    decision = _auto(width * batch)
    assert decision.layout == layout, (width, batch, decision)
    if decision.changed:
        margin = 16 if decision.zero3 else 8
        assert decision.predicted + margin * GIB <= decision.limit == LIMIT


def test_the_line_goes_through_the_b300_anchor():
    """116.3 GiB allocated at 16,384 tokens a rank, less the 16 percent of the card the reserve adds."""
    reserved = ep1_reserved_bytes(16384, CARD)
    assert abs((reserved - CARD * 16 // 100) / GIB - 116.3) < 0.01
    assert ep1_reserved_bytes(16384, CARD, fused_head=False) > reserved + 14 * GIB
    assert ep1_reserved_bytes(16384, CARD, zero3=True) == reserved - 28 * GIB


def test_ep1_zero2_is_refused_where_it_sits_within_the_margin_of_the_limit():
    """16,384 tokens a rank is 138.8 GiB reserved under ZeRO-2 on the H200, over the 133.4 GiB limit: the point goes
    to ZeRO-3 or stays, never to ep1 under ZeRO-2."""
    assert ep1_reserved_bytes(16384, CARD) > LIMIT
    assert select_layout("auto", _PROFILE, tokens=16384, total=CARD).layout == "ep1z3"
    # The last token count ep1 keeps its 8 GiB: one more token a rank is refused for ZeRO-2.
    edge = max(t for t in range(4096, 40000) if ep1_reserved_bytes(t, CARD) + 8 * GIB <= LIMIT)
    assert 12288 <= edge < 13000, "4096x3 at 12,288 tokens is still 8.2 GiB inside the limit"
    assert _auto(edge).layout == "ep1"
    assert _auto(edge + 1).layout != "ep1"


def test_ep1_zero3_is_refused_within_sixteen_gib_of_the_limit():
    edge = max(t for t in range(4096, 40000) if ep1_reserved_bytes(t, CARD, zero3=True) + 16 * GIB <= LIMIT)
    assert 16384 < edge < 20480, "4096x5 at 20,480 tokens must keep the stock layout"
    assert _auto(edge).layout == "ep1z3"
    assert _auto(edge + 1).layout == "config"


def test_a_smaller_card_refuses_what_a_bigger_one_takes():
    smaller = 80 * GIB
    assert _auto(8192, total=smaller).layout == "config"
    assert _auto(8192, total=CARD).layout == "ep1"


def test_the_weight_traffic_floor_keeps_short_points_on_the_config():
    below = ls._MIN_TOKENS_PER_RANK - 1
    assert _auto(below).layout == "config"
    assert _auto(ls._MIN_TOKENS_PER_RANK).layout == "ep1"


def test_peak_is_nondecreasing_in_tokens_and_each_layout_holds_one_interval():
    tokens = range(1, 70000, 7)
    reserved = [ep1_reserved_bytes(t, CARD) for t in tokens]
    assert reserved == sorted(reserved)
    spans = {}
    for layout in ("ep1", "ep1z3"):
        chosen = [t for t in tokens if _auto(t).layout == layout]
        assert chosen, layout
        assert chosen == [t for t in tokens if chosen[0] <= t <= chosen[-1]], layout
        spans[layout] = (chosen[0], chosen[-1])
    assert spans["ep1"][1] < spans["ep1z3"][0]


# The audit: shorts, odd lengths, batches the kit's max probe can land on, and tokens a rank off the sweep.
_AUDIT_WIDTHS = (
    *(1, 2, 3, 5, 7, 100, 513, 1000, 1023, 1025, 2047, 2880, 3000),
    *(4095, 5120, 6144, 7777, 12345, 16385, 40000, 65535),
)
_AUDIT_BATCHES = (1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 32)


@pytest.mark.parametrize("width", _AUDIT_WIDTHS)
@pytest.mark.parametrize("batch", _AUDIT_BATCHES)
def test_every_shape_resolves_to_a_layout_the_memory_model_fits_and_never_raises(width, batch):
    decision = _auto(width * batch)
    assert isinstance(decision, LayoutDecision)
    assert decision.layout in ("config", "ep1", "ep1z3")
    if decision.changed:
        assert decision.predicted + 8 * GIB <= decision.limit
        assert width * batch >= ls._MIN_TOKENS_PER_RANK
    else:
        assert decision.reason


@pytest.mark.parametrize("tokens", [0, -1, 1, 2, 3])
def test_empty_and_one_to_three_token_ranks_keep_the_config_in_auto(tokens):
    assert _auto(tokens).layout == "config"


@pytest.mark.parametrize("total", [0, -5])
def test_an_unknown_card_keeps_the_config_in_auto(total):
    assert _auto(8192, total=total).layout == "config"


@pytest.mark.parametrize(
    "override",
    [
        {"model": "Qwen/Qwen3-8B"},
        {"world_size": 4},
        {"ep_size": 2},
        {"other_axes": True},
        {"use_peft": True},
        {"checkpointing": True},
        {"rows_per_example": 2},
        {"fp32": True},
        {"frozen_or_lora": True},
        {"shard_ep1_experts": False},
        {"fsdp_flags": True},
        {"grouped_and_lazy": False},
        {"lowp": True},
    ],
)
def test_a_run_without_a_profile_keeps_the_config_in_auto_and_a_forced_layout_raises(override):
    profile = {**_PROFILE, **override}
    decision = select_layout("auto", profile, tokens=8192, total=CARD)
    assert decision.layout == "config" and "no ep1 profile" in decision.reason
    for mode in ("ep1", "ep1z3"):
        with pytest.raises(ValueError, match="cannot apply"):
            select_layout(mode, profile, tokens=8192, total=CARD)


@pytest.mark.parametrize("name", ["openai/gpt-oss-20b", "unsloth/gpt-oss-20b-BF16", "/local/GPT-OSS-20B"])
def test_the_profile_names_the_twenty_billion_release_by_its_last_path_segment(name):
    assert _auto(8192, model=name).layout == "ep1"
    assert _auto(8192, model="openai/gpt-oss-120b").layout == "config"


def test_a_forced_layout_skips_the_fit_and_the_floor_and_reports_the_prediction():
    low = select_layout("ep1", _PROFILE, tokens=1024, total=CARD)
    assert low.layout == "ep1" and low.predicted > 0
    over = select_layout("ep1", _PROFILE, tokens=32768, total=CARD)
    assert over.layout == "ep1" and over.predicted > over.limit
    assert select_layout("ep1z3", _PROFILE, tokens=8192, total=CARD).zero3
    with pytest.raises(ValueError, match="max_length"):
        select_layout("ep1", _PROFILE, tokens=0, total=CARD)


def test_the_selector_is_a_pure_function_of_its_inputs():
    results = {_auto(t).layout for t in (16384,) * 50}
    assert results == {"ep1z3"}


def test_the_environment_switch(monkeypatch):
    monkeypatch.delenv(ENV_LAYOUT, raising=False)
    assert requested_layout() == "ep8"
    for value, expected in (("", "ep8"), ("EP8", "ep8"), (" auto ", "auto"), ("ep1", "ep1"), ("ep1z3", "ep1z3")):
        monkeypatch.setenv(ENV_LAYOUT, value)
        assert requested_layout() == expected
    monkeypatch.setenv(ENV_LAYOUT, "ep4")
    with pytest.raises(ValueError, match="HALO_EP_LAYOUT"):
        requested_layout()


# Through the config builder the row's script uses.
def _row(width, batch):
    args = ParallelismArguments(expert_parallel_size=8, ep_scope="node", ep_lazy_loading=True, use_grouped_gemm=True)
    training = types.SimpleNamespace(
        max_length=width, per_device_train_batch_size=batch, gradient_checkpointing=False, use_liger_kernel=True
    )
    model = types.SimpleNamespace(model_name_or_path="openai/gpt-oss-20b", use_peft=False)
    return args, training, model


def _build(width, batch, rank=0, total=CARD, **kwargs):
    args, training, model = _row(width, batch)
    with (
        simulated_world(world_size=8, gpus_per_node=8, rank=rank),
        patch.object(pa, "_device_total_bytes", lambda: total),
        patch.object(pa, "get_global_world_size", lambda: 8),
    ):
        return parallelism_config_from_args(
            args, trainer_cls=DistributedSFTTrainer, training_config=training, model_config=model, **kwargs
        )


def test_with_the_switch_off_the_config_is_the_row_s_ep8_and_nothing_collective_runs(monkeypatch):
    monkeypatch.delenv(ENV_LAYOUT, raising=False)
    with patch.object(pa, "rank_consensus", side_effect=AssertionError("collective on the stock path")):
        for width, batch, _ in _KIT_POINTS:
            built = _build(width, batch)
            assert (built.ep_size, built.ep_group_size, built.fsdp_reshard_after_forward) == (8, 8, False)
            assert built.ep1_lazy_load is False and built.has_ep_group


@pytest.mark.parametrize("value", ["ep8", "EP8", ""])
def test_ep8_spelled_out_is_the_stock_path_too(monkeypatch, value):
    monkeypatch.setenv(ENV_LAYOUT, value)
    assert _build(8192, 2).ep_size == 8


@pytest.mark.parametrize(("width", "batch", "layout"), _KIT_POINTS)
def test_auto_builds_the_config_each_kit_point_resolves_to(monkeypatch, width, batch, layout):
    monkeypatch.setenv(ENV_LAYOUT, "auto")
    built = _build(width, batch)
    if layout == "config":
        assert (built.ep_size, built.ep_group_size, built.ep1_lazy_load) == (8, 8, False)
        assert built.has_ep_group and not built.experts_fsdp_managed
    else:
        assert (built.ep_size, built.ep_group_size, built.data_parallel_size) == (1, 1, 8)
        assert built.experts_fsdp_managed and not built.has_ep_group and built.ep_scope == "node"
        assert built.fsdp_reshard_after_forward is (layout == "ep1z3")
        assert built.ep1_lazy_load is True


@pytest.mark.parametrize(("width", "batch", "layout"), _KIT_POINTS)
def test_every_rank_builds_the_same_layout(monkeypatch, width, batch, layout):
    monkeypatch.setenv(ENV_LAYOUT, "auto")
    configs = (_build(width, batch, rank=rank) for rank in range(8))
    built = {(c.ep_size, c.fsdp_reshard_after_forward, c.ep1_lazy_load) for c in configs}
    assert len(built) == 1


def test_ranks_that_disagree_on_the_layout_all_fall_back_to_the_config(monkeypatch):
    monkeypatch.setenv(ENV_LAYOUT, "auto")
    # No rank failed its check, then one rank of the eight did not choose ep1.
    verdicts = iter(
        [
            types.SimpleNamespace(all_ok=True, any_ok=True),
            types.SimpleNamespace(all_ok=False, any_ok=True),
            types.SimpleNamespace(all_ok=False, any_ok=True),
        ]
    )
    with patch.object(pa, "rank_consensus", side_effect=lambda ok: next(verdicts)):
        built = _build(8192, 2)
    assert (built.ep_size, built.ep1_lazy_load) == (8, False)


def test_a_forced_layout_that_has_no_profile_raises_before_any_model_loads(monkeypatch):
    monkeypatch.setenv(ENV_LAYOUT, "ep1")
    args, training, model = _row(8192, 2)
    model.model_name_or_path = "openai/gpt-oss-120b"
    with simulated_world(world_size=8, gpus_per_node=8), patch.object(pa, "_device_total_bytes", lambda: CARD):
        with pytest.raises(ValueError, match="not gpt-oss-20b"):
            parallelism_config_from_args(
                args, trainer_cls=DistributedSFTTrainer, training_config=training, model_config=model
            )


def test_without_a_model_config_the_builder_keeps_its_old_contract(monkeypatch):
    monkeypatch.setenv(ENV_LAYOUT, "auto")
    args, training, _ = _row(8192, 2)
    with simulated_world(world_size=8, gpus_per_node=8):
        built = parallelism_config_from_args(args, trainer_cls=DistributedSFTTrainer, training_config=training)
    assert built.ep_size == 8


@pytest.mark.parametrize("width", _AUDIT_WIDTHS)
@pytest.mark.parametrize("batch", (1, 3, 7, 12))
def test_the_builder_never_fails_on_an_off_sweep_shape(monkeypatch, width, batch):
    monkeypatch.setenv(ENV_LAYOUT, "auto")
    built = _build(width, batch)
    assert built.ep_size in (1, 8) and built.data_parallel_size == 8


def test_an_ep1_choice_reads_the_checkpoint_through_the_lazy_loader():
    """The release is MXFP4: a whole-model load decodes it on every rank (855 s against 5 s lazily)."""
    for flag, wraps, routed in ((True, True, True), (False, True, False), (True, False, False)):
        pc = types.SimpleNamespace(
            is_pp_mode=False,
            is_tp_mode=False,
            is_cp_mode=False,
            has_ep_group=False,
            ep1_lazy_load=flag,
            ep_size=1,
            ep_scope="node",
        )
        calls = []
        with (
            patch.object(loader, "uses_attention_only_tp", return_value=False),
            patch.object(loader, "load_ep_model", side_effect=lambda *a, **k: calls.append("ep")),
            patch.object(loader, "_load_undistributed_model", side_effect=lambda *a, **k: calls.append("whole")),
            patch.object(loader, "is_global_main_process", return_value=False),
        ):
            loader._dispatch_model_loading(
                types.SimpleNamespace(random_init_seed=None, revision=None),
                pc,
                None,
                types.SimpleNamespace(),
                None,
                attn_implementation="sdpa",
                trust_remote_code=False,
                quantization_config=None,
                preserve_checkpoint_precision=False,
                wraps_experts=wraps,
                model_kwargs={},
            )
        assert calls == (["ep"] if routed else ["whole"]), (flag, wraps)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
