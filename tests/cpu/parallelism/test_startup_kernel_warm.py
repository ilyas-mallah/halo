#!/usr/bin/env python
"""Nemotron-H's startup kernel warm: the units read each Mamba mixer's geometry and parameter dtypes off the meta shell,
launch the fused mixer over zeros at a row layout and a packed layout, and the lazy loader runs them beside the weight
read and joins them before it returns."""

from __future__ import annotations

import pytest
import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, NemotronHConfig
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

import halo.model_loading.parallel.ep as ep_lazy_loader
import halo.model_loading.parallel.lazy_load as lazy_load
from halo.model_loading.parallel.ep import load_ep_model_lazy
from halo.models import kernel_warmups
from halo.models.families import nemotron_h
from halo.models.families.nemotron_h import apply_nemotron_h_patches, build_load_warm_units
from tests.common.models import TINY_NEMOTRON_H_CONFIG
from tests.common.nemotron_h import tiny_lightning_config, write_tiny_lightning_checkpoint
from tests.common.parallelism import stubbed_rank_ep_config

RUN_DTYPE = torch.bfloat16
CUDA = torch.device("cuda:0")


@pytest.fixture(scope="module", autouse=True)
def _patched():
    apply_nemotron_h_patches()


@pytest.fixture(scope="module")
def shell() -> nn.Module:
    mixer = nemotron_modeling.NemotronHMamba2Mixer(NemotronHConfig(**tiny_lightning_config()), layer_idx=0)
    return nn.ModuleDict({"mixer": mixer}).to(RUN_DTYPE)


def test_a_mixer_is_one_spec_at_the_run_dtype_and_two_where_a_master_stays_fp32(shell):
    plain = nemotron_h._mixer_warm_specs(shell, RUN_DTYPE, frozenset())
    assert len(plain) == 1
    mixer = shell["mixer"]
    assert plain[0].shape.heads == mixer.num_heads and plain[0].shape.head_dim == mixer.head_dim
    assert plain[0].shape.groups == mixer.n_groups and plain[0].shape.state == mixer.ssm_state_size
    assert plain[0].projected_width == mixer.in_proj.weight.shape[0]
    assert plain[0].taps == mixer.conv1d.weight.shape[-1]
    assert plain[0].keep is True and plain[0].dtype == RUN_DTYPE
    assert plain[0].parameter_dtypes == (RUN_DTYPE,) * 5

    masters = nemotron_h._mixer_warm_specs(shell, RUN_DTYPE, frozenset({"mixer.D", "mixer.conv1d.bias"}))
    assert {spec.parameter_dtypes for spec in masters} == {
        (RUN_DTYPE, torch.float32, RUN_DTYPE, torch.float32, RUN_DTYPE),
        (RUN_DTYPE,) * 5,
    }


def test_a_bias_less_conv_carries_no_bias_dtype(shell):
    mixer = shell["mixer"]
    bias = mixer.conv1d.bias
    mixer.conv1d.bias = None
    try:
        (spec,) = nemotron_h._mixer_warm_specs(shell, RUN_DTYPE, frozenset())
    finally:
        mixer.conv1d.bias = bias
    assert spec.parameter_dtypes[1] is None


def test_the_unit_launches_the_fused_mixer_at_a_row_layout_and_a_packed_layout(shell, monkeypatch):
    launches, layouts = [], []

    def fake_layout(batch, length, cu_seqlens, cu_seqlens_cpu, device):
        layouts.append((batch, length, None if cu_seqlens is None else cu_seqlens_cpu.tolist()))
        return f"layout{len(layouts)}"

    def fake_mixer(
        projected, conv_weight, conv_bias, dt_bias, A, D, norm_weight, shape, limit, seq_idx, layout, mask, keep
    ):
        launches.append(
            (projected, conv_weight, conv_bias, dt_bias, A, D, norm_weight, shape, limit, seq_idx, layout, mask, keep)
        )
        return projected[..., : shape.inner] * 1

    monkeypatch.setattr(nemotron_h, "scan_layout", fake_layout)
    monkeypatch.setattr(nemotron_h, "mamba2_mixer", fake_mixer)
    (spec,) = nemotron_h._mixer_warm_specs(shell, RUN_DTYPE, frozenset())
    nemotron_h._warm_mamba_mixer(spec, torch.device("cpu"))

    tokens = nemotron_h._WARM_TOKENS
    assert layouts == [(1, tokens, None), (1, tokens, [0, tokens // 2, tokens])]
    row, packed = launches
    for (
        projected,
        conv_weight,
        conv_bias,
        dt_bias,
        A,
        D,
        norm_weight,
        shape,
        limit,
        seq_idx,
        layout,
        mask,
        keep,
    ) in launches:
        assert projected.shape == (1, tokens, spec.projected_width) and projected.dtype == RUN_DTYPE
        assert projected.grad is not None, "the backward did not run"
        assert conv_weight.shape == (shape.inner + 2 * shape.keys, spec.taps)
        assert conv_bias.shape == (shape.inner + 2 * shape.keys,)
        assert dt_bias.shape == D.shape == A.shape == (shape.heads,) and A.dtype == torch.float32
        assert norm_weight.shape == (shape.inner,)
        assert limit == spec.time_step_limit and mask is None and keep is spec.keep
        assert seq_idx.shape == (1, tokens) and seq_idx.dtype == torch.int64
    assert row[9].unique().tolist() == [0] and packed[9].unique().tolist() == [0, 1]
    assert (packed[9][0, : tokens // 2] == 0).all() and (packed[9][0, tokens // 2 :] == 1).all()
    assert (row[10], packed[10]) == ("layout1", "layout2")


def test_one_unit_per_spec_each_labelled_by_its_geometry(shell):
    units = build_load_warm_units(shell, RUN_DTYPE, frozenset({"mixer.D"}), CUDA)
    assert len(units) == 2
    mixer = shell["mixer"]
    assert all(f"{mixer.num_heads}x{mixer.head_dim}" in label for label, _ in units)
    assert len({label for label, _ in units}) == 2


def test_the_family_registers_its_units_with_the_load(shell):
    assert build_load_warm_units in kernel_warmups._load_overlap_builders


def test_the_lazy_loader_starts_the_warm_before_the_read_and_joins_it_after(tmp_path, monkeypatch):
    write_tiny_lightning_checkpoint(tmp_path)
    monkeypatch.setattr(ep_lazy_loader, "apply_ep_layers", lambda model, *a, **k: model)
    events: list[object] = []
    real_stream = lazy_load.stream_planned_weights

    class _Warm:
        def join(self):
            events.append("join")

    def start(model, dtype, keep_fp32, device):
        events.append(
            (
                "start",
                dtype,
                keep_fp32,
                device,
                sum(isinstance(m, nemotron_modeling.NemotronHMamba2Mixer) for m in model.modules()),
            )
        )
        assert next(model.parameters()).device.type == "meta", "the warm must start before any weight arrives"
        return _Warm()

    def stream(*args, **kwargs):
        events.append("stream")
        return real_stream(*args, **kwargs)

    monkeypatch.setattr(lazy_load, "start_load_overlap_warmups", start)
    monkeypatch.setattr(lazy_load, "stream_planned_weights", stream)
    E = TINY_NEMOTRON_H_CONFIG["n_routed_experts"]
    load_ep_model_lazy(
        str(tmp_path),
        stubbed_rank_ep_config(1, 1, 0, E),
        AutoConfig.from_pretrained(str(tmp_path)),
        dtype=RUN_DTYPE,
        trust_remote_code=False,
        model_class=AutoModelForCausalLM,
    )
    kinds = [event if isinstance(event, str) else event[0] for event in events]
    assert kinds == ["start", "stream", "join"]
    _, dtype, keep_fp32, device, mixers = events[0]
    assert dtype == RUN_DTYPE and isinstance(keep_fp32, frozenset) and device.type == "cpu" and mixers >= 1


def test_a_load_with_no_warm_started_joins_nothing(tmp_path, monkeypatch):
    write_tiny_lightning_checkpoint(tmp_path)
    monkeypatch.setattr(ep_lazy_loader, "apply_ep_layers", lambda model, *a, **k: model)
    monkeypatch.setattr(lazy_load, "start_load_overlap_warmups", lambda *a, **k: None)
    E = TINY_NEMOTRON_H_CONFIG["n_routed_experts"]
    model = load_ep_model_lazy(
        str(tmp_path),
        stubbed_rank_ep_config(1, 1, 0, E),
        AutoConfig.from_pretrained(str(tmp_path)),
        dtype=RUN_DTYPE,
        trust_remote_code=False,
        model_class=AutoModelForCausalLM,
    )
    assert next(model.parameters()).device.type != "meta"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
