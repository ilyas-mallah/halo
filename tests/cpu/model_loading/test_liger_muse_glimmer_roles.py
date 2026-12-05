#!/usr/bin/env python
"""Muse Glimmer's Liger roles: which classes and flags each role swaps, what the swapped norm hands its kernel, and that
the swaps compose in the real decoder layer. Liger's Triton kernels do not run on CPU, so a pure-torch function with the
kernel's formulas and signature stands in for the norm and the rotary; the kernels' numerics are in
``tests/gpu/kernels/test_liger_family_kernels.py``."""

from __future__ import annotations

import contextlib
import importlib
import logging

import liger_kernel.transformers.rms_norm as liger_rms_norm
import pytest
import torch
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig

import halo.model_loading.liger.fused_modules as fused_modules
import halo.model_loading.parallel.whole_model as whole_model
from halo.model_loading.liger import dispatch
from halo.model_loading.liger.family_specs import LigerFamilySpec
from tests.common.liger_appliers import liger_applier
from tests.common.models import TINY_MUSE_GLIMMER_TEXT_CONFIG
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

MODELING = "transformers.models.muse_glimmer.modeling_muse_glimmer"
NORM, MLP, ROPE = "MuseGlimmerTextCenteredRMSNorm", "MuseGlimmerTextMLP", "apply_rotary_pos_emb"
FLAGS = ("rms_norm", "swiglu", "rope")
SEED = 7


def _accumulation_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.promote_types(dtype, torch.float32)


class _ReferenceRMSNorm(torch.autograd.Function):
    """``LigerRMSNormFunction`` in the Gemma casting mode, transcribed from ``ops/rms_norm.py``: fp32 statistics and
    weight multiply, one cast back, a row's ``rstd`` saved, and the weight gradient summed over rows."""

    calls: list[tuple] = []

    @staticmethod
    def forward(ctx, x, weight, eps, offset, casting_mode, in_place, row_mode):
        _ReferenceRMSNorm.calls.append((tuple(weight.shape), eps, offset, casting_mode, in_place, row_mode))
        compute = _accumulation_dtype(x.dtype)
        xf = x.to(compute)
        rstd = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
        out = (xf * rstd) * (offset + weight.to(compute))
        ctx.save_for_backward(x, weight, rstd)
        ctx.offset = offset
        return out.to(x.dtype)

    @staticmethod
    def backward(ctx, dy):
        x, weight, rstd = ctx.saved_tensors
        compute = rstd.dtype
        xf, dyf = x.to(compute), dy.to(compute)
        m = dyf * (weight.to(compute) + ctx.offset)
        dx = rstd * m + rstd * (-(1 / x.shape[-1]) * rstd * rstd * (m * xf).sum(-1, keepdim=True) * xf)
        dw = (dyf * (xf * rstd)).reshape(-1, x.shape[-1]).sum(0)
        return dx.to(x.dtype), dw.to(weight.dtype), None, None, None, None, None


def _reference_rotary(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """The family's own rotary, standing in for ``liger_rotary_pos_emb`` and counting its calls."""
    _reference_rotary.calls += 1
    return _reference_rotary.eager(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)


@pytest.fixture
def glimmer_modeling(monkeypatch):
    """The modeling module with the three names the applier rebinds restored at teardown, since a class swap is
    process-wide, and the kernel stand-ins in place."""
    module = importlib.import_module(MODELING)
    _reference_rotary.eager = getattr(module, ROPE)
    for name in (NORM, MLP, ROPE):
        monkeypatch.setattr(module, name, getattr(module, name))
    monkeypatch.setattr(liger_rms_norm, "LigerRMSNormFunction", _ReferenceRMSNorm)
    monkeypatch.setattr(fused_modules, "liger_rotary_pos_emb", _reference_rotary)
    _ReferenceRMSNorm.calls.clear()
    _reference_rotary.calls = 0
    return module


def _apply(**flags) -> list[str]:
    applier = liger_applier("muse_glimmer")
    return applier(**{"cross_entropy": False, **dict.fromkeys(FLAGS, False), **flags})


def test_the_spec_declares_the_three_roles_and_turns_them_on_in_offline_grpo():
    spec = liger_applier("muse_glimmer").spec
    assert spec.rms_norm == (NORM,) and spec.rms_norm_casting_mode == "gemma" and spec.rms_norm_offset == 1.0
    assert spec.rms_norm_kernel == "liger"
    assert spec.glu_mlp == (MLP,) and spec.rope
    assert spec.offline_grpo_default == FLAGS
    assert set(liger_applier("muse_glimmer_text").spec.model_types) == {"muse_glimmer", "muse_glimmer_text"}


def test_a_default_role_the_spec_does_not_declare_is_refused():
    with pytest.raises(ValueError, match="without declaring that role"):
        LigerFamilySpec(model_types=("x",), modeling_module="m", offline_grpo_default=("rope",))


def test_the_applier_offers_the_three_flags_and_no_loss_the_head_cannot_take():
    parameters = liger_applier("muse_glimmer").defaults
    assert {name: parameters[name] for name in FLAGS} == dict.fromkeys(FLAGS, True)
    assert "fused_linear_cross_entropy" not in parameters, "the composite's own head scales and softcaps its logits"


@pytest.mark.parametrize("flag, swapped", [("rms_norm", {NORM}), ("swiglu", {MLP}), ("rope", {ROPE})])
def test_each_flag_swaps_only_its_own_role(glimmer_modeling, flag, swapped):
    originals = {name: getattr(glimmer_modeling, name) for name in (NORM, MLP, ROPE)}
    _apply(**{flag: True})
    changed = {name for name, original in originals.items() if getattr(glimmer_modeling, name) is not original}
    assert changed == swapped


def test_a_second_application_stacks_nothing(glimmer_modeling):
    _apply(rms_norm=True, swiglu=True)
    once = getattr(glimmer_modeling, NORM), getattr(glimmer_modeling, MLP)
    _apply(rms_norm=True, swiglu=True)
    assert (getattr(glimmer_modeling, NORM), getattr(glimmer_modeling, MLP)) == once


def test_the_default_flags_reach_the_applier_as_the_dispatch_builds_them():
    applier = liger_applier("muse_glimmer")
    default = {"cross_entropy": False, "rms_norm": True, "swiglu": True, "rope": True}
    assert dispatch._build_liger_config(applier, "muse_glimmer", default, frozenset(default), False) == default
    no_rope = {**default, "rope": False}
    built = dispatch._build_liger_config(
        applier, "muse_glimmer", no_rope, frozenset(k for k, v in no_rope.items() if v), False
    )
    assert built == no_rope


def _tiny_text_config(**overrides) -> MuseGlimmerTextConfig:
    return MuseGlimmerTextConfig(**{**TINY_MUSE_GLIMMER_TEXT_CONFIG, **overrides})


def test_the_swapped_norm_hands_the_kernel_the_offset_the_mode_and_its_own_epsilon(glimmer_modeling):
    config = _tiny_text_config(rms_norm_eps=1e-5, post_norm_eps=1e-8)
    original = getattr(glimmer_modeling, NORM)
    reference_keys = sorted(glimmer_modeling.MuseGlimmerTextDecoderLayer(config, 0).state_dict())
    _apply(rms_norm=True)
    layer = glimmer_modeling.MuseGlimmerTextDecoderLayer(config, 0)
    norms = {
        "input_layernorm": 1e-5,
        "pre_feedforward_layernorm": 1e-5,
        "post_attention_layernorm": 1e-8,
        "post_feedforward_layernorm": 1e-8,
    }
    for name, eps in norms.items():
        norm = getattr(layer, name)
        assert isinstance(norm, original) and type(norm).__name__ == NORM
        assert (norm.variance_epsilon, norm.offset, norm.casting_mode, norm.in_place) == (eps, 1.0, "gemma", False)
        assert norm.weight.requires_grad and not norm.weight.any(), "the zero-initialised `1 + w` weight is kept"
    assert layer.self_attn.qk_norm.__class__.__name__ == "MuseGlimmerRMSNorm"
    assert not hasattr(layer.self_attn.qk_norm, "offset"), "the weightless q/k norm stays eager"
    assert sorted(layer.state_dict()) == reference_keys, "the swap gained or lost a checkpoint key"


@pytest.mark.parametrize("dtype, tolerance", [(torch.float32, 1e-5), (torch.bfloat16, 2e-2)])
def test_the_swapped_norm_matches_the_eager_one_and_trains_its_weight(glimmer_modeling, dtype, tolerance):
    original = getattr(glimmer_modeling, NORM)
    _apply(rms_norm=True)
    swapped = getattr(glimmer_modeling, NORM)
    torch.manual_seed(SEED)
    reference = original(32, eps=1e-5).to(dtype)
    candidate = swapped(32, eps=1e-5).to(dtype)
    reference.weight.data.normal_(std=0.3)
    candidate.weight.data.copy_(reference.weight.data)
    x = torch.randn(3, 5, 32, dtype=dtype)
    dy = torch.randn(3, 5, 32, dtype=dtype)

    results = []
    for norm in (reference, candidate):
        xi = x.clone().requires_grad_(True)
        out = norm(xi)
        out.backward(dy)
        results.append((out.detach(), xi.grad, norm.weight.grad))
    assert _ReferenceRMSNorm.calls == [((32,), 1e-5, 1.0, "gemma", False, None)]
    for expected, got in zip(results[0], results[1], strict=True):
        assert got is not None and got.dtype == dtype
        assert torch.allclose(got.float(), expected.float(), rtol=tolerance, atol=tolerance)


def test_the_swapped_norm_passes_a_float64_gradient_check(glimmer_modeling):
    _apply(rms_norm=True)
    norm = getattr(glimmer_modeling, NORM)(16, eps=1e-5).double()
    norm.weight.data.normal_(std=0.3)
    x = torch.randn(2, 3, 16, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda x, w: _ReferenceRMSNorm.apply(x, w, 1e-5, 1.0, "gemma", False, None), (x, norm.weight)
    )
    assert torch.autograd.gradcheck(lambda x: norm(x), (x,))
    assert torch.autograd.gradcheck(
        lambda w: torch.func.functional_call(norm, {"weight": w}, (x.detach(),)), (norm.weight,)
    )


def test_the_swapped_mlp_runs_the_fused_combine_and_is_the_eager_mlp_where_no_kernel_runs(glimmer_modeling):
    config = _tiny_text_config()
    original = getattr(glimmer_modeling, MLP)
    _apply(swiglu=True)
    for dtype in (torch.float32, torch.bfloat16):
        torch.manual_seed(SEED)
        reference = original(config).to(dtype)
        candidate = getattr(glimmer_modeling, MLP)(config).to(dtype)
        candidate.load_state_dict(reference.state_dict())
        assert candidate._halo_glu_mul is not None, "the activation was not recognised as the fusable SiLU"
        x = torch.randn(2, 6, config.hidden_size, dtype=dtype)
        grads = []
        for mlp in (reference, candidate):
            xi = x.clone().requires_grad_(True)
            out = mlp(xi)
            out.float().pow(2).sum().backward()
            grads.append((out.detach(), xi.grad, mlp.gate_proj.weight.grad, mlp.up_proj.weight.grad))
        for expected, got in zip(*grads, strict=True):
            assert torch.equal(got, expected), "a CPU run takes the eager combine, so the swap must not move a bit"


def test_the_swaps_compose_in_the_decoder_and_the_rotary_reaches_every_roped_layer(glimmer_modeling):
    family = TINY_DENSE_FAMILIES["muse_glimmer"]
    input_ids = torch.randint(0, 1024, (2, 12), generator=torch.Generator().manual_seed(SEED))

    torch.manual_seed(SEED)
    reference = tiny_family_model(family)
    weights = {name: tensor.clone() for name, tensor in reference.state_dict().items()}
    reference_out = reference(input_ids=input_ids, labels=input_ids)
    reference_out.loss.backward()
    assert _reference_rotary.calls == 0

    _apply(rms_norm=True, swiglu=True, rope=True)
    swapped = tiny_family_model(family)
    swapped.load_state_dict(weights)
    out = swapped(input_ids=input_ids, labels=input_ids)
    out.loss.backward()

    text = swapped.config.get_text_config()
    roped_layers = sum(1 for theta in text.layer_rope_theta if theta)
    assert 0 < roped_layers < text.num_hidden_layers, "the tiny layout has both roped and NoPE layers"
    assert _reference_rotary.calls == roped_layers
    assert len(_ReferenceRMSNorm.calls) == 4 * text.num_hidden_layers
    assert torch.allclose(out.loss, reference_out.loss, rtol=1e-5)
    graded = 0
    for (name, expected), (_, got) in zip(reference.named_parameters(), swapped.named_parameters(), strict=True):
        assert (got.grad is None) == (expected.grad is None), f"{name} gained or lost its gradient under the swaps"
        if expected.grad is not None:
            graded += 1
            assert torch.allclose(got.grad, expected.grad, rtol=2e-3, atol=1e-5), name
    assert graded > 4 * text.num_hidden_layers, "the norm weights and the MLP are among the graded parameters"


def _warmed_model(glimmer_modeling, **flags):
    _apply(**{"rms_norm": True, "swiglu": True, "rope": True, **flags})
    return tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"])


@pytest.fixture
def launches(monkeypatch):
    """The three launchers replaced by recorders, so a warm-up's calls are read off without a GPU."""
    calls = {"norm": [], "glu": [], "rope": []}
    monkeypatch.setattr(fused_modules, "_launch_norm", lambda *args: calls["norm"].append(args))
    monkeypatch.setattr(fused_modules, "_launch_glu", lambda *args: calls["glu"].append(args))
    monkeypatch.setattr(fused_modules, "_launch_rope", lambda *args: calls["rope"].append(args))
    return calls


def test_the_warmup_launches_each_kernel_once_per_layout_at_the_run_dtype(glimmer_modeling, launches, monkeypatch):
    model = _warmed_model(glimmer_modeling)
    text = model.config.get_text_config()
    monkeypatch.setattr(fused_modules, "_runs_on_cuda", lambda device: True)
    fused_modules.warm_liger_role_kernels(model, dtype=torch.bfloat16)

    device = torch.device("cpu")
    norm_layout = (device, text.hidden_size, 1.0, "gemma", False, None)
    # Eight layers of four norms are one layout, launched for the run dtype and for the weights' own (fp32 here).
    assert sorted(launches["norm"], key=lambda call: str(call[-1])) == [
        (*norm_layout, text.rms_norm_eps, torch.bfloat16, torch.bfloat16),
        (*norm_layout, text.rms_norm_eps, torch.bfloat16, torch.float32),
    ]
    assert [(call[0], call[1], call[3]) for call in launches["glu"]] == [
        (device, text.intermediate_size, torch.bfloat16)
    ]
    assert launches["rope"] == [
        (device, text.num_attention_heads, text.num_key_value_heads, text.head_dim, torch.bfloat16)
    ]


def test_a_model_on_cpu_is_warned_about_and_launches_nothing(glimmer_modeling, launches, caplog):
    model = _warmed_model(glimmer_modeling)
    with caplog.at_level(logging.WARNING):
        fused_modules.warm_liger_role_kernels(model, dtype=torch.bfloat16)
    assert not any(launches.values())
    assert any("not warmed on cpu" in record.getMessage() for record in caplog.records)


def test_a_model_without_liger_roles_is_neither_warmed_nor_warned_about(glimmer_modeling, launches, caplog):
    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"])
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        fused_modules.warm_liger_role_kernels(model, dtype=torch.bfloat16)
    assert not any(launches.values()) and not caplog.records


def test_a_failed_launch_warns_and_the_others_still_run(glimmer_modeling, launches, monkeypatch, caplog):
    def refuse(*args):
        raise RuntimeError("no kernel for this layout")

    model = _warmed_model(glimmer_modeling)
    monkeypatch.setattr(fused_modules, "_runs_on_cuda", lambda device: True)
    monkeypatch.setattr(fused_modules, "_launch_glu", refuse)
    with caplog.at_level(logging.WARNING):
        fused_modules.warm_liger_role_kernels(model, dtype=torch.bfloat16)
    assert launches["norm"] and launches["rope"]
    assert any("no kernel for this layout" in record.getMessage() for record in caplog.records)


@pytest.mark.parametrize("sm_count", [132, 148, 3])
def test_the_norm_backward_is_warmed_at_every_multiple_of_sixteen_pattern(sm_count):
    rows = fused_modules._norm_backward_row_counts(sm_count)
    patterns = {(count % 16 == 0, -(-count // sm_count) % 16 == 0) for count in rows}
    assert len(rows) == len(patterns) == 4 and rows == sorted(rows)


def test_the_load_warmup_reaches_the_liger_kernels_once_with_the_run_dtype(monkeypatch):
    seen = []
    monkeypatch.setattr(whole_model, "get_global_world_size", lambda: 2)
    monkeypatch.setattr(whole_model, "barrier_on_exit", lambda name: contextlib.nullcontext())
    for name in (
        "warm_fa4_kernels",
        "warm_flex_sliding_kernels",
        "warm_inkling2_relative_flex_kernels",
        "warm_masked_matmul_kernels",
        "_warm_frozen_bank_kernels",
    ):
        monkeypatch.setattr(whole_model, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(whole_model, "warm_liger_role_kernels", lambda model, *, dtype: seen.append(dtype))
    whole_model.warm_attention_kernels(torch.nn.Linear(1, 1), dtype=torch.bfloat16)
    assert seen == [torch.bfloat16]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
