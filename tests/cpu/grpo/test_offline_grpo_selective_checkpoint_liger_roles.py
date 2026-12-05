#!/usr/bin/env python
"""The operator-level selective checkpoint with Muse Glimmer's Liger roles on. The roles replace the norms, the SwiGLU
product and the rotary with fused kernels: Triton launches, which torch's dispatch modes (the checkpoint policy's among
them) do not see, and custom autograd functions, whose saved tensors the checkpoint's hooks drop and the replay rebuilds.
A pure-torch stand-in with the kernels' launch shape (its output allocated through torch, the arithmetic done with the
dispatch modes off, the same tensors saved for the backward) shows what that does to the saved set: nothing. The policy
still keeps the matmul and attention outputs and nothing else, the budget's per token count is the same with the roles
on, and the replay runs the roles' kernels again."""

from __future__ import annotations

import importlib
from types import SimpleNamespace

import liger_kernel.transformers.rms_norm as liger_rms_norm
import pytest
import torch
from torch.utils._python_dispatch import _disable_current_modes
from transformers import MuseGlimmerConfig

import halo.kernels.fused_glu as fused_glu
import halo.model_loading.liger.fused_modules as fused_modules
from halo.models.gradient_checkpointing_plan import plan_layers
from halo.models.selective_checkpoint import OperatorSavePolicy, apply_selective_checkpoint, retained_bytes_per_token
from halo.trainers.grpo.offline import liger_default
from halo.trainers.grpo.offline.liger_default import LIGER_DEFAULT_ENV, ROLE_ENVS, apply_offline_grpo_liger_default
from halo.trainers.grpo.offline.selective_checkpoint_budget import (
    MAX_TOKENS_ENV,
    SELECTIVE_ENV,
    selective_checkpoint_budget,
)
from tests.common.liger_appliers import liger_applier
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model
from tests.cpu.models.test_selective_checkpoint import _ids, _step

MODELING = "transformers.models.muse_glimmer.modeling_muse_glimmer"
NORM, MLP, ROPE = "MuseGlimmerTextCenteredRMSNorm", "MuseGlimmerTextMLP", "apply_rotary_pos_emb"
launches = {"norm": 0, "glu": 0, "rope": 0}


class KernelRMSNorm(torch.autograd.Function):
    """``LigerRMSNormFunction`` in the Gemma mode as a launch: the output and the row statistic are allocated by torch,
    filled with the dispatch modes off (a Triton kernel is no aten op), and ``(x, weight, rstd)`` are saved."""

    @staticmethod
    def forward(ctx, x, weight, eps, offset, casting_mode, in_place, row_mode):
        launches["norm"] += 1
        compute = torch.promote_types(x.dtype, torch.float32)
        y = torch.empty_like(x)
        rstd = x.new_empty((*x.shape[:-1], 1), dtype=compute)
        with _disable_current_modes():
            xf = x.to(compute)
            rstd.copy_(torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps))
            y.copy_((xf * rstd) * (offset + weight.to(compute)))
        ctx.save_for_backward(x, weight, rstd)
        ctx.offset = offset
        return y

    @staticmethod
    def backward(ctx, dy):
        x, weight, rstd = ctx.saved_tensors
        compute = rstd.dtype
        xf, dyf = x.to(compute), dy.to(compute)
        m = dyf * (weight.to(compute) + ctx.offset)
        dx = rstd * m - rstd**3 / x.shape[-1] * (m * xf).sum(-1, keepdim=True) * xf
        dw = (dyf * (xf * rstd)).reshape(-1, x.shape[-1]).sum(0)
        return dx.to(x.dtype), dw.to(weight.dtype), None, None, None, None, None


class KernelGLU(torch.autograd.Function):
    """``_FusedGLU`` as a launch: ``silu(gate) * up`` in one pass, ``(gate, up)`` saved, the backward recomputing."""

    @staticmethod
    def forward(ctx, gate, up):
        launches["glu"] += 1
        out = torch.empty_like(gate)
        with _disable_current_modes():
            compute = torch.promote_types(gate.dtype, torch.float32)
            g, u = gate.to(compute), up.to(compute)
            out.copy_(torch.nn.functional.silu(g) * u)
        ctx.save_for_backward(gate, up)
        return out

    @staticmethod
    def backward(ctx, dout):
        gate, up = ctx.saved_tensors
        compute = torch.promote_types(gate.dtype, torch.float32)
        g, u, d = gate.to(compute), up.to(compute), dout.to(compute)
        s = torch.sigmoid(g)
        return (d * u * s * (1 + g * (1 - s))).to(gate.dtype), (d * g * s).to(up.dtype)


def _rotate(x, cos, sin, sign):
    """The split-half rotation of ``x`` ``[b, seq, heads, dim]`` in place; ``sign`` -1 is its inverse."""
    half = x.shape[-1] // 2
    c, s = cos.unsqueeze(2), sin.unsqueeze(2)
    x1, x2 = x[..., :half].clone(), x[..., half:].clone()
    x[..., :half] = x1 * c[..., :half] - sign * x2 * s[..., :half]
    x[..., half:] = x2 * c[..., half:] + sign * x1 * s[..., half:]


class KernelRope(torch.autograd.Function):
    """``LigerRopeFunction``: q and k go to the layout the kernel reads (a copy where they are strided), are rotated in
    place, and only ``cos`` and ``sin`` are saved."""

    @staticmethod
    def forward(ctx, q, k, cos, sin):
        launches["rope"] += 1
        q, k = q.transpose(1, 2).contiguous(), k.transpose(1, 2).contiguous()
        cos, sin = cos.contiguous(), sin.contiguous()
        with _disable_current_modes():
            _rotate(q, cos, sin, 1)
            _rotate(k, cos, sin, 1)
        ctx.save_for_backward(cos, sin)
        return q.transpose(1, 2), k.transpose(1, 2)

    @staticmethod
    def backward(ctx, dq, dk):
        cos, sin = ctx.saved_tensors
        dq, dk = dq.transpose(1, 2).contiguous(), dk.transpose(1, 2).contiguous()
        _rotate(dq, cos, sin, -1)
        _rotate(dk, cos, sin, -1)
        return dq.transpose(1, 2), dk.transpose(1, 2), None, None


def _kernel_rope(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    return KernelRope.apply(q, k, cos, sin)


@pytest.fixture
def roles_on(monkeypatch):
    """The three Liger roles swapped into Glimmer's modeling module with launch stand-ins for the kernels, the names the
    applier rebinds restored at teardown."""
    module = importlib.import_module(MODELING)
    for name in (NORM, MLP, ROPE):
        monkeypatch.setattr(module, name, getattr(module, name))
    monkeypatch.setattr(liger_rms_norm, "LigerRMSNormFunction", KernelRMSNorm)
    monkeypatch.setattr(fused_modules, "liger_rotary_pos_emb", _kernel_rope)
    monkeypatch.setattr(fused_glu.GluCombine, "__call__", lambda self, gate, up: KernelGLU.apply(gate, up))
    for kernel in launches:
        launches[kernel] = 0
    original = {name: getattr(module, name) for name in (NORM, MLP, ROPE)}
    liger_applier("muse_glimmer")(cross_entropy=False, rms_norm=True, swiglu=True, rope=True)
    assert all(getattr(module, name) is not original[name] for name in (NORM, MLP, ROPE)), "the three roles swapped"
    return module


def _tiny(dtype):
    """The tiny Glimmer model with layer checkpointing, built after the roles are swapped in."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).to(dtype)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model.train()


def test_loss_and_gradients_equal_the_layer_checkpoint_bit_for_bit_with_the_roles_on(roles_on):
    ids = _ids()
    stock_loss, stock_grads, _, _ = _step(_tiny(torch.float64), ids, None)
    stock_launches = dict(launches)
    assert all(stock_launches.values()), "the roles' kernels ran"
    policy = OperatorSavePolicy()
    sac_loss, sac_grads, _, _ = _step(_tiny(torch.float64), ids, policy)
    assert policy.saved["aten::mm"] > 0
    assert torch.equal(stock_loss, sac_loss)
    assert torch.equal(stock_grads, sac_grads), f"max |diff| {(stock_grads - sac_grads).abs().max().item()}"
    assert {k: launches[k] - stock_launches[k] for k in launches} == stock_launches, (
        "the selective step runs each role's kernel as often as the layer checkpoint does: in the forward and again in "
        "the replay, as the policy never sees a launch and so never keeps one"
    )


def test_the_roles_add_nothing_to_the_set_the_policy_keeps(roles_on):
    """The same ops are saved, at the same bytes, as with the eager roles (``test_the_bytes_kept_are_the_bytes_per_token
    _the_budget_predicts``): 8 matmuls and the attention a layer, 2,576 B a token a layer in bf16 on the tiny model."""
    ids = _ids()
    model = _tiny(torch.bfloat16)
    policy = OperatorSavePolicy()
    _, _, forward, backward = _step(model, ids, policy, policy.saved_ops)
    layers = plan_layers(model)
    tokens = ids.numel()
    attention = "aten::_scaled_dot_product_flash_attention_for_cpu"
    assert policy.saved == {"aten::mm": 8 * len(layers), attention: len(layers)}
    assert backward.calls[attention] == 0, "the backward replays no attention"
    _, _, _, stock_backward = _step(_tiny(torch.bfloat16), ids, None)
    assert stock_backward.calls["aten::mm"] - backward.calls["aten::mm"] == 8 * len(layers), "nor a layer's matmul"
    per_token = retained_bytes_per_token(layers[0], torch.bfloat16.itemsize)
    head = tokens * model.config.get_text_config().vocab_size * torch.bfloat16.itemsize
    assert per_token == 2576
    assert sum(forward.bytes.values()) - head == per_token * tokens * len(layers)


def test_the_swapped_layer_counts_the_same_bytes_at_glimmers_width(roles_on):
    """The swapped MLP keeps its three linears (the count reads ``nn.Linear`` modules), so the budget's 132,224 B a token
    a layer holds with the roles on; a layer built on the meta device at the release's config."""
    config = MuseGlimmerConfig(
        text_config={
            "hidden_size": 6656,
            "intermediate_size": 19968,
            "num_hidden_layers": 52,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "sliding_window": 2048,
            "layer_types": ["sliding_attention"] * 3 + ["full_attention"] * 1 + ["sliding_attention"] * 48,
        }
    ).get_text_config()
    with torch.device("meta"):
        layer = roles_on.MuseGlimmerTextDecoderLayer(config, 0)
    assert getattr(type(layer.mlp), fused_modules._PATCHED_MARKER) == "glu_mlp", (
        "the layer holds the swapped MLP class"
    )
    assert getattr(type(layer.input_layernorm), fused_modules._PATCHED_MARKER) == "rms_norm"
    assert retained_bytes_per_token(layer, torch.bfloat16.itemsize) == 132_224


def test_apply_selective_checkpoint_composes_with_the_roles(roles_on):
    """The selective function is installed over a model whose layers hold the swapped classes, and back."""
    model = _tiny(torch.float32)
    stock = [layer._gradient_checkpointing_func for layer in plan_layers(model)]
    assert apply_selective_checkpoint(model, OperatorSavePolicy()) == len(stock)
    assert apply_selective_checkpoint(model, None) == len(stock)
    assert [layer._gradient_checkpointing_func for layer in plan_layers(model)] == stock


@pytest.mark.parametrize(
    "arm, env, liger_on, selective_on",
    [
        ("stock head", {SELECTIVE_ENV: "0", LIGER_DEFAULT_ENV: "0"}, False, False),
        ("selective only", {LIGER_DEFAULT_ENV: "0"}, False, True),
        ("selective and Liger", {}, True, True),
    ],
)
def test_the_three_arms_of_a_gpu_run_come_from_the_two_switches(monkeypatch, arm, env, liger_on, selective_on):
    """One tree, three behaviours, by ``HALO_GRPO_SELECTIVE_CHECKPOINT`` and ``HALO_OFFLINE_GRPO_LIGER`` alone."""
    for name in (SELECTIVE_ENV, LIGER_DEFAULT_ENV, *ROLE_ENVS.values()):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv(MAX_TOKENS_ENV, "4096")  # a CPU host has no card to read the budget from
    monkeypatch.setattr(liger_default, "fetch_checkpoint_config", lambda model_config, *, tag: MuseGlimmerConfig())
    monkeypatch.setattr(liger_default, "is_hopper_gpu", lambda: True)
    plain = SimpleNamespace(is_pp_mode=False, is_cp_mode=False)
    training = SimpleNamespace(use_liger_kernel=False, liger_kernel_config=None, per_device_train_batch_size=8)
    apply_offline_grpo_liger_default(training, SimpleNamespace(), plain)
    assert training.use_liger_kernel is liger_on, arm
    assert training.liger_kernel_config == (
        {"cross_entropy": False, **dict.fromkeys(ROLE_ENVS, True)} if liger_on else None
    )

    model = _tiny(torch.float32)
    args = SimpleNamespace(
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}, bf16=True
    )
    budget = selective_checkpoint_budget(args, plain, model, unpadded=True)
    assert (budget is not None) is selective_on, arm


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
