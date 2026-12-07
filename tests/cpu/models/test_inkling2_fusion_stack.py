"""One Inkling 2 training step reaches the family kernels and Liger's fused loss in the loader's patch order."""

import importlib
from typing import get_args

import pytest
import torch
from transformers.loss.loss_utils import ForCausalLMLoss

from halo.kernels.block_residual import _shape_supported
from halo.kernels.unfused_kernels import FusedKernel, resolve_unfused_kernels
from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.dispatch import apply_liger_kernel
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.models.families import inkling2 as family
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

_SUPPORTS = (
    "supports_fused_rms_norm",
    "supports_fused_l2_clip",
    "supports_fused_softcapped_swiglu",
    "supports_fused_gate_input",
    "supports_fused_gate_lerp",
    "supports_fused_gated_output",
    "supports_fused_residual_add",
)
# A block residual read by query count: three for a full layer's q/k/v. A sublayer's one-query input and Mini's
# four-query message read stay on the eager chain, which is the rate the row wants.
_COMMON_KERNELS = {
    "rms",
    "l2",
    "scaled_l2",
    "swiglu",
    "gated_output",
    "residual",
    "downcast",
    "flce",
    "read_3",
}
_LOOP_KERNELS = _COMMON_KERNELS | {"gate", "gate_input"}
# The recorded kernels each ``HALO_UNFUSED_KERNELS`` name turns off; the sink rescale runs in the attention kernel and
# the far attention is CUDA only and the LoRA epilogue is installed on the adapters by the trainer, so naming one of
# them turns nothing off on CPU.
_UNFUSED_REACH = {
    "block_residual": {"read_3"},
    "dynamic_short_convolution": set(),
    "far_attention": set(),
    "gate_input": {"gate_input"},
    "gate_lerp": {"gate"},
    "gated_output": {"gated_output"},
    "l2_clip": {"l2", "scaled_l2"},
    "lora_epilogue": set(),
    "residual_add": {"residual", "downcast"},
    "rms_norm": {"rms"},
    "short_convolution": set(),
    "sink_rescale": set(),
    "softcapped_swiglu": {"swiglu"},
}


def _eager_swiglu(gate, up, gate_softcap, up_softcap):
    dtype = gate.dtype
    gate, up = gate.float(), up.float()
    out = (
        torch.tanh(gate / gate_softcap) * gate_softcap * torch.sigmoid(gate) * torch.tanh(up / up_softcap) * up_softcap
    )
    return out.to(dtype)


def _eager_gate_lerp(forget, gain, hidden, message):
    return (1.0 - forget) * hidden + gain * message


def _eager_gate_input(hidden_states, message, eps, out_dtype):
    def norm(x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)

    return torch.cat([norm(hidden_states), norm(message)], dim=-1).to(out_dtype)


def _eager_block_residual(block_states, partial, query):
    stacked = torch.cat([block_states, partial.unsqueeze(-2)], dim=-2).float()
    stacked = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + 1e-6)
    weights = (stacked @ query.float().T * stacked.shape[-1] ** -0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked


def _eager_head_loss(hidden_states, lm_head_weight, labels, final_logit_softcapping, **kwargs):
    logits = (hidden_states @ lm_head_weight.T).float()
    cap = final_logit_softcapping
    logits = cap * torch.tanh(logits / cap)
    return ForCausalLMLoss(logits, labels, logits.shape[-1], shift_labels=kwargs["shift_labels"])


def _reached_kernels(tiny, monkeypatch) -> set[str]:
    apply_inkling2_patches()
    tiny_family = TINY_MOE_FAMILIES[tiny]
    overrides = {"n_layers_per_attn_res_block": 2}
    config = tiny_family_model(tiny_family, overrides=overrides).config
    spec = next(spec for spec in LIGER_FAMILY_SPECS if config.model_type in spec.model_types)
    assert spec.modeling_module is not None
    module = importlib.import_module(spec.modeling_module)
    for name in spec.rms_norm:
        monkeypatch.setattr(module, name, getattr(module, name))
    for name in spec.causal_lm:
        cls = getattr(module, name)
        monkeypatch.setattr(cls, "forward", cls.forward)
    applied = apply_liger_kernel(config)
    assert applied["rms_norm"] and applied["fused_linear_cross_entropy"]
    model = tiny_family_model(tiny_family, overrides=overrides)

    reached: set[str] = set()

    def recorder(key, eager):
        def run(*args, **kwargs):
            reached.add(key)
            return eager(*args, **kwargs)

        return run

    for name in _SUPPORTS:
        monkeypatch.setattr(family, name, lambda x: True)
    monkeypatch.setattr(family, "fused_rms_norm_unweighted", recorder("rms", lambda x, eps: x))
    monkeypatch.setattr(family, "fused_rms_norm", lambda *args: pytest.fail("Liger must own the weighted RMS norm"))
    monkeypatch.setattr(family, "fused_l2_clip", recorder("l2", lambda x, threshold: x))
    monkeypatch.setattr(family, "fused_scaled_l2_clip", recorder("scaled_l2", lambda x, scale, threshold: x))
    monkeypatch.setattr(family, "fused_softcapped_swiglu", recorder("swiglu", _eager_swiglu))
    monkeypatch.setattr(family, "fused_gate_lerp", recorder("gate", _eager_gate_lerp))
    monkeypatch.setattr(family, "fused_message_gate_input", recorder("gate_input", _eager_gate_input))
    monkeypatch.setattr(
        family, "fused_gated_output", recorder("gated_output", lambda x, gate: x * torch.sigmoid(gate))
    )
    monkeypatch.setattr(family, "fused_residual_add", recorder("residual", lambda a, b: a.float() + b.float()))
    monkeypatch.setattr(family, "supports_fused_block_attention_residual", _shape_supported)

    def block_residual(block_states, partial, query):
        reached.add(f"read_{query.shape[0]}")
        # The fused call answers one tensor per query, as the kernel does.
        return tuple(_eager_block_residual(block_states, partial, query).unbind(-2))

    monkeypatch.setattr(family, "fused_block_attention_residual", block_residual)
    monkeypatch.setattr(family, "fused_residual_downcast", recorder("downcast", lambda a, b, dtype: (a + b).to(dtype)))
    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", recorder("flce", _eager_head_loss))

    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    ids = torch.randint(3, 500, (1, 40))
    model(input_ids=ids, labels=ids).loss.backward()
    return reached


@pytest.mark.parametrize(
    ("tiny", "expected"), [("inkling2_text", _COMMON_KERNELS), ("inkling2_loop_text", _LOOP_KERNELS)]
)
def test_a_training_step_reaches_every_fused_kernel_under_liger(tiny, expected, monkeypatch):
    monkeypatch.delenv("HALO_UNFUSED_KERNELS", raising=False)
    resolve_unfused_kernels.cache_clear()
    assert _reached_kernels(tiny, monkeypatch) == expected


def test_every_unfused_name_names_its_reach():
    assert set(_UNFUSED_REACH) == set(get_args(FusedKernel))


@pytest.mark.parametrize("name", sorted(_UNFUSED_REACH))
def test_an_unfused_kernel_leaves_only_its_own_path_eager(name, monkeypatch):
    monkeypatch.setenv("HALO_UNFUSED_KERNELS", name)
    resolve_unfused_kernels.cache_clear()
    try:
        assert _reached_kernels("inkling2_loop_text", monkeypatch) == _LOOP_KERNELS - _UNFUSED_REACH[name]
    finally:
        resolve_unfused_kernels.cache_clear()


@pytest.mark.parametrize("tiny", ("inkling2_text", "inkling2_loop_text"))
def test_residual_warmup_finds_full_and_sliding_layers(tiny):
    model = tiny_family_model(TINY_MOE_FAMILIES[tiny])
    assert family._residual_add_layouts(model) == {(torch.device("cpu"), model.dtype, model.config.hidden_size)}


def test_warmup_routes_only_cuda_layouts(monkeypatch):
    cuda = torch.device("cuda")
    cpu = torch.device("cpu")
    warmups = (
        ("rms_norm", (torch.bfloat16, torch.float32, 16, 1e-5)),
        ("l2_clip", (torch.bfloat16, torch.float32, 8, 2.0)),
        ("swiglu", (torch.bfloat16, 16, 3.0, 4.0)),
        ("gate_lerp", (torch.float32, 32)),
        ("gate_input", (torch.float32, torch.bfloat16, 32, 1e-6)),
        ("gated_output", (torch.bfloat16, 64)),
        ("residual_add", (torch.bfloat16, 32)),
        ("block_attention_residual", (torch.bfloat16, torch.float32, torch.bfloat16, 16)),
        ("sink_rescale", (torch.bfloat16, 128)),
        ("short_convolution", (torch.bfloat16, 2304, 4)),
        ("dynamic_short_convolution", (torch.bfloat16, 1024, 8, 4)),
    )
    reached = []
    monkeypatch.setattr(family, "_block_residual_read_layouts", lambda model: set())
    for name, args in warmups:
        kernel = "softcapped_swiglu" if name == "swiglu" else name
        monkeypatch.setattr(family, f"_{name}_layouts", lambda model, a=args: {(cuda, *a), (cpu, *a)})
        monkeypatch.setattr(family, f"warm_fused_{kernel}_kernels", lambda *a, k=name: reached.append((k, a)))

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    family._warm_inkling2_kernels(object())
    assert reached == []

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    family._warm_inkling2_kernels(object())
    assert reached == [(name, (cuda, *args)) for name, args in warmups]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
