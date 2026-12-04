#!/usr/bin/env python
"""Liger's fused loss trains the head transform each family declares on its ``HeadTransformSpec``, or refuses it.
The kernel is Triton-only, so torch computes the same contraction here."""

import functools
import types

import pytest
import torch
from transformers import Cohere2Config, Cohere2ForCausalLM, NemotronHConfig, NemotronHForCausalLM
from transformers.loss.loss_utils import ForCausalLMLoss
from transformers.models.cohere2_moe import Cohere2MoeConfig, Cohere2MoeForCausalLM
from transformers.models.glm4_moe_lite import Glm4MoeLiteConfig, Glm4MoeLiteForCausalLM
from transformers.models.inkling2 import Inkling2Config, Inkling2ForCausalLM, Inkling2ForConditionalGeneration
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2_loop import Inkling2LoopConfig, Inkling2LoopForConditionalGeneration

from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.head_transform import HeadTransform
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, TINY_INKLING2_TEXT, TINY_INKLING2_VISION
from tests.common.models import (
    TINY_ALTERNATING_SLIDING_CONFIG,
    TINY_COHERE2_MOE_CONFIG,
    TINY_GLM4_MOE_LITE_CONFIG,
    TINY_NEMOTRON_H_CONFIG,
)

# Four times the class default (0.0625), so a stale default would train a different loss.
LOGIT_SCALE = 0.25
FAMILIES = {
    "cohere2": (Cohere2Config, Cohere2ForCausalLM, TINY_ALTERNATING_SLIDING_CONFIG),
    "cohere2_moe": (Cohere2MoeConfig, Cohere2MoeForCausalLM, TINY_COHERE2_MOE_CONFIG),
    "glm4_moe_lite": (Glm4MoeLiteConfig, Glm4MoeLiteForCausalLM, TINY_GLM4_MOE_LITE_CONFIG),
    "nemotron_h": (NemotronHConfig, NemotronHForCausalLM, TINY_NEMOTRON_H_CONFIG),
}


def _torch_fused_loss(
    hidden_states, lm_head_weight, labels, hidden_size, shift_labels=None, final_logit_softcapping=None, **kwargs
):
    """``LigerForCausalLMLoss``'s contraction on any device: the softcap applied in fp32 over the projection's rows,
    as its Triton kernel applies it."""
    logits = hidden_states.reshape(-1, hidden_size) @ lm_head_weight.T
    logits = logits.view(*hidden_states.shape[:-1], -1)
    if final_logit_softcapping is not None:
        logits = final_logit_softcapping * torch.tanh(logits.float() / final_logit_softcapping)
    return ForCausalLMLoss(logits, labels, vocab_size=logits.shape[-1], shift_labels=shift_labels, **kwargs)


def _tiny_fused_model(family: str, monkeypatch, **overrides):
    config_cls, model_cls, tiny = FAMILIES[family]
    torch.manual_seed(0)
    model = model_cls(config_cls(**{**tiny, **overrides})).train()
    spec = next(spec for spec in LIGER_FAMILY_SPECS if family in spec.model_types)
    apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})
    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", _torch_fused_loss)
    return model


def _batch(model) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    input_ids = torch.randint(0, model.config.vocab_size, (2, 12), generator=generator)
    labels = input_ids.clone()
    labels[:, :3] = -100
    return input_ids, labels


@pytest.mark.parametrize("family", ["cohere2", "cohere2_moe"])
def test_fused_loss_trains_the_configured_logit_scale(family, monkeypatch):
    model = _tiny_fused_model(family, monkeypatch, logit_scale=LOGIT_SCALE)
    config_cls = FAMILIES[family][0]
    assert model.config.logit_scale == model.logit_scale == LOGIT_SCALE != config_cls().logit_scale
    input_ids, labels = _batch(model)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids, labels=labels)
        fused = model(input_ids=input_ids, labels=labels)
        unfused = model(input_ids=input_ids, labels=labels, skip_logits=False)
    assert fused.logits is None, "the forward did not take the fused path"
    torch.testing.assert_close(fused.loss, native.loss)
    torch.testing.assert_close(unfused.logits, native.logits)
    torch.testing.assert_close(unfused.loss, native.loss)


def test_fused_loss_refuses_a_softcap_applied_in_the_projections_dtype(monkeypatch):
    """GLM's head caps its logits where they are computed; the kernel caps in fp32, so every saturated logit would
    round differently. The unfused path stays."""
    model = _tiny_fused_model("glm4_moe_lite", monkeypatch, final_logit_softcapping=30.0)
    input_ids, labels = _batch(model)
    with pytest.raises(ValueError, match="fused_linear_cross_entropy: false"):
        model(input_ids=input_ids, labels=labels)
    unfused = model(input_ids=input_ids, labels=labels, skip_logits=False)
    assert torch.isfinite(unfused.loss) and unfused.logits is not None


def test_fused_loss_refuses_a_vocabulary_cut_wider_than_the_head(monkeypatch):
    """The fused loss contracts the kept rows alone, so a cut past the head's rows scores a head the family lacks."""
    model = _tiny_fused_model("glm4_moe_lite", monkeypatch)
    widening = types.SimpleNamespace(transform=lambda config: HeadTransform(vocab_size=config.vocab_size * 2))
    monkeypatch.setattr(cross_entropy, "resolve_head_transform_spec", lambda model_class: widening)
    input_ids, labels = _batch(model)
    with pytest.raises(ValueError, match="fused_linear_cross_entropy: false"):
        model(input_ids=input_ids, labels=labels)


@pytest.mark.parametrize("packed", [False, True], ids=["plain", "packed"])
def test_nemotrons_fused_loss_is_its_heads_loss(monkeypatch, packed):
    """Its forward hands every kwarg to the loss too, and the packed row's marker must stop at the backbone."""
    apply_nemotron_h_patches()
    model = _tiny_fused_model("nemotron_h", monkeypatch)
    input_ids, labels = _batch(model)
    kwargs = {"use_cache": False}
    if packed:
        kwargs["seq_idx"] = torch.tensor([[0] * 5 + [1] * 7] * 2, dtype=torch.int32)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids, labels=labels, **kwargs)
        fused = model(input_ids=input_ids, labels=labels, **kwargs)
    assert fused.logits is None, "the forward did not take the fused path"
    torch.testing.assert_close(fused.loss, native.loss)


def test_nemotrons_unfused_logits_stay_in_the_dtype_its_head_returns(monkeypatch):
    """Its head casts them to fp32, where a log-softmax runs on TRL's fp32 branch; the bf16 branch rounds log-probs."""
    model = _tiny_fused_model("nemotron_h", monkeypatch).to(torch.bfloat16).eval()
    input_ids, _ = _batch(model)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids)
        unfused = model(input_ids=input_ids)
        model.forward = types.MethodType(cross_entropy.build_lce_forward(), model)
        uncast = model(input_ids=input_ids)
    assert native.logits.dtype == unfused.logits.dtype == torch.float32
    assert torch.equal(unfused.logits, native.logits)
    assert uncast.logits.dtype == torch.bfloat16, "the cast is not what keeps them in fp32"


# Inkling 2's cap, low enough to act on a random-init tiny model as the release's 30 acts on its logits. Both
# releases load as the composite, which runs the same head as the text-only class: fp32 cast, then the cap.
INKLING2_CAP = 0.02
_INKLING2_TEXT = {**TINY_INKLING2_TEXT, "final_logit_softcapping": INKLING2_CAP}
INKLING2_HEADS = {
    "inkling2_text": lambda: Inkling2ForCausalLM(Inkling2TextConfig(**_INKLING2_TEXT)),
    "inkling2": lambda: Inkling2ForConditionalGeneration(
        Inkling2Config(text_config=dict(_INKLING2_TEXT), vision_config=dict(TINY_INKLING2_VISION))
    ),
    "inkling2_loop": lambda: Inkling2LoopForConditionalGeneration(
        Inkling2LoopConfig(
            text_config={**TINY_INKLING2_LOOP_TEXT, "final_logit_softcapping": INKLING2_CAP},
            vision_config=dict(TINY_INKLING2_VISION),
        )
    ),
}


def _inkling2(family: str, monkeypatch, dtype):
    """The family's patches first: in bf16 its stock router matmuls fp32 states against a cast weight."""
    apply_inkling2_patches()
    torch.manual_seed(0)
    model = INKLING2_HEADS[family]().to(dtype).train()
    spec = next(spec for spec in LIGER_FAMILY_SPECS if family in spec.model_types)
    apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})
    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", _torch_fused_loss)
    return model


def _inkling2_batch(model, bound=None):
    """Tokens inside the head's unpadded rows, the first three positions unsupervised."""
    generator = torch.Generator().manual_seed(1)
    input_ids = torch.randint(0, bound or model.lm_head.out_features, (2, 12), generator=generator)
    labels = input_ids.clone()
    labels[:, :3] = -100
    return input_ids, labels


def _backbone_gradients(model, forward, input_ids, labels):
    """The loss and the gradients reaching the backbone through ``forward``, the head's own left out."""
    model.zero_grad(set_to_none=True)
    loss = forward(input_ids=input_ids, labels=labels).loss
    loss.backward()
    grads = {
        name: param.grad.clone()
        for name, param in model.named_parameters()
        if param.grad is not None and "lm_head" not in name
    }
    return loss, grads


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("family", sorted(INKLING2_HEADS))
def test_inkling2s_fused_loss_is_its_softcapped_heads_loss(monkeypatch, family, dtype):
    """The cap and the kept rows ride Liger's loss in fp32, as the head casts then caps them, so the loss and the
    gradient reaching the backbone are the head's own, in the dtype the row trains."""
    model = _inkling2(family, monkeypatch, dtype)
    input_ids, labels = _inkling2_batch(model)
    with torch.no_grad():
        hidden = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
        assert model.lm_head(hidden).float().abs().max() > INKLING2_CAP, "premise: some raw logit exceeds the cap"
        native = type(model).forward(model, input_ids=input_ids, labels=labels)
        assert native.logits.abs().max() <= INKLING2_CAP, "the cap does not bound the head's logits"
        fused = model(input_ids=input_ids, labels=labels)
        unfused = model(input_ids=input_ids, labels=labels, skip_logits=False)
    assert fused.logits is None, "the forward did not take the fused path"
    torch.testing.assert_close(fused.loss, native.loss)
    torch.testing.assert_close(unfused.loss, native.loss)
    assert unfused.logits.dtype == native.logits.dtype == torch.float32
    torch.testing.assert_close(unfused.logits, native.logits)

    native_loss, native_grads = _backbone_gradients(
        model, functools.partial(type(model).forward, model), input_ids, labels
    )
    fused_loss, fused_grads = _backbone_gradients(model, model, input_ids, labels)
    torch.testing.assert_close(fused_loss, native_loss)
    assert fused_grads.keys() == native_grads.keys() and fused_grads
    for name, grad in fused_grads.items():
        torch.testing.assert_close(grad, native_grads[name], msg=lambda m, name=name: f"{name}: {m}")


def test_inkling2s_logits_without_the_cast_round_every_saturated_logit(monkeypatch):
    """The head caps in fp32 after its cast; capping in bf16 instead moves the logits a forward with no labels returns."""
    model = _inkling2("inkling2", monkeypatch, torch.bfloat16).eval()
    input_ids, _ = _inkling2_batch(model)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids)
        model.forward = types.MethodType(cross_entropy.build_lce_forward(fp32_logits=True), model)
        cast = model(input_ids=input_ids)
        model.forward = types.MethodType(cross_entropy.build_lce_forward(), model)
        uncast = model(input_ids=input_ids)
    assert torch.equal(cast.logits, native.logits) and cast.logits.dtype == torch.float32
    assert not torch.equal(uncast.logits, native.logits)


def test_inkling2s_vocabulary_cut_keeps_the_cut_rows_alone(monkeypatch):
    """A cut below the head's rows: the fused loss is the cross entropy over the stock logits' kept columns."""
    model = _inkling2("inkling2_text", monkeypatch, torch.float32)
    kept = model.lm_head.out_features - 7
    cutting = types.SimpleNamespace(transform=lambda config: HeadTransform(softcap=INKLING2_CAP, vocab_size=kept))
    monkeypatch.setattr(cross_entropy, "resolve_head_transform_spec", lambda model_class: cutting)
    input_ids, labels = _inkling2_batch(model, kept)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids, labels=labels)
        fused = model(input_ids=input_ids, labels=labels)
    assert fused.logits is None
    torch.testing.assert_close(fused.loss, ForCausalLMLoss(native.logits[..., :kept], labels, vocab_size=kept))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
