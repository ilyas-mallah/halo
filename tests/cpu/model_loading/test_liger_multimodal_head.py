#!/usr/bin/env python
"""The fused loss on a multimodal composite's own head: the dispatch carrying the request past the text tower, the
install that lands it on the built wrapper over its head transform, and the loss, gradient and metrics the fused
forward holds against the stock head's logits plane."""

import copy
import logging
import os
from unittest.mock import patch

import pytest
import torch
from liger_kernel.transformers import apply_liger_kernel_to_gemma4
from torch.distributed.fsdp._fully_shard import _fsdp_init
from transformers.models.gemma4.modeling_gemma4 import Gemma4CausalLMOutputWithPast

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.liger import dispatch
from halo.model_loading.liger.applier import LigerApplier
from halo.model_loading.liger.multimodal_head import (
    _ROUTE_ATTR,
    ENTROPY_SUM_ATTR,
    LIGER_WRAPPER_HEAD_ATTR,
    WRAPPER_FUSED_HEAD_ROUTES,
    _keeps_the_stock_head,
    install_wrapper_head_loss,
    wrapper_head_forward,
    wrapper_head_route,
)
from halo.trainers.metrics.world_metrics import WorldMetrics
from halo.trainers.sft import _record_loss_metrics
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES, tiny_family_model
from tests.common.world_metrics import fake_world

FLCE = "fused_linear_cross_entropy"
CAP = 30.0
# The warning a composite without a route still gets: the text tower's patch never reaches its own head.
WRAPPER_WARNING = "multimodal wrapper"
# What a lost install leaves: the scoped CE the tower was patched with, and no claim of the fused loss.
SCOPED = {"cross_entropy": True, FLCE: False}
FUSED = {"cross_entropy": False, FLCE: True}
IDS = torch.tensor([[3, 5, 7, 11, 13, 17, 19, 23]])
INPUTS = {"input_ids": IDS, "attention_mask": torch.ones_like(IDS)}


class _RecordingApplier(LigerApplier):
    """Records each call's flags instead of patching the modeling classes."""

    def __init__(self, spec):
        super().__init__(spec)
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return []


def _recording_applier(monkeypatch, model_type: str) -> _RecordingApplier:
    applier = _RecordingApplier(dispatch._TOOLKIT_LIGER_APPLIERS[model_type].spec)
    monkeypatch.setitem(dispatch._TOOLKIT_LIGER_APPLIERS, model_type, applier)
    return applier


def _config(family: str):
    """The config a load of ``family``'s tiny composite resolves Liger for, before the dispatch stamps it."""
    torch.manual_seed(0)
    return copy.deepcopy(tiny_family_model(TINY_MOE_VLM_FAMILIES[family]).config)


def _loss_flags(applied: dict) -> dict:
    """The applied config's loss pair, the part of the flag set the head install decides."""
    return {key: applied[key] for key in SCOPED}


def _labels() -> torch.Tensor:
    labels = IDS.clone()
    labels[:, :2] = LABEL_IGNORE_INDEX
    return labels


def _wrapper(seed: int = 0):
    """The composite whose own head this run's fused loss is for, in BF16 so the cap chain rounds as a run's does."""
    torch.manual_seed(seed)
    model = tiny_family_model(TINY_MOE_VLM_FAMILIES["gemma4"], overrides={"final_logit_softcapping": CAP})
    return model.to(torch.bfloat16)


def _carried(model):
    """The stamp the dispatch leaves on the config, which is what tells the loader to install the head."""
    setattr(model.config, LIGER_WRAPPER_HEAD_ATTR, "gemma4")
    return model


def _install(model, applied: dict, *, cuda: bool = True, sharded_axes: tuple[str, ...] = ()) -> bool:
    with patch.object(torch.cuda, "is_available", lambda: cuda):
        return install_wrapper_head_loss(model, applied, sharded_axes=sharded_axes)


def _head_calls(model) -> tuple[list[int], object]:
    """A counter on the head's own forward, which the fused route must never reach."""
    calls: list[int] = []
    return calls, model.lm_head.register_forward_hook(lambda *args: calls.append(1))


def test_only_the_families_declaring_a_route_carry_the_loss_to_their_own_head():
    """A composite with no route has no forward to install on, so the request never leaves the tower's patch."""
    assert wrapper_head_route("gemma4") is WRAPPER_FUSED_HEAD_ROUTES["gemma4"]
    assert wrapper_head_route("qwen4_exp") is None
    assert wrapper_head_route(None) is None


def test_the_dispatch_carries_the_request_to_the_composites_own_head(monkeypatch, caplog):
    """The tower keeps the scoped CE and the config carries the composite, whose built instance takes the fused loss."""
    applier = _recording_applier(monkeypatch, "gemma4_text")
    config = _config("gemma4")
    with caplog.at_level(logging.INFO):
        applied = dispatch.apply_liger_kernel(config, {FLCE: True})

    assert applier.calls == [applied], "the applier runs with the flags the dispatch reports as applied"
    assert _loss_flags(applied) == SCOPED, "the patch never claims a fused loss it does not install"
    assert getattr(config, LIGER_WRAPPER_HEAD_ATTR) == "gemma4"
    messages = [record.getMessage() for record in caplog.records]
    assert not any(WRAPPER_WARNING in message for message in messages), "the run took the tower path it need not"
    assert any("own head" in message for message in messages)


def test_a_composite_with_no_route_keeps_the_scoped_cross_entropy(monkeypatch, caplog):
    """The path every other multimodal family still takes, unchanged by the families that declare a route."""
    applier = _recording_applier(monkeypatch, "qwen4_exp_text")
    config = _config("qwen4_exp")
    with caplog.at_level(logging.INFO):
        applied = dispatch.apply_liger_kernel(config, {FLCE: True})

    assert applier.calls == [applied]
    assert _loss_flags(applied) == SCOPED
    assert getattr(config, LIGER_WRAPPER_HEAD_ATTR, None) is None
    assert any(WRAPPER_WARNING in record.getMessage() for record in caplog.records)


def test_a_request_without_the_fused_loss_stamps_no_carry(monkeypatch):
    """Nothing carried, so a CE-only request leaves the head stock even on a family that declares a route."""
    applier = _recording_applier(monkeypatch, "gemma4_text")
    config = _config("gemma4")
    applied = dispatch.apply_liger_kernel(config, {"cross_entropy": True})

    assert applier.calls == [applied]
    assert _loss_flags(applied) == SCOPED
    assert getattr(config, LIGER_WRAPPER_HEAD_ATTR, None) is None


def test_the_install_records_the_fusion_only_once_it_lands():
    """The applied config is what TRL replays, so a refused install must leave the run's claim where it was."""
    model = _carried(_wrapper())
    applied = dict(SCOPED)

    assert not _install(model, applied, cuda=False), "the fused head is gated to CUDA rows"
    assert applied == SCOPED
    assert model(**INPUTS, labels=_labels()).logits is not None

    assert _install(model, applied)
    assert applied == FUSED
    assert getattr(model, _ROUTE_ATTR) is WRAPPER_FUSED_HEAD_ROUTES["gemma4"]
    assert model.forward.__func__ is wrapper_head_forward

    installed = model.forward
    assert _install(model, applied), "an installed head reports itself installed"
    assert model.forward.__func__ is installed.__func__, "a second call wrapped the forward twice"


def test_a_head_the_fused_row_chunk_cannot_apply_is_refused():
    """The row chunk applies the weight alone, so a bias would silently drop out of every logit."""
    model = _carried(_wrapper())
    model.lm_head.bias = torch.nn.Parameter(torch.zeros(model.lm_head.out_features, dtype=torch.bfloat16))
    applied = dict(SCOPED)

    assert not _install(model, applied)
    assert applied == SCOPED
    assert model(**INPUTS, labels=_labels()).logits is not None


def test_a_model_split_over_ranks_keeps_the_stock_head():
    """Every vocabulary column has to sit in one rank's row chunk, so a sharded model keeps its logits plane."""
    model = _carried(_wrapper())
    applied = dict(SCOPED)

    assert not _install(model, applied, sharded_axes=("tp", "pp"))
    assert applied == SCOPED
    assert model(**INPUTS, labels=_labels()).logits is not None


def test_the_forwards_the_route_cannot_score_keep_the_stock_head():
    """Logits, a tuple, an embeddings call and media all need the plane the fused head never builds."""
    route = WRAPPER_FUSED_HEAD_ROUTES["gemma4"]
    assert not _keeps_the_stock_head(route, {})
    assert _keeps_the_stock_head(route, {"logits_to_keep": 1})
    assert _keeps_the_stock_head(route, {"logits_to_keep": torch.tensor([0])})
    assert _keeps_the_stock_head(route, {"return_dict": False})
    assert _keeps_the_stock_head(route, {"inputs_embeds": torch.zeros(1)})
    for name in route.media_inputs:
        assert _keeps_the_stock_head(route, {name: torch.zeros(1)}), name


def test_the_fused_forward_scores_the_stock_loss_without_a_logits_plane():
    """The projection, the cap and the cross-entropy in one pass: no ``[T, V]`` plane, and the loss, the accuracy
    and the entropy moment the stock head's logits carry."""
    model = _carried(_wrapper())
    stock = model(**INPUTS, labels=_labels())
    calls, hook = _head_calls(model)
    assert _install(model, dict(SCOPED))
    fused = model(**INPUTS, labels=_labels())
    hook.remove()

    assert calls == [], "the fused forward called the head it replaced"
    assert type(fused) is Gemma4CausalLMOutputWithPast
    assert fused.logits is None
    assert float(fused.loss.detach()) == pytest.approx(float(stock.loss.detach()), rel=1e-5)

    shift_labels = _labels()[:, 1:]
    mask = shift_labels != LABEL_IGNORE_INDEX
    shift_logits = stock.logits[:, :-1]
    hits = ((shift_logits.argmax(dim=-1) == shift_labels) & mask).sum()
    assert float(fused.token_accuracy) == pytest.approx(float(hits) / float(mask.sum()))

    log_probabilities = torch.log_softmax(shift_logits.float(), dim=-1)
    entropy = (-(log_probabilities * log_probabilities.exp()).sum(-1) * mask).sum()
    # A difference of large terms: a last-bit difference between the two projections' GEMMs lands here magnified.
    assert float(getattr(fused, ENTROPY_SUM_ATTR)) == pytest.approx(float(entropy.detach()), rel=1e-2)


def test_the_output_class_comes_from_the_family_module_not_the_sharded_instance():
    """FSDP2's ``fully_shard`` re-parents the built composite into a class of its own, which declares no output class:
    the forward has to take it from the module the family declares, not from the instance's own module."""
    model = _carried(_wrapper())
    assert _install(model, dict(SCOPED))
    sharded = type(type(model).__name__, (type(model),), {})
    sharded.__module__ = _fsdp_init.__name__
    model.__class__ = sharded
    assert type(model).__module__ == _fsdp_init.__name__
    assert not hasattr(_fsdp_init, "Gemma4CausalLMOutputWithPast")

    fused = model(**INPUTS, labels=_labels())

    assert type(fused) is Gemma4CausalLMOutputWithPast
    assert float(fused.loss.detach()) > 0.0


def test_the_tied_head_gradient_matches_the_stock_forward():
    """Gemma 4 ties its output embedding to the input one, so one parameter carries the head's whole gradient."""
    model = _carried(_wrapper())
    head = model.get_output_embeddings()
    assert head.weight is model.get_input_embeddings().weight

    model.zero_grad(set_to_none=True)
    model(**INPUTS, labels=_labels()).loss.backward()
    stock = head.weight.grad.clone()
    assert float(stock.norm()) > 0

    model.zero_grad(set_to_none=True)
    assert _install(model, dict(SCOPED))
    model(**INPUTS, labels=_labels()).loss.backward()
    assert head.weight.grad is not None
    assert float((head.weight.grad - stock).norm() / stock.norm()) < 1e-3


@pytest.mark.parametrize("forward", ("evaluation", "logits_to_keep", "tuple_output"))
def test_a_forward_the_fused_route_cannot_score_runs_the_stock_head(forward):
    """Installed or not, the logits every other forward needs come from the head the run already had."""
    model = _carried(_wrapper())
    assert _install(model, dict(SCOPED))
    calls, hook = _head_calls(model)
    inputs, kwargs = INPUTS, {"labels": _labels()}
    if forward == "evaluation":
        model.eval()
    elif forward == "logits_to_keep":
        kwargs["logits_to_keep"] = IDS.size(1)
    else:
        kwargs["return_dict"] = False
    outputs = model(**inputs, **kwargs)
    hook.remove()

    assert calls == [1], f"a {forward} forward skipped the stock head"
    logits = outputs[1] if forward == "tuple_output" else outputs.logits
    assert logits is not None and logits.dim() == 3


def test_the_trainers_loss_metrics_read_the_fused_moment():
    """With no logits to reduce, the trainer takes the accuracy and the entropy the fused forward already summed."""
    model = _carried(_wrapper())
    labels = _labels()
    stock_metrics, fused_metrics = WorldMetrics(), WorldMetrics()
    _record_loss_metrics(stock_metrics, model(**INPUTS, labels=labels), INPUTS, labels, None, training=True)
    assert _install(model, dict(SCOPED))
    _record_loss_metrics(fused_metrics, model(**INPUTS, labels=labels), INPUTS, labels, None, training=True)
    with fake_world(stock_metrics):
        stock = stock_metrics.flush()
    with fake_world(fused_metrics):
        fused = fused_metrics.flush()

    assert fused["mean_token_accuracy"] == pytest.approx(stock["mean_token_accuracy"])
    assert fused["entropy"] == pytest.approx(stock["entropy"], rel=1e-2)


def test_the_env_switch_asks_for_the_head_a_row_config_cannot(monkeypatch):
    """A reference row's config is a kit file the fingerprint covers, so the request it cannot carry is read from the
    environment for the whole run: the same flags the config key produces, and nothing else changes."""
    applier = _recording_applier(monkeypatch, "gemma4_text")
    config = _config("gemma4")
    with patch.dict(os.environ, {dispatch.WRAPPER_FUSED_HEAD_ENV: "1"}):
        applied = dispatch.apply_liger_kernel(config, {})

    assert applier.calls == [applied]
    assert _loss_flags(applied) == SCOPED, "the tower keeps the scoped CE until the head installs"
    assert getattr(config, LIGER_WRAPPER_HEAD_ATTR) == "gemma4"


def test_the_env_switch_asks_for_nothing_unless_it_is_set(monkeypatch):
    """Unset is off: a run that did not ask keeps the logits plane the stock head builds."""
    applier = _recording_applier(monkeypatch, "gemma4_text")
    config = _config("gemma4")
    monkeypatch.delenv(dispatch.WRAPPER_FUSED_HEAD_ENV, raising=False)
    applied = dispatch.apply_liger_kernel(config, {})

    assert applier.calls == [applied]
    assert getattr(config, LIGER_WRAPPER_HEAD_ATTR, None) is None


def test_the_env_switch_on_a_model_with_no_route_warns_and_keeps_the_scoped_loss(monkeypatch, caplog):
    """A composite whose own head has no route cannot be scored, and the switch must not read as an applied kernel."""
    applier = _recording_applier(monkeypatch, "qwen4_exp_text")
    config = _config("qwen4_exp")
    with patch.dict(os.environ, {dispatch.WRAPPER_FUSED_HEAD_ENV: "1"}), caplog.at_level(logging.WARNING):
        applied = dispatch.apply_liger_kernel(config, {})

    assert applier.calls == [applied]
    assert _loss_flags(applied) == SCOPED
    assert getattr(config, LIGER_WRAPPER_HEAD_ATTR, None) is None
    assert any(dispatch.WRAPPER_FUSED_HEAD_ENV in record.getMessage() for record in caplog.records)


class _TrainingConfig:
    """The two fields TRL's flag reconciliation writes, and nothing else the run reads at that point."""

    use_liger_kernel = True
    liger_kernel_config = None


def _installed():
    """A composite running the fused head, with the applied config stamped on the copy the model carries."""
    model = _carried(_wrapper())
    applied = dict(SCOPED)
    assert _install(model, applied)
    dispatch.set_config_field_run_scoped(model.config, dispatch.LIGER_APPLIED_CONFIG_ATTR, dict(applied))
    return model, applied


def test_the_config_hf_reapplies_with_cannot_rebind_the_installed_head():
    """HF re-applies Liger at `train()`, and upstream's applier rebinds `forward` on the composite over the install: the
    config the trainer is handed claims no fused loss, and the same call with the request left in takes the head."""
    model, applied = _installed()
    training_config = _TrainingConfig()
    dispatch.finalize_liger_after_direct_load(training_config, True, model)

    assert training_config.use_liger_kernel is True, "TRL slices logits off while the fused loss is the model's"
    assert applied["fused_linear_cross_entropy"] is True, "the run's own record of the kernel stays"
    assert training_config.liger_kernel_config["fused_linear_cross_entropy"] is False, (
        "the re-application must not be asked for a head the toolkit installed"
    )

    apply_liger_kernel_to_gemma4(model=model, **training_config.liger_kernel_config)
    assert model.forward.__func__ is wrapper_head_forward, "upstream bound its own forward over the fused head"

    apply_liger_kernel_to_gemma4(
        model=model, **{**training_config.liger_kernel_config, "fused_linear_cross_entropy": True}
    )
    assert model.forward.__func__ is not wrapper_head_forward, "the check does not see the swap it guards against"


def test_a_stock_head_leaves_the_reapplication_its_fused_loss():
    """Without an install there is no head of ours to protect, so the config is handed on as it was."""
    model = _wrapper()
    dispatch.set_config_field_run_scoped(model.config, dispatch.LIGER_APPLIED_CONFIG_ATTR, dict(FUSED))
    training_config = _TrainingConfig()
    dispatch.finalize_liger_after_direct_load(training_config, True, model)

    assert training_config.use_liger_kernel is True
    assert training_config.liger_kernel_config["fused_linear_cross_entropy"] is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
