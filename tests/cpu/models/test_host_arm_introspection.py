"""The step loop's per-micro-batch host walks: the base-model unwrap runs once per model object, and an offline GRPO
micro-batch re-enters train mode only when some module is not already training."""

import types

import pytest
import torch
from peft import LoraConfig, get_peft_model
from torch import nn

from halo.models.gradient_checkpointing_plan import plan_layers
from halo.models.introspection import unwrapping
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers, hidden_state_backbone
from halo.models.introspection.unwrapping import base_transformers_model, cached_base_transformers_model
from halo.trainers.grpo.offline.trainer import _train_if_changed
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model


class _Wrapper(nn.Module):
    """A ``.module`` wrapper, as DDP and ``DataParallel`` spell one."""

    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module


def _tiny() -> nn.Module:
    return nn.Sequential(nn.Linear(2, 2), nn.Dropout(0.5))


def test_the_base_model_is_unwrapped_once_per_model_object(monkeypatch):
    calls = []
    real = base_transformers_model
    monkeypatch.setattr(unwrapping, "base_transformers_model", lambda model: calls.append(model) or real(model))
    first, second = _tiny(), _tiny()
    wrapped = _Wrapper(first)
    assert [cached_base_transformers_model(m) for m in (wrapped, wrapped, first, second, second)] == [
        first,
        first,
        first,
        second,
        second,
    ]
    assert calls == [wrapped, first, second], "a new model object is walked, a seen one is not"


def test_the_cached_walks_follow_the_model_they_are_asked_about():
    """Two models of one family, one of them under PEFT, each answer their own backbone and layers."""
    torch.manual_seed(0)
    family = TINY_DENSE_FAMILIES[sorted(TINY_DENSE_FAMILIES)[0]]
    first, second = tiny_family_model(family), tiny_family_model(family)
    adapted = get_peft_model(second, LoraConfig(r=2, target_modules=["q_proj"]))
    for _ in range(2):
        assert hidden_state_backbone(first) is first.base_model
        assert hidden_state_backbone(adapted) is second.base_model
        assert plan_layers(first) == list(decoder_layers(backbone_with_layers(first)))
        assert plan_layers(adapted) == list(decoder_layers(backbone_with_layers(second)))
    assert plan_layers(first)[0] is not plan_layers(adapted)[0]


def test_a_dropped_model_takes_its_cache_entry_with_it():
    model = _tiny()
    cached_base_transformers_model(_Wrapper(model))
    wrapper = _Wrapper(model)
    cached_base_transformers_model(wrapper)
    count = len(unwrapping._base_models)
    del wrapper
    assert len(unwrapping._base_models) == count - 1


@pytest.mark.parametrize("child_training", [True, False])
def test_train_mode_is_entered_only_when_a_module_is_not_training(child_training):
    model = _tiny()
    model.train()
    model[1].training = child_training
    entered = []
    model.train = types.MethodType(_train_if_changed, model)
    stock_child_train = model[1].train
    model[1].train = lambda mode=True: entered.append(mode) or stock_child_train(mode)
    assert model.train() is model
    assert entered == ([] if child_training else [True])
    assert all(module.training for module in model.modules())


def test_eval_and_a_restored_mode_go_through_the_stock_train():
    model = _tiny()
    model.train = types.MethodType(_train_if_changed, model)
    model.eval()
    assert not any(module.training for module in model.modules())
    model.train(True)
    assert all(module.training for module in model.modules())
    model.train(False)
    assert not any(module.training for module in model.modules())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
