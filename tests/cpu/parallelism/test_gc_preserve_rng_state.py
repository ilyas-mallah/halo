#!/usr/bin/env python
"""A checkpoint stashes the CPU generator and every device generator around each call, and restores them in the
recompute, only so a draw the original pass made is made again. Inkling 2's text tower draws nothing, so the enable
turns the stash off for it from ``halo/``, which no row config can express because the row config is rendered for both
sides. Everything else keeps the stash, a dropout above zero wherever it is declared included, and a run that names the
setting keeps its own value."""

import types

import pytest
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from halo.models.gradient_checkpointing import RNG_FREE_TEXT_TYPES, enable_scoped_gradient_checkpointing


class _Recorder(nn.Module):
    """A tower whose ``gradient_checkpointing_enable`` records the kwargs it was handed."""

    def __init__(self, config) -> None:
        super().__init__()
        self.config = config
        self.linear = nn.Linear(4, 4)
        self.linear._gradient_checkpointing_func = checkpoint
        self.received: dict | None = None

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None, **named):
        self.received = gradient_checkpointing_kwargs
        return self


def _enabled_kwargs(config) -> dict:
    model = _Recorder(config)
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    assert model.received is not None, "the enable passed no checkpoint kwargs"
    return model.received


def test_an_inkling_tower_turns_the_generator_stash_off():
    assert "inkling2_text" in RNG_FREE_TEXT_TYPES
    kwargs = _enabled_kwargs(types.SimpleNamespace(model_type="inkling2_text", attention_dropout=0.0))
    assert kwargs["preserve_rng_state"] is False, kwargs
    assert kwargs["use_reentrant"] is True, "the run's own checkpoint kwargs were dropped"


@pytest.mark.parametrize("model_type", ["inkling2_loop_text", "inkling2_loop"])
def test_a_mini_tower_turns_the_generator_stash_off(model_type):
    assert model_type in RNG_FREE_TEXT_TYPES
    kwargs = _enabled_kwargs(types.SimpleNamespace(model_type=model_type, attention_dropout=0.0))
    assert kwargs["preserve_rng_state"] is False, kwargs
    kept = _enabled_kwargs(types.SimpleNamespace(model_type=model_type, attention_dropout=0.1))
    assert kept["preserve_rng_state"] is True, "a Mini dropout above zero must keep the stash"


def test_a_dropout_module_above_zero_keeps_the_stash():
    model = _Recorder(types.SimpleNamespace(model_type="inkling2_text"))
    model.add_module("dropout", nn.Dropout(0.1))
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={})
    assert model.received["preserve_rng_state"] is True


def test_a_dropout_setting_above_zero_keeps_the_stash():
    kwargs = _enabled_kwargs(types.SimpleNamespace(model_type="inkling2_text", attention_dropout=0.1))
    assert kwargs["preserve_rng_state"] is True


def test_a_table_of_sublayers_keeps_the_stash():
    config = types.SimpleNamespace(
        model_type="inkling2", text_config=types.SimpleNamespace(model_type="inkling2_text", hidden_dropout=0.05)
    )
    assert _enabled_kwargs(config)["preserve_rng_state"] is True


def test_another_family_keeps_the_stash():
    assert _enabled_kwargs(types.SimpleNamespace(model_type="qwen3"))["preserve_rng_state"] is True


def test_a_run_that_names_the_stash_keeps_its_own_value():
    model = _Recorder(types.SimpleNamespace(model_type="inkling2_text"))
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"preserve_rng_state": True})
    assert model.received["preserve_rng_state"] is True


def _step(preserve_rng_state: bool) -> tuple[float, list[torch.Tensor]]:
    """One forward, backward and gradient read of a checkpointed block whose forward draws nothing."""
    torch.manual_seed(0)
    block = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 8))
    states = torch.randn(4, 8, requires_grad=True)
    out = checkpoint(block, states, use_reentrant=True, preserve_rng_state=preserve_rng_state)
    loss = out.square().mean()
    loss.backward()
    return loss.item(), [parameter.grad.clone() for parameter in block.parameters()]


def test_the_stash_changes_no_loss_and_no_gradient_when_nothing_draws():
    stashed_loss, stashed_gradients = _step(preserve_rng_state=True)
    free_loss, free_gradients = _step(preserve_rng_state=False)
    assert stashed_loss == free_loss
    for stashed, free in zip(stashed_gradients, free_gradients, strict=True):
        assert torch.equal(stashed, free), "the two stash settings trained different numbers"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
