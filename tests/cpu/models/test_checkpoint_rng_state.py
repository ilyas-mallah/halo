#!/usr/bin/env python
"""A checkpoint skips the CUDA generator roundtrip only where nothing in the forward draws a random number."""

import pytest
from torch import nn

from halo.models.gradient_checkpointing import draws_random_numbers, enable_scoped_gradient_checkpointing


class _Config:
    def __init__(self, **fields):
        self.fields = fields

    def to_dict(self):
        return {"text_config": self.fields}


class _Model(nn.Module):
    def __init__(self, config=None, dropout=0.0):
        super().__init__()
        self.layer, self.config, self.seen = nn.Sequential(nn.Linear(2, 2), nn.Dropout(dropout)), config, []
        self.layer._gradient_checkpointing_func = lambda function, *a, **k: function(*a, **k)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None, every_n_layers=1, offload=False):
        self.seen.append(gradient_checkpointing_kwargs)


@pytest.mark.parametrize(
    "model, draws",
    [
        (_Model(), False),
        (_Model(_Config(attention_dropout=0.0, hidden_size=8)), False),
        (_Model(dropout=0.1), True),
        (_Model(_Config(attention_dropout=0.1)), True),
        (_Model(_Config(router_jitter_noise=0.01)), True),
    ],
)
def test_random_draws_are_read_from_modules_and_config(model, draws):
    assert draws_random_numbers(model) is draws


@pytest.mark.parametrize("env, expected", [(None, None), ("1", None), ("0", False)])
def test_the_roundtrip_is_dropped_only_on_request_for_a_model_without_draws(monkeypatch, env, expected):
    monkeypatch.delenv("HALO_CHECKPOINT_RNG", raising=False)
    if env:
        monkeypatch.setenv("HALO_CHECKPOINT_RNG", env)
    model = _Model()
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    kwargs = model.seen[0]
    assert kwargs.get("preserve_rng_state") is expected


def test_a_model_with_dropout_and_an_explicit_choice_keep_it():
    drawing, explicit = _Model(dropout=0.1), _Model()
    enable_scoped_gradient_checkpointing(drawing, gradient_checkpointing_kwargs={"use_reentrant": True})
    enable_scoped_gradient_checkpointing(
        explicit, gradient_checkpointing_kwargs={"use_reentrant": True, "preserve_rng_state": True}
    )
    assert "preserve_rng_state" not in drawing.seen[0]
    assert explicit.seen[0]["preserve_rng_state"] is True
