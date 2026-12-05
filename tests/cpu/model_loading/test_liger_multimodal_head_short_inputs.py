#!/usr/bin/env python
"""The fused head on short ordinary inputs, held against the stock head of the same composite: at no length or batch may
it raise where stock does not, or score NaN where stock scores a finite loss, and a window with no supervised row, where
stock divides 0 by 0, scores 0.0 with finite zero gradients."""

import math
from dataclasses import dataclass
from unittest.mock import patch

import pytest
import torch

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.liger.multimodal_head import (
    LIGER_WRAPPER_HEAD_ATTR,
    _nonzero_count,
    install_wrapper_head_loss,
    wrapper_head_loss,
)
from halo.models.head_transform import HeadTransform
from halo.trainers.metrics.world_metrics import WorldMetrics
from halo.trainers.sft import _record_loss_metrics
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES, tiny_family_model
from tests.common.world_metrics import fake_world

CAP = 30.0
VOCAB = 128
LENGTHS = (1, 2, 3, 100, 127, 128, 129, 3000)
BATCHES = (1, 3)
# `none` supervises nothing, `row0_none` leaves the first row of a batch with no supervised position.
LABEL_MODES = ("all", "none", "row0_none")
# What the trainer hands the forward: no count, or the count over `labels[..., 1:]` that `_get_num_items_in_batch` takes.
ITEM_MODES = ("no_count", "trainer_count")
LOSS_REL = 1e-3
GRAD_REL = 2e-2


@dataclass
class Step:
    """One forward and backward: the loss, every parameter gradient, and how often the stock head's projection ran."""

    loss: float
    grads: dict[str, torch.Tensor]
    head_calls: int


def _model():
    """The composite in BF16, so the cap chain rounds as a run's does, with a softcapped tied head."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_VLM_FAMILIES["gemma4"], overrides={"final_logit_softcapping": CAP})
    return model.to(torch.bfloat16).train()


def _inputs(length: int, batch: int, labels: str, items: str) -> dict:
    generator = torch.Generator().manual_seed(1000 * length + batch)
    ids = torch.randint(1, VOCAB, (batch, length), generator=generator)
    targets = ids.clone()
    if labels == "none":
        targets[:] = LABEL_IGNORE_INDEX
    elif labels == "row0_none":
        targets[0] = LABEL_IGNORE_INDEX
    inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": targets}
    if items == "trainer_count":
        inputs["num_items_in_batch"] = targets[..., 1:].ne(LABEL_IGNORE_INDEX).sum()
    return inputs


def _supervised(inputs: dict) -> int:
    return int(inputs["labels"][..., 1:].ne(LABEL_IGNORE_INDEX).sum())


def _step(model, inputs: dict) -> Step:
    model.zero_grad(set_to_none=True)
    calls: list[int] = []
    hook = model.lm_head.register_forward_hook(lambda *args: calls.append(1))
    try:
        loss = model(**inputs).loss
        loss.backward()
    finally:
        hook.remove()
    grads = {name: p.grad.detach().float().clone() for name, p in model.named_parameters() if p.grad is not None}
    return Step(float(loss.detach()), grads, len(calls))


def _install_head(model) -> None:
    setattr(model.config, LIGER_WRAPPER_HEAD_ATTR, "gemma4")
    with patch.object(torch.cuda, "is_available", lambda: True):
        assert install_wrapper_head_loss(model, {"cross_entropy": True})


def _finite(step: Step) -> bool:
    return all(bool(torch.isfinite(g).all()) for g in step.grads.values())


def _embedding_error(stock: Step, head: Step) -> float:
    """The tied head's gradient is the whole head's: the relative gap of the embedding gradient between the two."""
    name = next(key for key in stock.grads if key.endswith("embed_tokens.weight") and key in head.grads)
    return float((stock.grads[name] - head.grads[name]).norm() / stock.grads[name].norm())


CASES = [
    pytest.param(length, batch, labels, items, id=f"len{length}-batch{batch}-{labels}-{items}")
    for length in LENGTHS
    for batch in BATCHES
    for labels in LABEL_MODES
    for items in ITEM_MODES
    # A batch of one has no other row to supervise beside an unsupervised first one.
    if not (labels == "row0_none" and batch == 1)
]


@pytest.mark.parametrize("length, batch, labels, items", CASES)
def test_the_fused_head_is_never_worse_than_the_stock_head_on_a_short_input(length, batch, labels, items):
    """Stock first, then the same model with the head installed: the stock head reads 0 / 0 at a window nothing
    supervises, the fused head reads 0.0, and everywhere stock is finite the two agree."""
    model = _model()
    inputs = _inputs(length, batch, labels, items)
    stock = _step(model, inputs)
    _install_head(model)
    head = _step(model, inputs)

    assert stock.head_calls == 1, "the stock forward never projected through the head"
    assert head.head_calls == 0, "the fused forward called the head it replaced"
    assert math.isnan(stock.loss) == (_supervised(inputs) == 0), "stock is NaN where nothing is supervised, only there"
    assert _finite(head)
    if not math.isnan(stock.loss):
        assert _finite(stock)
        assert head.loss == pytest.approx(stock.loss, rel=LOSS_REL)
        assert _embedding_error(stock, head) < GRAD_REL
    else:
        assert head.loss == 0.0
        assert all(float(g.abs().max()) == 0.0 for g in head.grads.values()), "a window with no label moved a weight"


@pytest.mark.parametrize(
    "count, expected",
    [
        (torch.tensor(0), 1),
        (torch.tensor(5), 5),
        (torch.tensor(0.0), 1.0),
        (torch.tensor(0.5), 0.5),
        (0, 1),
        (7, 7),
        (0.0, 1),
        (0.25, 0.25),
    ],
)
def test_only_a_zero_count_is_read_as_one(count, expected):
    """A count that is not zero keeps the stock denominator bit for bit: no fractional or small count is floored."""
    assert float(_nonzero_count(count)) == expected


@pytest.mark.parametrize("batch", BATCHES)
def test_the_head_loss_of_an_empty_window_is_zero_with_a_zero_gradient(batch):
    """The head function alone, on hidden states of one position: the row chunk planner sees no rows."""
    head = torch.nn.Linear(16, VOCAB, bias=False).to(torch.bfloat16)
    hidden = torch.randn(batch, 1, 16, dtype=torch.bfloat16, requires_grad=True)
    labels = torch.randint(0, VOCAB, (batch, 1))
    for count in (None, torch.tensor(0), 0):
        terms = wrapper_head_loss(head, HeadTransform(softcap=CAP), hidden, labels, num_items_in_batch=count)
        assert float(terms.loss.detach()) == 0.0 and float(terms.token_accuracy) == 0.0
        terms.loss.backward()
        assert hidden.grad is None or float(hidden.grad.abs().max()) == 0.0
        hidden.grad = None


def _metrics(inputs: dict, outputs) -> dict:
    metrics = WorldMetrics()
    _record_loss_metrics(metrics, outputs, inputs, inputs["labels"], None, training=True)
    with fake_world(metrics):
        return metrics.flush()


@pytest.mark.parametrize("length", (1, 3))
def test_the_trainers_metrics_of_a_no_label_window_stay_finite_on_the_fused_head(length):
    """The accuracy and entropy the trainer records divide by the supervised count: a window with none reads finite."""
    model = _model()
    inputs = _inputs(length, 1, "none", "trainer_count")
    _install_head(model)
    flushed = _metrics(inputs, model(**inputs))

    assert all(
        math.isfinite(float(value)) for key, value in flushed.items() if key in ("mean_token_accuracy", "entropy")
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
