#!/usr/bin/env python
"""Qwen3 on the row's loss path (transformers' own forward, plain cross entropy over materialized logits) projects only
the supervised positions when handed them as ``logits_to_keep`` with their targets as ``shift_labels``. Positions padded
to a fixed count score nothing: the loss and every gradient match the full projection, and the head's input gradient is
zero on every padded slot."""

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.data.collators.supervised_capacity import find_capacity_selection
from tests.common.models import TINY_QWEN3_CONFIG

IGNORE = -100
# Relative L2 differences against the full projection, a few ulps of the dtype's accumulation.
TOLERANCES = {torch.float32: 1e-5, torch.bfloat16: 3e-2}


def _model(dtype) -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    return Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG)).to(dtype).train()


def _batch(batch: int, length: int, first_trained: bool):
    generator = torch.Generator().manual_seed(1)
    input_ids = torch.randint(0, TINY_QWEN3_CONFIG["vocab_size"], (batch, length), generator=generator)
    labels = input_ids.clone()
    # Unequal prompts per row, so the rows hold different counts; a prompt of none keeps position 0 trained.
    for row in range(batch):
        labels[row, : (0 if first_trained and row == 0 else 8 + 4 * row)] = IGNORE
    labels[:, length // 2 : length // 2 + 2] = IGNORE
    return input_ids, labels


def _score(model, input_ids, labels, **selection):
    """``(output, parameter gradients, the head's input gradient)`` of one scored forward and backward."""
    held = []

    def keep_head_input(module, args):
        args[0].retain_grad()
        held.append(args[0])

    handle = model.lm_head.register_forward_pre_hook(keep_head_input)
    model.zero_grad(set_to_none=True)
    count = int((labels[:, 1:] != IGNORE).sum())
    output = model(input_ids=input_ids, labels=labels, num_items_in_batch=count, **selection)
    output.loss.backward()
    handle.remove()
    grads = {name: parameter.grad.detach().clone() for name, parameter in model.named_parameters()}
    return output, grads, held[0].grad


def _relative(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return float((actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-12))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("extra", [0, 1, 6])
@pytest.mark.parametrize("first_trained", [False, True])
def test_padded_positions_match_the_full_projection(dtype, batch, extra, first_trained):
    model = _model(dtype)
    input_ids, labels = _batch(batch, 40, first_trained)
    per_row = (labels[:, 1:] != IGNORE).sum(dim=1)
    capacity = min(int(per_row.max()) + extra, input_ids.shape[1])
    positions, targets = find_capacity_selection(labels, capacity)

    base, base_grads, base_head_grad = _score(model, input_ids, labels)
    kept, kept_grads, kept_head_grad = _score(model, input_ids, labels, logits_to_keep=positions, shift_labels=targets)

    assert kept.logits.shape == (batch, capacity, TINY_QWEN3_CONFIG["vocab_size"])
    tolerance = TOLERANCES[dtype]
    assert abs(float(kept.loss) - float(base.loss)) <= tolerance * abs(float(base.loss))
    for name, grad in base_grads.items():
        assert _relative(kept_grads[name], grad) <= tolerance, name
    # The head's input gradient at each kept slot is the full projection's at that position; padded slots hold none.
    trained = targets != IGNORE
    assert torch.count_nonzero(kept_head_grad[~trained]) == 0
    gathered = torch.take_along_dim(base_head_grad, positions[..., None], dim=1)
    assert _relative(kept_head_grad, gathered) <= tolerance
    assert int(trained.sum()) == int(per_row.sum())


def test_a_padded_tail_changes_no_parameter_gradient_bit_beyond_the_reduction_order():
    """In fp32 the padded and the exactly sized selections reduce over the same values: the loss and the gradients agree
    to a few ulps."""
    model = _model(torch.float32)
    input_ids, labels = _batch(2, 40, False)
    exact = int((labels[:, 1:] != IGNORE).sum(dim=1).max())
    outputs = []
    for capacity in (exact, exact + 3):
        positions, targets = find_capacity_selection(labels, capacity)
        outputs.append(_score(model, input_ids, labels, logits_to_keep=positions, shift_labels=targets))
    (tight, tight_grads, _), (padded, padded_grads, _) = outputs
    torch.testing.assert_close(padded.loss, tight.loss, rtol=1e-6, atol=0)
    for name, grad in tight_grads.items():
        assert _relative(padded_grads[name], grad) <= 1e-6, name


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
