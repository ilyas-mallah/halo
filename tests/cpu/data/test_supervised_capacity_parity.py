#!/usr/bin/env python
"""A batch that hands the head its supervised positions at a fixed count scores exactly the batch that hands it every
position: the loss to an fp32 ulp, every parameter gradient bit for bit, and the padded slots carry no gradient at all,
so which untrained position fills a pad slot cannot change the step.
"""

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.data.collators.supervised_capacity import find_capacity_selection, resolve_supervised_capacity
from tests.common.models import TINY_QWEN3_CONFIG

IGNORE = -100
LENGTH = 20
# A row trains a run of the given length in the middle, so row 0 trains the most and a batch of three mixes counts.
TRAINED = (11, 8, 5)


def _labels(rows: int, first_trained: bool) -> torch.Tensor:
    """``[rows, LENGTH]`` labels whose trained next-token positions are a run in the middle, with the masked spans a
    completion mask leaves. The last position is never trained, since it predicts nothing."""
    generator = torch.Generator().manual_seed(rows)
    labels = torch.randint(1, 1000, (rows, LENGTH), generator=generator)
    for row in range(rows):
        count = TRAINED[row]
        labels[row, : LENGTH - 1 - count] = IGNORE
        labels[row, LENGTH - 1 :] = IGNORE
        # A hole inside the run, so a row's positions are not one contiguous span.
        labels[row, LENGTH - 1 - count] = IGNORE
    if not first_trained:
        labels[:, 0] = IGNORE
    return labels


def _model(dtype: torch.dtype) -> Qwen3ForCausalLM:
    """A tiny Qwen3 whose parameters are built in ``dtype``, so the arm runs the arithmetic the row would."""
    torch.manual_seed(0)
    default = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        return Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG)).train()
    finally:
        torch.set_default_dtype(default)


def _step(model, inputs: dict) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
    """The batch's loss, every parameter's gradient, and the gradient the head's own projection took on its input."""
    seen: list[torch.Tensor] = []
    handle = model.lm_head.register_full_backward_hook(
        lambda module, grad_input, grad_output: seen.append(grad_input[0])
    )
    try:
        model.zero_grad(set_to_none=True)
        loss = model(**inputs).loss
        loss.backward()
    finally:
        handle.remove()
    gradients = {name: parameter.grad.detach().clone() for name, parameter in model.named_parameters()}
    assert all(gradient is not None for gradient in gradients.values())
    return loss.detach().clone(), gradients, seen[0]


def _one_ulp(value: torch.Tensor) -> float:
    """The gap to the next value of the loss's own dtype, which is the last bit a parity claim can ask for."""
    return float(torch.nextafter(value, torch.full_like(value, float("inf"))) - value)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("rows", [1, 3])
@pytest.mark.parametrize("padding", [0, 1, 6])
@pytest.mark.parametrize("first_trained", [True, False], ids=["first", "masked_first"])
def test_the_selected_positions_score_the_full_projection(dtype, rows, padding, first_trained):
    labels = _labels(rows, first_trained)
    input_ids = torch.randint(1, 1000, labels.shape, generator=torch.Generator().manual_seed(1))
    attention = torch.ones_like(input_ids)
    capacity = resolve_supervised_capacity(labels.tolist()) + padding
    selection = find_capacity_selection(labels, capacity)
    assert selection is not None
    positions, targets = selection
    assert positions.shape == targets.shape == (rows, capacity)

    assert next(_model(dtype).parameters()).dtype == dtype
    full_loss, full_gradients, _ = _step(
        _model(dtype), {"input_ids": input_ids, "attention_mask": attention, "labels": labels}
    )
    model = _model(dtype)
    loss, gradients, head_gradient = _step(
        model,
        {
            "input_ids": input_ids,
            "attention_mask": attention,
            "labels": labels,
            "logits_to_keep": positions,
            "shift_labels": targets,
        },
    )

    # The two means add the same per row losses in trees of different width, so they land within an ulp or two, and
    # the relative bound keeps that from admitting a dropped scale or a mean over the wrong count.
    difference = abs(float(loss) - float(full_loss))
    assert difference <= 2 * max(_one_ulp(loss), _one_ulp(full_loss))
    assert difference <= abs(float(full_loss)) * 2**-20
    for name, gradient in full_gradients.items():
        torch.testing.assert_close(
            gradients[name], gradient, rtol=0, atol=0, msg=f"{name} differs at {capacity} slots"
        )
    # A pad slot scores nothing, so the head's input gradient is exactly zero there and the projection adds no row.
    slots = head_gradient.reshape(rows, capacity, -1)
    for row in range(rows):
        assert torch.count_nonzero(slots[row][targets[row] == IGNORE]) == 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_which_untrained_position_fills_a_pad_slot_cannot_change_the_step(dtype):
    labels = _labels(rows=3, first_trained=True)
    input_ids = torch.randint(1, 1000, labels.shape, generator=torch.Generator().manual_seed(1))
    attention = torch.ones_like(input_ids)
    capacity = resolve_supervised_capacity(labels.tolist()) + 6
    selection = find_capacity_selection(labels, capacity)
    assert selection is not None
    positions, targets = selection
    # The pad slots are the row's earliest untrained positions; the reverse order names other untrained ones.
    filled = positions.clone()
    for row in range(labels.shape[0]):
        pad = targets[row] == IGNORE
        filled[row, pad] = positions[row, pad].flip(0)
    assert not torch.equal(filled, positions)

    def run(selection) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        loss, gradients, _ = _step(
            _model(dtype),
            {
                "input_ids": input_ids,
                "attention_mask": attention,
                "labels": labels,
                "logits_to_keep": selection,
                "shift_labels": targets,
            },
        )
        return loss, gradients

    loss, gradients = run(positions)
    other_loss, other_gradients = run(filled)
    assert torch.equal(loss, other_loss)
    for name, gradient in gradients.items():
        assert torch.equal(other_gradients[name], gradient), name


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
