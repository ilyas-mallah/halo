#!/usr/bin/env python
"""The fused head on supervised rows alone matches the full projection: the same loss and the same gradients, the
hidden gradient kept at zero on ignored positions. Liger's kernel is Triton-only, so torch runs its contraction."""

import pytest
import torch
import torch.nn.functional as F
from transformers import Cohere2Config, Cohere2ForCausalLM
from transformers.loss.loss_utils import ForCausalLMLoss

from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.cross_entropy import supervised_rows
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from tests.common.models import TINY_ALTERNATING_SLIDING_CONFIG

# Stated tolerances between the gathered path and the full projection, both in torch on CPU: a relative loss
# difference and relative L2 gradient differences.
TOLERANCES = {
    torch.float32: {"loss": 1e-6, "hidden": 1e-4, "weight": 1e-4},
    torch.bfloat16: {"loss": 5e-3, "hidden": 2e-2, "weight": 2e-2},
}
IGNORE = -100


def _torch_kernel_loss(hidden_states, lm_head_weight, labels, hidden_size, shift_labels=None, **kwargs):
    """``LigerForCausalLMLoss``'s contraction on any device: the rows it was handed, each scored against its own
    target, summed and divided by the batch's supervised count."""
    rows = hidden_states.reshape(-1, hidden_size)
    if shift_labels is None:
        shift_labels = F.pad(labels, (0, 1), value=IGNORE)[..., 1:]
    targets = shift_labels.reshape(-1)
    assert rows.shape[0] == targets.numel(), "the kernel scores one target per hidden row"
    logits = rows @ lm_head_weight.T
    loss = F.cross_entropy(logits.float(), targets, ignore_index=IGNORE, reduction="sum")
    count = kwargs.get("num_items_in_batch")
    accuracy = (logits.argmax(-1) == targets).float().mean()
    return loss / (count if count is not None else (targets != IGNORE).sum()), None, accuracy, None


def _torch_full_loss(hidden_states, lm_head_weight, labels, hidden_size, shift_labels=None, **kwargs):
    """The ungathered base: every row projected, the shift applied per row as ``ForCausalLMLoss`` does."""
    logits = hidden_states @ lm_head_weight.T
    loss = ForCausalLMLoss(logits, labels, vocab_size=logits.shape[-1], shift_labels=shift_labels, **kwargs)
    targets = F.pad(labels, (0, 1), value=IGNORE)[..., 1:]
    trained = targets.ne(IGNORE)
    accuracy = ((logits.argmax(-1) == targets) & trained).sum() / trained.sum()
    return loss, None, accuracy, None


def _tiny_model(dtype, kernel, monkeypatch):
    torch.manual_seed(0)
    model = Cohere2ForCausalLM(Cohere2Config(**TINY_ALTERNATING_SLIDING_CONFIG)).to(dtype).train()
    spec = next(spec for spec in LIGER_FAMILY_SPECS if "cohere2" in spec.model_types)
    apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})
    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", kernel)
    return model


def _batch(model, batch: int, length: int):
    generator = torch.Generator().manual_seed(1)
    input_ids = torch.randint(0, model.config.vocab_size, (batch, length), generator=generator)
    labels = input_ids.clone()
    # Unequal prompt lengths per row, so each row's first supervised position differs.
    for row in range(batch):
        labels[row, : 2 + row] = IGNORE
    return input_ids, labels


def _relative(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return float((actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-12))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("batch", [1, 2, 3])
def test_supervised_head_matches_the_full_projection(monkeypatch, dtype, batch):
    model = _tiny_model(dtype, _torch_kernel_loss, monkeypatch)
    input_ids, labels = _batch(model, batch, 9)
    hidden = model.model(input_ids=input_ids).last_hidden_state.detach().requires_grad_()
    hidden_base = hidden.detach().clone().requires_grad_()
    weight = model.lm_head.weight
    count = int(labels[:, 1:].ne(IGNORE).sum())

    transform = cross_entropy.resolve_head_transform(model)

    # The base hands every row to the contraction; the lever only the supervised rows.
    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", _torch_full_loss)
    loss_base, _ = cross_entropy._fused_causal_lm_loss(
        model, transform, hidden_base, labels, None, {"num_items_in_batch": count}, supervised_head=False
    )
    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", _torch_kernel_loss)
    loss, accuracy = cross_entropy._fused_causal_lm_loss(
        model, transform, hidden, labels, None, {"num_items_in_batch": count}, supervised_head=True
    )
    tolerance = TOLERANCES[dtype]
    assert abs(float(loss) - float(loss_base)) <= tolerance["loss"] * abs(float(loss_base))
    assert 0 <= float(accuracy) <= 1

    hidden_grad, weight_grad = torch.autograd.grad(loss, (hidden, weight))
    hidden_grad_base, weight_grad_base = torch.autograd.grad(loss_base, (hidden_base, weight))
    trained = F.pad(labels, (0, 1), value=IGNORE)[..., 1:].ne(IGNORE)
    assert not trained[:, -1].any()
    assert torch.count_nonzero(hidden_grad[~trained]) == 0
    assert _relative(hidden_grad, hidden_grad_base) <= tolerance["hidden"]
    assert _relative(weight_grad, weight_grad_base) <= tolerance["weight"]


def test_supervised_rows_select_each_rows_own_targets():
    hidden = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3)
    labels = torch.tensor([[5, 6, IGNORE, 8], [IGNORE, IGNORE, 9, IGNORE]])
    rows, targets = supervised_rows(hidden, labels, None, IGNORE)
    # Position 0 of row 0 targets label 6, position 2 of row 0 label 8, position 1 of row 1 label 9.
    assert targets.tolist() == [6, 8, 9]
    assert rows.tolist() == [hidden[0, 0].tolist(), hidden[0, 2].tolist(), hidden[1, 1].tolist()]
    assert supervised_rows(hidden, None, labels[:, 1:], IGNORE)[1].tolist() == [6, 8, 9]


def test_supervised_rows_keeps_final_positions_with_full_length_shift_labels():
    hidden = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3)
    shift_labels = torch.tensor([[IGNORE, 6, IGNORE, 8], [9, IGNORE, IGNORE, 10]])

    rows, targets = supervised_rows(hidden, None, shift_labels, IGNORE)

    torch.testing.assert_close(rows, hidden[shift_labels.ne(IGNORE)])
    assert targets.tolist() == [6, 8, 9, 10]


def test_supervised_rows_rejects_misaligned_shift_labels():
    hidden = torch.zeros(2, 4, 3)

    with pytest.raises(ValueError, match=r"expects shift_labels with shape .*got"):
        supervised_rows(hidden, None, torch.zeros(1, 8, dtype=torch.long), IGNORE)


def test_supervised_rows_of_an_ignored_batch_is_empty():
    hidden = torch.randn(2, 3, 4)
    rows, targets = supervised_rows(hidden, torch.full((2, 3), IGNORE), None, IGNORE)
    assert rows.shape == (0, 4) and targets.shape == (0,)


def test_the_kernel_receives_supervised_rows_only(monkeypatch):
    seen = []

    def kernel(hidden_states, lm_head_weight, labels, hidden_size, shift_labels=None, **kwargs):
        seen.append(hidden_states.reshape(-1, hidden_size).shape[0])
        return _torch_kernel_loss(hidden_states, lm_head_weight, labels, hidden_size, shift_labels, **kwargs)

    model = _tiny_model(torch.float32, kernel, monkeypatch)
    input_ids, labels = _batch(model, 2, 9)
    count = int(labels[:, 1:].ne(IGNORE).sum())
    model(input_ids=input_ids, labels=labels, skip_logits=True, supervised_head=True, num_items_in_batch=count)
    model(input_ids=input_ids, labels=labels, skip_logits=True, num_items_in_batch=count)
    assert seen == [count, labels.numel()]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
