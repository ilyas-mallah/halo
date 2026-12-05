#!/usr/bin/env python
"""The masked rows of an SFT batch leave before the head's projection, and the loss the supervised rows add up to is
the stock loss. The kernel is Triton-only, so fp64 torch runs the fused loss's own arithmetic here."""

import types

import liger_kernel.transformers.model.gpt_oss as gpt_oss
import pytest
import torch
import torch.nn as nn
from transformers.loss.loss_utils import ForCausalLMLoss

from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.cross_entropy import _supervised_rows

# The masked share the P1 head recordings counted at both fit points: 25.4 percent at 1024x1 and 23.9 at 8192x2.
MASKED_FRACTION = 0.25


def _fused_loss(hidden_states, lm_head_weight, labels=None, hidden_size=None, shift_labels=None, **kwargs):
    """``LigerForCausalLMLoss``'s arithmetic in fp64: the head GEMM over every row it is handed, then the per-row
    cross-entropy sum, normalised as the kernel normalises it."""
    if shift_labels is None:
        labels = nn.functional.pad(labels, (0, 1), value=-100)
        shift_labels = labels[..., 1:]
    rows = hidden_states.reshape(-1, hidden_states.shape[-1])
    targets = shift_labels.reshape(-1)
    losses = nn.functional.cross_entropy(rows @ lm_head_weight.T, targets, ignore_index=-100, reduction="none")
    num_items_in_batch = kwargs.get("num_items_in_batch")
    if num_items_in_batch is not None:
        return losses.sum() / num_items_in_batch
    return losses.mean()


def _stock_loss(hidden_states, lm_head_weight, labels):
    """The unchunked path in fp64 over the logits plane of every row, masked ones included."""
    logits = hidden_states.reshape(-1, hidden_states.shape[-1]) @ lm_head_weight.T
    return nn.functional.cross_entropy(logits, _shifted(labels), ignore_index=-100, reduction="mean")


def _shifted(labels):
    return nn.functional.pad(labels, (0, 1), value=-100)[..., 1:]


def _supervised(labels):
    """The positions the loss scores: unmasked after the shift, which masks each sequence's last token."""
    return _shifted(labels) != -100


def _batch(rows: int = 40, hidden: int = 16, vocab: int = 48, masked: float = MASKED_FRACTION):
    generator = torch.Generator().manual_seed(11)
    hidden_states = torch.randn(rows, hidden, generator=generator, dtype=torch.float64)
    labels = torch.randint(0, vocab, (rows,), generator=generator)
    labels[: int(rows * masked)] = -100
    return hidden_states, labels


def _weight(vocab: int = 48, hidden: int = 16):
    return torch.randn(vocab, hidden, generator=torch.Generator().manual_seed(13), dtype=torch.float64)


@pytest.mark.parametrize("masked", [MASKED_FRACTION, 0.0, 0.9])
def test_the_gathered_rows_carry_the_loss_of_the_whole_batch(masked):
    """Dropping the masked rows changes neither the loss nor the count it is normalised by."""
    hidden_states, labels = _batch(masked=masked)
    weight = _weight()
    rows = _supervised_rows(hidden_states, labels, None)
    assert rows is not None
    gathered_hidden, gathered_targets = rows
    assert gathered_hidden.shape[0] == int(_supervised(labels).sum())
    fused = _fused_loss(gathered_hidden, weight, None, hidden_size=weight.shape[1], shift_labels=gathered_targets)
    torch.testing.assert_close(fused, _stock_loss(hidden_states, weight, labels), rtol=1e-12, atol=1e-12)


def test_the_gather_normalises_a_sum_by_the_batch_budget():
    """``num_items_in_batch`` is the global supervised count, so gathering leaves the summed loss unchanged."""
    hidden_states, labels = _batch()
    weight = _weight()
    gathered_hidden, gathered_targets = _supervised_rows(hidden_states, labels, None)
    budget = 2 * int(_supervised(labels).sum())
    fused = _fused_loss(
        gathered_hidden,
        weight,
        None,
        hidden_size=weight.shape[1],
        shift_labels=gathered_targets,
        num_items_in_batch=budget,
    )
    stock = _stock_loss(hidden_states, weight, labels) * (int(_supervised(labels).sum()) / budget)
    torch.testing.assert_close(fused, stock, rtol=1e-12, atol=1e-12)


def test_the_fp64_reference_is_the_stock_loss():
    hidden_states, labels = _batch()
    weight = _weight()
    logits = (hidden_states @ weight.T).view(*hidden_states.shape[:-1], -1)
    torch.testing.assert_close(
        ForCausalLMLoss(logits.float(), labels, vocab_size=weight.shape[0]).double(),
        _stock_loss(hidden_states, weight, labels),
        rtol=1e-5,
        atol=1e-5,
    )


def test_the_gather_refuses_a_batch_it_cannot_mask():
    hidden_states, labels = _batch()
    assert _supervised_rows(hidden_states, None, None) is None
    everything_masked = torch.full_like(labels, -100)
    assert _supervised_rows(hidden_states, everything_masked, None) is None
    assert _supervised_rows(hidden_states, labels, None, return_predicted_tokens=True) is None
    assert _supervised_rows(hidden_states, labels, None, return_z_loss=True) is None
    # A shift wider than the hidden states is not a row mask for them, so the stock call runs.
    assert _supervised_rows(hidden_states, labels.repeat(2), None) is None


def test_the_gather_carries_the_gradient_of_the_supervised_rows_only():
    hidden_states, labels = _batch()
    weight = _weight()
    reference_hidden = hidden_states.clone().requires_grad_(True)
    reference_weight = weight.clone().requires_grad_(True)
    _stock_loss(reference_hidden, reference_weight, labels).backward()
    gathered_hidden, gathered_targets = _supervised_rows(hidden_states, labels, None)
    fused_hidden = gathered_hidden.clone().requires_grad_(True)
    fused_weight = weight.clone().requires_grad_(True)
    _fused_loss(
        fused_hidden, fused_weight, None, hidden_size=weight.shape[1], shift_labels=gathered_targets
    ).backward()
    # The head's gradient sees only the supervised rows, and the hidden states of a masked row get no gradient.
    torch.testing.assert_close(fused_weight.grad, reference_weight.grad, rtol=1e-12, atol=1e-12)
    supervised = _supervised(labels)
    torch.testing.assert_close(fused_hidden.grad, reference_hidden.grad[supervised], rtol=1e-12, atol=1e-12)
    assert reference_hidden.grad[~supervised].abs().max() == 0


def _stub_model(vocab: int = 48, hidden: int = 16):
    class _Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_head = nn.Linear(hidden, vocab, bias=False)

    model = _Head()
    model.lm_head.weight.data = _weight(vocab, hidden)
    model.config = types.SimpleNamespace()
    transform = types.SimpleNamespace(scale_hidden=lambda hidden_states: hidden_states, logit_scale=None)
    return model, transform


@pytest.mark.parametrize("masked", [MASKED_FRACTION, 0.0, 0.75])
def test_this_module_s_fused_loss_hands_the_head_the_supervised_rows(monkeypatch, masked):
    """The rows the model's own fused loss projects are the supervised ones, and the loss is the stock loss."""
    model, transform = _stub_model()
    hidden_states, labels = _batch(masked=masked)
    seen = {}

    def capture(**kwargs):
        seen.update(kwargs)
        return _fused_loss(**kwargs), None, None, None

    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", capture)
    loss, _ = cross_entropy._fused_causal_lm_loss(model, transform, hidden_states, labels, None, {})
    torch.testing.assert_close(
        loss, _stock_loss(hidden_states, model.lm_head.weight.data, labels), rtol=1e-12, atol=1e-12
    )
    assert seen["labels"] is None
    assert seen["shift_labels"].shape[0] == _supervised(labels).sum()
    assert seen["hidden_states"].shape[0] == _supervised(labels).sum()


def test_the_delegated_forward_hands_the_head_the_supervised_rows(monkeypatch):
    """Liger's own GPT-OSS forward calls the bound name, so the gather runs on the judged row's loss too."""
    model, _ = _stub_model()
    hidden_states, labels = _batch()
    seen = {}

    def capture(**kwargs):
        seen.update(kwargs)
        return _fused_loss(**kwargs), None, None, None

    monkeypatch.setattr(gpt_oss, "LigerForCausalLMLoss", capture)
    assert cross_entropy.anchor_delegated_fused_head("gpt_oss") is True
    loss = gpt_oss.LigerForCausalLMLoss(
        hidden_states=hidden_states,
        lm_head_weight=model.lm_head.weight,
        labels=labels,
        hidden_size=model.lm_head.weight.shape[1],
        shift_labels=None,
        chunk_mem_const=8,
    )
    torch.testing.assert_close(
        loss[0], _stock_loss(hidden_states, model.lm_head.weight.data, labels), rtol=1e-12, atol=1e-12
    )
    assert seen["labels"] is None
    assert seen["hidden_states"].shape[0] == _supervised(labels).sum()


def test_a_batch_with_nothing_supervised_keeps_the_stock_call(monkeypatch):
    model, transform = _stub_model()
    hidden_states, _ = _batch()
    seen = {}

    def capture(**kwargs):
        seen.update(kwargs)
        return torch.tensor(0.0), None, None, None

    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", capture)
    labels = torch.full_like(torch.zeros(hidden_states.shape[0], dtype=torch.long), -100)
    cross_entropy._fused_causal_lm_loss(model, transform, hidden_states, labels, None, {})
    assert seen["labels"] is labels
    assert seen["hidden_states"].shape[0] == hidden_states.shape[0]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
