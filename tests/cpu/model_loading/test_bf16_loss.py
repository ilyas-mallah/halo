"""The scoped bf16-loss replacement (``halo/model_loading/liger/cross_entropy.py``): which mapping it installs, the
calls that keep the stock fp32 path, and the trainer steps it stands down for."""

from types import SimpleNamespace
from typing import cast

import pytest
import torch
from transformers.loss import loss_utils
from transformers.modeling_utils import PreTrainedModel

from halo.model_loading.liger.cross_entropy import (
    bf16_for_causal_lm_loss,
    patch_loss_utils_bf16_loss,
    unpatch_loss_utils_bf16_loss,
)
from halo.trainers.sft import DistributedSFTTrainer


@pytest.fixture(autouse=True)
def _stock_mapping():
    """Every test starts and ends on the stock loss, whatever order the tier runs in."""
    unpatch_loss_utils_bf16_loss()
    yield
    unpatch_loss_utils_bf16_loss()


def test_the_patch_reaches_every_causal_lm_entry_and_the_models_property():
    """One mapping entry serves ``ForCausalLM``; the property reads it on every call, so a model built before the
    patch resolves the replacement."""
    keys = [key for key, loss in loss_utils.LOSS_MAPPING.items() if loss is loss_utils.ForCausalLMLoss]
    assert keys, "the installed transformers maps no loss to ForCausalLMLoss"
    patch_loss_utils_bf16_loss()
    assert all(loss_utils.LOSS_MAPPING[key] is bf16_for_causal_lm_loss for key in keys)
    getter = PreTrainedModel.loss_function.fget
    assert getter is not None
    assert getter(SimpleNamespace(loss_type="ForCausalLM")) is bf16_for_causal_lm_loss
    unpatch_loss_utils_bf16_loss()
    assert all(loss_utils.LOSS_MAPPING[key] is loss_utils.ForCausalLMLoss for key in keys)
    assert getter(SimpleNamespace(loss_type="ForCausalLM")) is loss_utils.ForCausalLMLoss


def _plain_batch(rows: int = 3, sequence: int = 6, vocab: int = 11, dtype=torch.float32):
    generator = torch.Generator().manual_seed(0)
    logits = torch.randn((rows, sequence, vocab), generator=generator).to(dtype)
    labels = torch.randint(0, vocab, (rows, sequence), generator=generator)
    labels[:, 0] = -100
    return logits, labels, torch.tensor(int((labels[:, 1:] != -100).sum()))


def test_an_fp32_plane_keeps_the_stock_loss():
    logits, labels, count = _plain_batch()
    loss = bf16_for_causal_lm_loss(logits, labels, vocab_size=logits.shape[-1], num_items_in_batch=count)
    stock = loss_utils.ForCausalLMLoss(logits, labels, vocab_size=logits.shape[-1], num_items_in_batch=count)
    assert torch.equal(loss, stock)


def test_no_item_count_keeps_the_stock_loss():
    """Without ``num_items_in_batch`` the reduction is a mean, and the count it divides by is the host read this path
    exists to remove."""
    logits, labels, _ = _plain_batch(dtype=torch.bfloat16)
    loss = bf16_for_causal_lm_loss(logits, labels, vocab_size=logits.shape[-1])
    stock = loss_utils.ForCausalLMLoss(logits, labels, vocab_size=logits.shape[-1])
    assert torch.equal(loss, stock)


def test_a_weighted_or_smoothed_call_keeps_the_stock_loss():
    logits, labels, count = _plain_batch(dtype=torch.bfloat16)
    weight = torch.rand(logits.shape[-1], generator=torch.Generator().manual_seed(1))
    loss = bf16_for_causal_lm_loss(
        logits, labels, vocab_size=logits.shape[-1], num_items_in_batch=count, weight=weight
    )
    stock = loss_utils.ForCausalLMLoss(
        logits, labels, vocab_size=logits.shape[-1], num_items_in_batch=count, weight=weight
    )
    assert torch.equal(loss, stock)


def test_the_shift_matches_the_stock_loss_for_pre_shifted_labels():
    """A collator hands the forward pre-shifted labels as wide as the logits, the last position ignored."""
    logits, labels, count = _plain_batch()
    shift_labels = torch.cat([labels[:, 1:], torch.full((labels.shape[0], 1), -100)], dim=1)
    loss = bf16_for_causal_lm_loss(
        logits, None, vocab_size=logits.shape[-1], num_items_in_batch=count, shift_labels=shift_labels
    )
    stock = loss_utils.ForCausalLMLoss(
        logits, None, vocab_size=logits.shape[-1], num_items_in_batch=count, shift_labels=shift_labels
    )
    assert torch.equal(loss, stock)


def _settle(loss_is_scaled_for_ga, model_accepts_loss_kwargs, average_tokens, processes):
    patch_loss_utils_bf16_loss()
    trainer = cast(
        "DistributedSFTTrainer",
        SimpleNamespace(
            loss_is_scaled_for_ga=loss_is_scaled_for_ga,
            model_accepts_loss_kwargs=model_accepts_loss_kwargs,
            args=SimpleNamespace(average_tokens_across_devices=average_tokens),
            accelerator=SimpleNamespace(num_processes=processes),
        ),
    )
    DistributedSFTTrainer._settle_folded_bf16_loss(trainer)
    return all(
        loss is bf16_for_causal_lm_loss for key, loss in loss_utils.LOSS_MAPPING.items() if key == "ForCausalLM"
    )


def test_a_construction_that_never_ran_the_base_init_keeps_the_stock_loss():
    # The SFT trainer's own tests build it around a stubbed base init, so neither flag is set: an unknown scaling
    # keeps the stock plane, and settling must not raise on the missing attributes.
    patch_loss_utils_bf16_loss()
    trainer = cast("DistributedSFTTrainer", SimpleNamespace())
    DistributedSFTTrainer._settle_folded_bf16_loss(trainer)
    assert loss_utils.LOSS_MAPPING["ForCausalLM"] is not bf16_for_causal_lm_loss


def test_the_folded_loss_stands_down_for_a_step_that_rescales_the_loss():
    # The SFT row: normalized by num_items_in_batch, one process per batch.
    assert _settle(None, True, True, 1)
    # HF divides a loss it did not normalize itself by the accumulation steps.
    assert not _settle(False, True, True, 1)
    assert not _settle(None, False, True, 1)
    # Tokens averaged across processes multiply the loss by the processes sharing a batch.
    assert not _settle(None, True, True, 2)
    assert _settle(None, True, False, 2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
