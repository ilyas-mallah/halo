"""The scoped bf16-loss replacement (``halo/model_loading/liger/cross_entropy.py``): which mapping it installs, the
calls that keep the stock fp32 path, and the trainer steps it stands down for."""

from types import SimpleNamespace
from typing import cast

import pytest
import torch
from transformers.loss import loss_utils
from transformers.modeling_utils import PreTrainedModel

from halo.kernels.bf16_cross_entropy import bf16_cross_entropy_sum
from halo.model_loading.liger import cross_entropy as cross_entropy_module
from halo.model_loading.liger.cross_entropy import (
    bf16_for_causal_lm_loss,
    declare_folded_bf16_loss_unit_upstream_scale,
    patch_loss_utils_bf16_loss,
    token_accuracy_count,
    unpatch_loss_utils_bf16_loss,
)
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.triton_driver import needs_triton_driver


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


def _truncated_to_bf16(values: torch.Tensor) -> torch.Tensor:
    """The conversion Triton's interpreter applies to a bf16 store: the mantissa's low 16 bits dropped."""
    return (values.view(torch.int32) >> 16 << 16).view(torch.float32)


@needs_triton_driver
def test_the_forks_loss_and_plane_gradient_are_the_stock_ones_at_a_fixed_seed():
    """The free kill test the ceiling note asks for (row J): transformers' own ``ForCausalLMLoss`` against the fork on
    one bf16 plane, at a fixed seed, comparing the scalar loss and the gradient the loss writes into the plane.

    The per-row losses are bit identical, which ``tests/common/bf16_cross_entropy_reference.py`` asserts directly, so
    what this test adds is the two things the stock function does around them. The scalar: the fork sums an ``[M]``
    vector that keeps explicit zeros where the stock path sums only the kept rows, so the two reductions walk different
    trees and the scalar can differ in its last bits. Measured at this seed, 7.165117 against 7.165118, one part in
    five million, which is three fp32 ulps and orders of magnitude inside the row's loss band. The gradient: the fork
    writes the stock path's fp32 gradient truncated to bf16, as the interpreter's store truncates it, while the stock
    path's own backward rounds that gradient to nearest even on its way into the bf16 plane. So the planes differ by one
    bf16 ulp on exactly the elements where truncation and nearest-even disagree and agree bit for bit everywhere else.
    That residue is the interpreter, not the fork: on a card both arms round to nearest even, which the A/B job settles.
    """
    torch.manual_seed(1234)
    vocab = 1024
    logits, labels, count = _plain_batch(rows=3, sequence=8, vocab=vocab, dtype=torch.bfloat16)

    stock_logits = logits.clone().requires_grad_(True)
    stock_loss = loss_utils.ForCausalLMLoss(stock_logits, labels, vocab_size=vocab, num_items_in_batch=count)
    stock_loss.backward()
    assert stock_logits.grad is not None
    stock_gradient = stock_logits.grad

    reference_logits = logits.float().requires_grad_(True)
    reference_loss = loss_utils.ForCausalLMLoss(reference_logits, labels, vocab_size=vocab, num_items_in_batch=count)
    reference_loss.backward()
    assert reference_logits.grad is not None
    reference_gradient = reference_logits.grad

    fork_logits = logits.clone().requires_grad_(True)
    fork_loss = bf16_for_causal_lm_loss(fork_logits, labels, vocab_size=vocab, num_items_in_batch=count)
    fork_loss.backward()
    assert fork_logits.grad is not None
    fork_gradient = fork_logits.grad

    # The scalar, inside a bound the reduction order explains: the same per-row values, summed over a longer vector.
    gap = (fork_loss - stock_loss).abs()
    assert bool(gap <= stock_loss.abs() * 8 * 2**-24), f"loss {fork_loss.item()} against the stock {stock_loss.item()}"
    assert torch.equal(stock_loss, reference_loss), "the stock arm on the bf16 plane is not the fp32 value"

    nearest = reference_gradient.to(torch.bfloat16)
    truncated = _truncated_to_bf16(reference_gradient).to(torch.bfloat16)
    assert torch.equal(stock_gradient, nearest), "the stock backward is not the nearest-even cast"
    assert torch.equal(fork_gradient, truncated), "the fork's plane is not the truncation of the stock gradient"

    disagree = nearest != truncated
    assert torch.equal(fork_gradient[~disagree], stock_gradient[~disagree])
    assert int((fork_gradient != stock_gradient).sum()) == int(disagree.sum())
    # One bf16 ulp apart where they disagree, which is the interpreter's truncation against hardware rounding.
    gap = (fork_gradient.float() - stock_gradient.float()).abs()
    assert bool((gap[disagree] <= stock_gradient.float().abs()[disagree] * 2**-7).all())


def test_the_item_count_is_one_the_step_does_not_have_to_build():
    """The count reaches the kernel on the device it lives on: an int or a host tensor would need a device scalar
    built, or a copy, inside the forward, which is the synchronisation the fold exists to remove. Stock takes those
    calls, so nothing is built there either."""
    logits, labels, count = _plain_batch(dtype=torch.bfloat16)
    stock = loss_utils.ForCausalLMLoss(logits, labels, vocab_size=logits.shape[-1], num_items_in_batch=int(count))
    loss = bf16_for_causal_lm_loss(logits, labels, vocab_size=logits.shape[-1], num_items_in_batch=int(count))
    assert torch.equal(loss, stock), "an int item count did not take the stock loss"


def test_the_folded_op_refuses_a_count_it_would_have_to_move():
    """The op itself is strict where the wrapper falls back: a step that reaches it with a count it cannot read on the
    logits' device has no correct silent behaviour."""
    plane = torch.zeros((2, 4), dtype=torch.bfloat16)
    targets = torch.zeros(2, dtype=torch.long)
    with pytest.raises(ValueError, match="one count on the logits' device"):
        bf16_cross_entropy_sum(plane, targets, 3)
    with pytest.raises(ValueError, match="on the logits' device"):
        bf16_cross_entropy_sum(plane, targets, torch.tensor(3, device="meta"))


@needs_triton_driver
def test_the_accuracy_comes_from_the_loss_where_the_plane_is_reused():
    """The review's case: one row whose logits are ``[8, 0, 0]`` against target 0. Its gradient is negative in column 0
    and positive in the others, so a metric read off the logits after the loss would move the argmax to column 1 and
    report the row as wrong. This branch declares ``keep_logits=False`` because its accuracy is counted in the kernel's
    own pass, so the plane holds the gradient and the count still says the row was right."""
    logits = torch.tensor([[[8.0, 0.0, 0.0], [0.0, 8.0, 0.0]]], dtype=torch.bfloat16, requires_grad=True)
    # Only position 0 is supervised: its shifted label is 0, and the logits' argmax there is 0 too.
    labels = torch.tensor([[-100, 0]])
    count = torch.tensor(1)
    loss = bf16_for_causal_lm_loss(logits, labels, vocab_size=3, num_items_in_batch=count)
    counted = token_accuracy_count(loss)
    assert counted is not None and float(counted) == 1.0, "the row's accuracy is not the one its own argmax gives"
    loss.backward()
    # The plane is the gradient here, which is exactly why nothing reads it as logits: those values predict column 1.
    gradient = logits.detach()[0, 0].float()
    assert float(gradient[0]) < 0, f"the target's slot is not the row's negative one: {gradient.tolist()}"
    assert bool((gradient[1:] > 0).all()), f"the other slots are not positive: {gradient.tolist()}"
    assert int(gradient.argmax()) == 1
    # The ignored row carries nothing, in the gradient or in the loss.
    assert torch.equal(logits.detach()[0, 1], torch.zeros(3, dtype=logits.dtype))


def test_the_unit_scale_declaration_is_settled_and_cleared_with_the_patch():
    """The declaration is state on the install, so it has to move with it: set by a trainer that proved its step, and
    cleared by the unpatch, so a later install starts from the safe default that applies the scalar."""
    patch_loss_utils_bf16_loss()
    assert not cross_entropy_module._UPSTREAM_SCALE_IS_UNIT
    declare_folded_bf16_loss_unit_upstream_scale()
    assert cross_entropy_module._UPSTREAM_SCALE_IS_UNIT
    unpatch_loss_utils_bf16_loss()
    assert not cross_entropy_module._UPSTREAM_SCALE_IS_UNIT


def _settle(loss_is_scaled_for_ga, model_accepts_loss_kwargs, average_tokens, processes, *, n_gpu=1, tp_size=1):
    patch_loss_utils_bf16_loss()
    trainer = cast(
        "DistributedSFTTrainer",
        SimpleNamespace(
            loss_is_scaled_for_ga=loss_is_scaled_for_ga,
            model_accepts_loss_kwargs=model_accepts_loss_kwargs,
            args=SimpleNamespace(average_tokens_across_devices=average_tokens, n_gpu=n_gpu),
            accelerator=SimpleNamespace(num_processes=processes),
            get_tp_size=lambda *_: tp_size,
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
    # The SFT row: normalized by num_items_in_batch, one process per batch. The step's scaling is the identity, so
    # the trainer declares it and the fold stores its plane instead of multiplying it.
    assert _settle(None, True, True, 1)
    assert cross_entropy_module._UPSTREAM_SCALE_IS_UNIT
    # HF divides a loss it did not normalize itself by the accumulation steps, and a step that stands down clears the
    # declaration with the install.
    assert not _settle(False, True, True, 1)
    assert not cross_entropy_module._UPSTREAM_SCALE_IS_UNIT
    assert not _settle(None, False, True, 1)
    # Tokens averaged across processes multiply the loss by the processes sharing a batch.
    assert not _settle(None, True, True, 2)
    assert _settle(None, True, False, 2)


def test_the_folded_loss_stands_down_for_the_devices_one_process_carries():
    """One process over several devices: HF multiplies the averaged-token loss by ``n_gpu`` after the head, so the
    folded plane would come out that many times too large, in the loss and in the gradient it stores. The row's shape,
    one device and one process, is the identity and keeps the fold."""
    assert _settle(None, True, True, 1)
    assert _settle(None, True, True, 1, n_gpu=1)
    assert not _settle(None, True, True, 1, n_gpu=2)
    # Standing down clears the declaration with the install, so a later install starts from the safe default.
    assert not cross_entropy_module._UPSTREAM_SCALE_IS_UNIT
    # The factor, not the process count: TP ranks see replicated batches, so two processes over two TP ranks multiply
    # by one and leave the loss alone, while two processes without TP do not.
    assert _settle(None, True, True, 2, tp_size=2)
    assert not _settle(None, True, True, 2, tp_size=1)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
