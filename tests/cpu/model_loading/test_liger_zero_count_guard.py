#!/usr/bin/env python
"""A window nothing supervises hands the loss a count of 0: the loss is 0 / 0, and a cross-entropy that stores its gradient in
the forward (Liger's) multiplies it by the inf of 1 / 0 into NaN gradients. The scoped Liger patch reads that count as 1, so
the window scores 0.0 with zero gradients, and every window with a supervised token keeps the stock result bit for bit."""

import math

import pytest
import torch
import torch.nn.functional as F
from datasets import Dataset
from transformers.loss import loss_utils
from trl import SFTConfig

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.cross_entropy import patch_loss_utils_cross_entropy
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.offline_grpo import make_offline_tokenizer
from tests.common.parallelism import make_parallelism_config
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES, tiny_family_model

VOCAB = 128
LENGTHS = (1, 2, 3, 100, 127, 128, 129, 3000)
BATCHES = (1, 3)


class _StoredGradientCrossEntropy(torch.autograd.Function):
    """Liger's design on the CPU: the gradient of the sum is computed in the forward, ignored rows zero, and the backward
    only scales it by the incoming gradient, which is where an inf meets a stored 0."""

    @staticmethod
    def forward(ctx, logits, target):
        valid = target != LABEL_IGNORE_INDEX
        probabilities = logits.float().softmax(-1)
        picked = F.one_hot(target.clamp(min=0), logits.size(-1)).float()
        ctx.save_for_backward(((probabilities - picked) * valid[:, None]).to(logits.dtype))
        return (-(logits.float().log_softmax(-1) * picked).sum(-1) * valid).sum()

    @staticmethod
    def backward(ctx, grad_output):
        (stored,) = ctx.saved_tensors
        return stored * grad_output, None


def _stored_gradient_cross_entropy(source, target, ignore_index=LABEL_IGNORE_INDEX, reduction="mean", **kwargs):
    total = _StoredGradientCrossEntropy.apply(source, target)
    if reduction == "sum":
        return total
    return total / (target != ignore_index).sum().clamp(min=1)


@pytest.fixture
def scoped_loss(monkeypatch):
    """The scoped patch as a run applies it, over a CPU cross-entropy that stores its gradient as Liger's kernel does."""
    monkeypatch.setattr(loss_utils, "nn", loss_utils.nn)
    monkeypatch.setattr(loss_utils, "fixed_cross_entropy", loss_utils.fixed_cross_entropy)
    monkeypatch.setattr(cross_entropy, "_TORCH_CROSS_ENTROPY", _stored_gradient_cross_entropy)
    patch_loss_utils_cross_entropy()
    assert loss_utils.fixed_cross_entropy is cross_entropy.counted_cross_entropy


@pytest.fixture
def unguarded(monkeypatch, scoped_loss):
    """The same patch with transformers' own divide, as the base runs it."""
    monkeypatch.setattr(loss_utils, "fixed_cross_entropy", cross_entropy._STOCK_FIXED_CROSS_ENTROPY)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return tiny_family_model(TINY_MOE_VLM_FAMILIES["gemma4"], overrides={"final_logit_softcapping": 30.0}).train()


def _inputs(length: int, batch: int, window: str) -> dict:
    generator = torch.Generator().manual_seed(1000 * length + batch)
    ids = torch.randint(1, VOCAB, (batch, length), generator=generator)
    labels = ids.clone()
    if window == "none":
        labels[:] = LABEL_IGNORE_INDEX
    elif window == "row0_none":
        labels[0] = LABEL_IGNORE_INDEX
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels}


def _count(inputs: dict) -> torch.Tensor:
    """The count `_get_num_items_in_batch` hands the forward: the labels past the first of every row."""
    return inputs["labels"][..., 1:].ne(LABEL_IGNORE_INDEX).sum()


def _loss_and_grads(model, inputs: dict, count) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    model.zero_grad(set_to_none=True)
    loss = model(**inputs, num_items_in_batch=count).loss
    loss.backward()
    return loss.detach(), {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}


def _window_cases(supervised: bool):
    """Every length and batch, with the windows that supervise a token or those that do not: nothing at length 1."""
    for length in LENGTHS:
        for batch in BATCHES:
            for window in ("all", "none") + (("row0_none",) if batch > 1 else ()):
                if (window != "none" and length > 1) == supervised:
                    yield pytest.param(length, batch, window, id=f"len{length}-batch{batch}-{window}")


@pytest.mark.parametrize("length, batch, window", list(_window_cases(True)))
def test_a_window_with_a_supervised_token_is_the_stock_loss_bit_for_bit(
    scoped_loss, model, monkeypatch, length, batch, window
):
    inputs = _inputs(length, batch, window)
    count = _count(inputs)
    assert int(count) > 0
    for world in (count, count * 2):  # the trainer's own count, and a world's larger one
        guarded_loss, guarded_grads = _loss_and_grads(model, inputs, world)
        with monkeypatch.context() as stock:
            stock.setattr(loss_utils, "fixed_cross_entropy", cross_entropy._STOCK_FIXED_CROSS_ENTROPY)
            stock_loss, stock_grads = _loss_and_grads(model, inputs, world)
        assert torch.equal(guarded_loss, stock_loss)
        assert guarded_grads.keys() == stock_grads.keys()
        assert all(torch.equal(guarded_grads[name], stock_grads[name]) for name in stock_grads)


@pytest.mark.parametrize("length, batch, window", list(_window_cases(False)))
def test_a_window_with_no_supervised_token_scores_zero_with_finite_zero_gradients(
    scoped_loss, model, length, batch, window
):
    inputs = _inputs(length, batch, window)
    count = _count(inputs)
    assert int(count) == 0
    loss, grads = _loss_and_grads(model, inputs, count)

    assert float(loss) == 0.0
    assert grads, "no parameter received a gradient"
    assert all(bool(torch.isfinite(g).all()) and float(g.abs().max()) == 0.0 for g in grads.values())


@pytest.mark.parametrize("count", [0, torch.tensor(0), torch.tensor(0.0)])
def test_a_count_of_zero_of_any_type_is_read_as_one(scoped_loss, count):
    source, target = torch.randn(4, VOCAB, requires_grad=True), torch.full((4,), LABEL_IGNORE_INDEX)
    loss = cross_entropy.counted_cross_entropy(source, target, count)
    loss.backward()
    assert float(loss) == 0.0 and bool(torch.isfinite(source.grad).all())


def test_the_unguarded_loss_at_a_zero_count_is_nan_with_nan_gradients(unguarded, model):
    """What the guard answers: transformers' divisor gives 0 / 0, and its inf meets the stored zero of every ignored row."""
    inputs = _inputs(3, 1, "none")
    loss, grads = _loss_and_grads(model, inputs, _count(inputs))

    assert math.isnan(float(loss))
    assert any(not bool(torch.isfinite(g).all()) for g in grads.values())


def test_no_count_keeps_the_mean_the_patch_never_touched(scoped_loss, model):
    """An eval batch or a custom loop hands no count: the mean over no token reads 0.0 on the stored gradient kernel."""
    inputs = _inputs(3, 1, "none")
    model.zero_grad(set_to_none=True)
    loss = model(**inputs).loss
    loss.backward()
    assert float(loss) == 0.0
    assert all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None)


@pytest.fixture(scope="module")
def trainer(tmp_path_factory, model) -> DistributedSFTTrainer:
    args = SFTConfig(
        output_dir=str(tmp_path_factory.mktemp("zero_count")),
        use_cpu=True,
        bf16=False,
        max_length=16,
        per_device_train_batch_size=1,
        gradient_checkpointing=False,
        use_liger_kernel=False,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        eval_strategy="no",
        save_strategy="no",
        report_to="none",
    )
    return DistributedSFTTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_dict({"input_ids": [list(range(3, 19))] * 2}),
        processing_class=make_offline_tokenizer(),
        parallelism_config=make_parallelism_config(world_size=1, gpus_per_node=1),
    )


@pytest.mark.parametrize("length", (1, 3))
def test_the_sft_trainers_loss_of_a_zero_count_window_is_zero_with_finite_gradients(scoped_loss, trainer, length):
    """Through ``compute_loss`` with the count `_get_num_items_in_batch` takes, as a training step reaches the model."""
    inputs = _inputs(length, 1, "none")
    trainer.model.zero_grad(set_to_none=True)
    loss = trainer.compute_loss(trainer.model, dict(inputs), num_items_in_batch=_count(inputs))
    loss.backward()

    assert float(loss) == 0.0
    assert all(bool(torch.isfinite(p.grad).all()) for p in trainer.model.parameters() if p.grad is not None)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
