#!/usr/bin/env python
"""The gather and the folded bf16 loss on the shapes an ordinary short input reaches: one token, three, a hundred, and
the long lengths the row's real points use, at batch 1 and 3, with every position trained, none trained, and trained
positions interleaved among ignored ones.

One failed point of the hidden set drops the whole result, so neither lever may raise on an input it was not sized for.
Each case here asserts the same three things: the call returns, the answer is the one the path it declined to take would
have given (exact where the arithmetic allows it, to fp32 ulps), and the place it declines is a returned ``None`` or a
stock loss rather than an exception. The gather is checked at the selection, at the trainer's own ``compute_loss`` (with
the real ``Qwen3`` forward slicing its hidden states by position), and the folded loss at the kernel's own row counts.
"""

import copy
import math
import types
from typing import Any, cast
from unittest import mock

import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM, Trainer
from transformers.loss import loss_utils
from triton.runtime import driver

from halo.data.collators.supervised_capacity import (
    SUPERVISED_POSITIONS_KEY,
    SUPERVISED_TARGETS_KEY,
    SupervisedCapacityCollator,
    count_shifted_supervised,
    find_capacity_selection,
)
from halo.kernels.bf16_cross_entropy import bf16_cross_entropy_sum
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.liger.cross_entropy import bf16_for_causal_lm_loss
from halo.trainers.metrics.world_metrics import WorldMetrics
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.world_metrics import fake_world

IGNORE = LABEL_IGNORE_INDEX


def _triton_driver_is_active() -> bool:
    """Whether a Triton kernel can launch here: a card, or a CPU driver. The lane of ``remote-test`` has neither."""
    try:
        return driver.active is not None
    except RuntimeError:
        return False


# The folded loss is a Triton kernel. Where nothing can launch it, its cases run in the interpreter
# (``test_hidden_point_kernels.py``) and on the card (the hidden point arm), and these skip with that reason on the report.
needs_triton_driver = pytest.mark.skipif(
    not _triton_driver_is_active(), reason="no active Triton driver: the interpreter and card cases cover the kernel"
)
VOCAB = 64
BATCHES = (1, 3)
LENGTHS = (1, 3, 100, 3000, 5000)
PATTERNS = ("all", "none", "mixed")
SHAPES = [(batch, length) for length in LENGTHS for batch in BATCHES]


def _labels(batch: int, length: int, pattern: str) -> torch.Tensor:
    """``[batch, length]`` labels: every next token trained, none, or the ones at positions that are not a multiple of
    three (so a row's targets are interleaved with the gaps rather than a suffix, and the selection's order matters)."""
    rows = []
    for row in range(batch):
        if pattern == "all":
            row_labels = [1 + (position + row) % 5 for position in range(length)]
        elif pattern == "none":
            row_labels = [IGNORE] * length
        else:
            row_labels = [IGNORE if position % 3 == 0 else 1 + (position + row) % 5 for position in range(length)]
        rows.append(row_labels)
    return torch.tensor(rows)


def _trained(labels: torch.Tensor) -> list[list[tuple[int, int]]]:
    """Per row, the ``(position, next token)`` of every position whose next token is trained, in position order."""
    next_tokens = F.pad(labels, (0, 1), value=IGNORE)[..., 1:]
    return [
        [
            (position, int(next_tokens[row, position]))
            for position in range(labels.shape[1])
            if int(next_tokens[row, position]) != IGNORE
        ]
        for row in range(labels.shape[0])
    ]


@pytest.mark.parametrize("batch", BATCHES)
@pytest.mark.parametrize("length", LENGTHS)
@pytest.mark.parametrize("pattern", PATTERNS)
def test_the_selection_holds_every_position_trained_or_declines(batch, length, pattern):
    labels = _labels(batch, length, pattern)
    trained = _trained(labels)
    exact = max(len(row) for row in trained)

    selection = find_capacity_selection(labels, exact)
    if exact == 0:
        # A batch that trains nothing has no position to project, so the forward keeps every position rather than
        # building an empty selection the loss would divide by a zero count.
        assert selection is None
        return
    assert selection is not None
    positions, targets = selection
    assert positions.shape == targets.shape == (batch, exact)
    for row, row_trained in enumerate(trained):
        row_positions = positions[row].tolist()
        assert len(set(row_positions)) == exact
        assert [
            (position, int(targets[row, index])) for index, position in enumerate(row_positions[: len(row_trained)])
        ] == row_trained
        # The slots a row does not fill are its own earliest untrained positions, and they carry no target.
        assert all(int(target) == IGNORE for target in targets[row, len(row_trained) :])
        assert all(position in range(length) for position in row_positions)

    # One position fewer than the widest row holds would drop a trained target, so the collator declines instead.
    assert find_capacity_selection(labels, exact - 1) is None
    # One more is a pad, and the whole row's length is still a legal capacity.
    for capacity in (exact + 1, length):
        roomy = find_capacity_selection(labels, capacity)
        if capacity > length:
            assert roomy is None
            continue
        assert roomy is not None and roomy[0].shape == (batch, capacity)
        for row, row_trained in enumerate(trained):
            assert roomy[0][row, : len(row_trained)].tolist() == [position for position, _ in row_trained]


@pytest.mark.parametrize("batch", BATCHES)
@pytest.mark.parametrize("length", LENGTHS)
@pytest.mark.parametrize("pattern", PATTERNS)
def test_the_collator_returns_at_every_shape_and_matches_what_it_wraps(batch, length, pattern):
    labels = _labels(batch, length, pattern)
    input_ids = torch.randint(0, VOCAB, labels.shape, generator=torch.Generator().manual_seed(0))
    batch_dict = {"input_ids": input_ids, "labels": labels}
    for capacity in (0, 1, count_shifted_supervised(labels[0].tolist()), length):
        collator = SupervisedCapacityCollator(lambda examples: dict(batch_dict), capacity)
        collated = collator([{}, {}])
        assert torch.equal(collated["input_ids"], input_ids) and torch.equal(collated["labels"], labels)
        selection = find_capacity_selection(labels, capacity)
        assert selection is not None or (
            SUPERVISED_POSITIONS_KEY not in collated and SUPERVISED_TARGETS_KEY not in collated
        )
        if selection is not None:
            assert torch.equal(collated[SUPERVISED_POSITIONS_KEY], selection[0])
            assert torch.equal(collated[SUPERVISED_TARGETS_KEY], selection[1])


def _qwen3() -> Qwen3ForCausalLM:
    """A ``Qwen3`` whose forward slices its hidden states by position with no layer in between: the head, the loss and
    the metrics are the shipped code, and a 5,000-token row costs a 5,000-token embedding rather than a dense attention
    over the square of its length, which is what the shape does not change."""
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=37,
        num_hidden_layers=0,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=8192,
    )
    return Qwen3ForCausalLM(config).train()


def _trainer(model: Qwen3ForCausalLM) -> DistributedSFTTrainer:
    trainer = object.__new__(DistributedSFTTrainer)
    trainer.model = model
    # The base init is stubbed: these are the attributes ``compute_loss`` reads.
    trainer.args = cast(
        Any,
        types.SimpleNamespace(
            use_liger_kernel=False,
            loss_type="nll",
            world_size=1,
            train_sampling_strategy="sequential",
            max_steps=2,
            gradient_accumulation_steps=1,
        ),
    )
    trainer.parallelism_config = types.SimpleNamespace(is_cp_mode=False, is_pp_mode=False)
    trainer.aux_loss_enabled = False
    trainer._warned_empty_labels = True
    trainer._loss_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}
    return trainer


def _scored(trainer: DistributedSFTTrainer, inputs: dict, count: int) -> tuple[torch.Tensor, Any, dict]:
    """The trainer's real ``compute_loss`` and its metric records over the forward the base ``Trainer`` would run."""

    def run_forward(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model(**inputs, num_items_in_batch=num_items_in_batch)
        return outputs.loss, outputs

    with mock.patch.object(Trainer, "compute_loss", run_forward):
        loss, outputs = DistributedSFTTrainer.compute_loss(
            trainer, trainer.model, inputs, return_outputs=True, num_items_in_batch=count
        )
    metrics = trainer._loss_metrics["train"]
    with fake_world(metrics):
        return loss, outputs, metrics.flush()


def _batch(batch: int, length: int, pattern: str) -> tuple[dict, dict, int]:
    labels = _labels(batch, length, pattern)
    input_ids = torch.randint(0, VOCAB, labels.shape, generator=torch.Generator().manual_seed(1))
    count = int((labels[:, 1:] != IGNORE).sum())
    plain = {"input_ids": input_ids, "labels": labels}
    capacity = max(len(row) for row in _trained(labels))
    collated = SupervisedCapacityCollator(lambda examples: dict(plain), capacity)([{}, {}])
    return collated, plain, count


@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("batch,length", SHAPES)
def test_the_trainer_scores_an_odd_shape_to_the_loss_the_full_projection_gives(batch, length, pattern):
    collated, plain, count = _batch(batch, length, pattern)
    gathered, gathered_outputs, gathered_metrics = _scored(_trainer(_qwen3()), dict(collated), count)
    full, full_outputs, full_metrics = _scored(_trainer(_qwen3()), dict(plain), count)

    capacity = max(len(row) for row in _trained(plain["labels"]))
    if capacity == 0 or capacity > length:
        # Declined: the forward took every position, so this is the stock path's own arithmetic. A batch that trains
        # nothing divides a zero sum by a zero count, which is the stock loss's NaN, not this lever's.
        assert SUPERVISED_POSITIONS_KEY not in collated
        assert gathered_outputs.logits.shape == full_outputs.logits.shape == (batch, length, VOCAB)
        assert torch.equal(gathered, full) or (math.isnan(gathered.detach()) and math.isnan(full.detach()))
        return
    assert gathered_outputs.logits.shape == (batch, capacity, VOCAB)
    assert full_outputs.logits.shape == (batch, length, VOCAB)
    torch.testing.assert_close(gathered, full, rtol=1e-6, atol=0)
    assert gathered_metrics["mean_token_accuracy"] == pytest.approx(full_metrics["mean_token_accuracy"], rel=1e-6)
    assert gathered_metrics["attended_tokens"] == full_metrics["attended_tokens"]


@pytest.mark.parametrize("pattern", PATTERNS)
def test_the_gathered_step_gives_the_head_the_gradients_the_full_projection_gives(pattern):
    collated, plain, count = _batch(3, 100, pattern)
    model = _qwen3()
    other = copy.deepcopy(model)
    _scored(_trainer(model), dict(collated), count)[0].backward()
    _scored(_trainer(other), dict(plain), count)[0].backward()

    gathered = model.lm_head.weight.grad
    full = other.lm_head.weight.grad
    assert gathered is not None and full is not None
    if max(len(row) for row in _trained(plain["labels"])) == 0:
        assert torch.count_nonzero(gathered) == torch.count_nonzero(full) == 0
        return
    assert torch.count_nonzero(full) > 0
    torch.testing.assert_close(gathered, full, rtol=1e-6, atol=1e-8)


def _fp64_reference(plane: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(loss sum, gradient)`` of ``sum(-log p(target))`` over the rows with a target, in float64."""
    kept = targets != IGNORE
    values = plane[kept].to(torch.float64)
    log_probs = values - torch.logsumexp(values, dim=-1, keepdim=True)
    gradient = torch.zeros_like(plane, dtype=torch.float64)
    gradient[kept] = torch.softmax(values, dim=-1)
    gradient[kept, targets[kept]] -= 1
    return -log_probs.gather(1, targets[kept].reshape(-1, 1)).sum(), gradient


KERNEL_SHAPES = [
    (0, 7),
    (1, 7),
    (1, 40),
    (3, 7),
    (3, 40),
    (9, 40),
    (100, 7),
    (100, 40),
    (3000, 7),
    (5000, 7),
    (15000, 7),
]


@needs_triton_driver
@pytest.mark.parametrize("rows,vocab", KERNEL_SHAPES)
@pytest.mark.parametrize("pattern", ["all", "none", "mixed"])
def test_the_folded_loss_holds_every_row_count_and_vocabulary(rows, vocab, pattern):
    generator = torch.Generator().manual_seed(rows * 100 + vocab)
    plane = (torch.randn((rows, vocab), generator=generator) * 4).to(torch.bfloat16)
    if pattern == "none":
        targets = torch.full((rows,), IGNORE, dtype=torch.int64)
    elif pattern == "all":
        targets = torch.randint(0, vocab, (rows,), generator=generator)
    else:
        targets = torch.randint(0, vocab, (rows,), generator=generator)
        targets[::3] = IGNORE
    count = torch.tensor(float(max(int((targets != IGNORE).sum()), 1)))
    logits = plane.clone().requires_grad_(True)

    loss = cast(torch.Tensor, bf16_cross_entropy_sum(logits, targets, count))
    assert loss.shape == () and torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None
    gradient = logits.grad
    assert gradient.shape == (rows, vocab) and torch.isfinite(gradient).all()
    if pattern == "none":
        # Every row ignored: no row's gradient is written and the sum is the empty one, exactly. The count is the one
        # a batch like this really carries, and a zero count is read as one, so an empty batch scores 0 and never NaN.
        assert float(loss.detach()) == 0.0 and torch.count_nonzero(gradient) == 0
        zero_logits = plane.clone().requires_grad_(True)
        zero = cast(torch.Tensor, bf16_cross_entropy_sum(zero_logits, targets, torch.zeros(())))
        assert float(zero) == 0.0
        (zero_gradient,) = torch.autograd.grad(zero, zero_logits)
        assert torch.isfinite(zero_gradient).all() and torch.count_nonzero(zero_gradient) == 0
        return
    if rows <= 100:
        reference_loss, reference_gradient = _fp64_reference(plane, targets)
        assert float(loss.detach()) == pytest.approx(float(reference_loss) / float(count), rel=1e-2)
        torch.testing.assert_close(gradient.to(torch.float64), reference_gradient / float(count), rtol=0.2, atol=1e-3)
        # A zero count is read as one, so a caller that hands it with supervised rows gets the raw sum, finite.
        zero = cast(torch.Tensor, bf16_cross_entropy_sum(plane.clone(), targets, torch.zeros(())))
        assert float(zero) == pytest.approx(float(reference_loss), rel=1e-2)


@needs_triton_driver
@pytest.mark.parametrize("batch", BATCHES)
@pytest.mark.parametrize("length", LENGTHS)
@pytest.mark.parametrize("pattern", PATTERNS)
def test_the_loss_replacement_returns_a_scored_batch_or_the_stock_loss(batch, length, pattern):
    labels = _labels(batch, length, pattern)
    generator = torch.Generator().manual_seed(3)
    count = torch.tensor(int((labels[:, 1:] != IGNORE).sum()))
    planes = {
        "bf16": torch.randn((batch, length, 11), generator=generator).to(torch.bfloat16),
        "fp32": torch.randn((batch, length, 11), generator=generator),
    }
    # A count the step cannot fold: the fork hands the call to the stock loss rather than building a device tensor.
    host_count: Any = int(count)
    for dtype, plane in planes.items():
        loss = cast(torch.Tensor, bf16_for_causal_lm_loss(plane, labels, vocab_size=11, num_items_in_batch=count))
        assert loss.shape == ()
        stock = loss_utils.ForCausalLMLoss(plane, labels, vocab_size=11, num_items_in_batch=count)
        integer = cast(
            torch.Tensor, bf16_for_causal_lm_loss(plane, labels, vocab_size=11, num_items_in_batch=host_count)
        )
        stock_integer = loss_utils.ForCausalLMLoss(plane, labels, vocab_size=11, num_items_in_batch=host_count)
        torch.testing.assert_close(integer, stock_integer, rtol=0, atol=0, equal_nan=True)
        if dtype == "fp32":
            torch.testing.assert_close(loss, stock, rtol=0, atol=0, equal_nan=True)
        elif count == 0:
            # The stock loss divides the empty sum by zero; the fork clamps the divisor and scores the empty batch 0.
            assert float(loss) == 0.0 and math.isnan(stock)
        else:
            torch.testing.assert_close(loss, stock, rtol=1e-3, atol=1e-6)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
