#!/usr/bin/env python
"""The chunked softcapped head: the cap chain a BF16 head runs, one row chunk at a time, with the objective, the
analytical gradients, the accuracy and the entropy moment unchanged by the chunk budget."""

import pytest
import torch
import torch.nn.functional as F

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.liger.softcap_head import (
    CHUNK_BUDGET_BYTES,
    CHUNK_MEM_CONSTS,
    capped_logits,
    chunk_rows,
    resolve_chunk_mem_const,
    rounded_softcap,
    softcapped_ce_scores,
)

ROWS, HIDDEN, VOCAB, CAP = 37, 8, 64, 30.0
# `round_bf16(30·round_bf16(tanh(round_bf16(10/30))))` and the fp32 expression it must not be mistaken for.
ROUNDED_CAP_AT_TEN = 9.6875
FP32_CAP_AT_TEN = 9.64538288116455
# The scored run's shape: Gemma 4's vocabulary and hidden size, where the floor's plan decides the chunk.
LARGE_HIDDEN, LARGE_VOCAB = 2816, 262144


def _rows(*, dtype=torch.bfloat16) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    hidden = torch.randn(ROWS, HIDDEN, generator=generator, dtype=dtype).requires_grad_()
    weight = torch.randn(VOCAB, HIDDEN, generator=generator, dtype=dtype).requires_grad_()
    targets = torch.randint(0, VOCAB, (ROWS,), generator=generator)
    targets[::5] = LABEL_IGNORE_INDEX
    return hidden, weight, targets


def _whole_plane(hidden, weight, targets) -> tuple[torch.Tensor, torch.Tensor]:
    """The stock route: the projection, the cap in the logit dtype, then the fp32 cross-entropy over the summed rows."""
    capped = rounded_softcap(hidden @ weight.t(), CAP).float()
    return capped, F.cross_entropy(capped, targets, ignore_index=LABEL_IGNORE_INDEX, reduction="sum")


def test_the_rounded_cap_is_the_cap_chain_a_bf16_head_runs():
    """`round_bf16(c·round_bf16(tanh(round_bf16(z/c))))`, pinned at a value the two routes disagree on."""
    logits = torch.tensor([[10.0]])
    assert float(rounded_softcap(logits, CAP)) == ROUNDED_CAP_AT_TEN
    assert float(capped_logits(logits, CAP, rounded=False)) == pytest.approx(FP32_CAP_AT_TEN, abs=1e-8)
    assert ROUNDED_CAP_AT_TEN - FP32_CAP_AT_TEN > 0.04, "the modes agree, so nothing here would catch a dropped cast"


def test_the_rounded_cap_rounds_at_every_operation_of_the_chain():
    """A cap that rounds only its result is not the stock chain: the inner casts each move the value."""
    logits = torch.randn(512, generator=torch.Generator().manual_seed(1))
    only_the_end = (torch.tanh(logits / CAP) * CAP).to(torch.bfloat16).float()
    everywhere = rounded_softcap(logits, CAP).float()
    assert not torch.equal(only_the_end, everywhere)
    assert torch.allclose(everywhere, only_the_end, atol=0.05)


@pytest.mark.parametrize(
    ("total_rows", "rows_per_chunk"),
    [(1024, 128), (2048, 256), (8192, 1024), (16384, 1024), (32768, 1024), (49152, 1024)],
)
def test_the_floor_plans_the_chunk_it_was_specified_with(total_rows, rows_per_chunk):
    """The shape-driven plan: the widest multiplier whose BF16 chunk fits the budget, and the chunk it buys."""
    budget = resolve_chunk_mem_const(total_rows, LARGE_HIDDEN, LARGE_VOCAB)
    assert chunk_rows(total_rows, LARGE_HIDDEN, LARGE_VOCAB, budget) == rows_per_chunk
    assert rows_per_chunk * LARGE_VOCAB * 2 <= CHUNK_BUDGET_BYTES


def test_the_plan_takes_the_largest_multiplier_that_fits_and_one_when_none_does():
    assert resolve_chunk_mem_const(1024, LARGE_HIDDEN, LARGE_VOCAB) == CHUNK_MEM_CONSTS[0]
    smaller = resolve_chunk_mem_const(16384, LARGE_HIDDEN, LARGE_VOCAB)
    assert smaller < CHUNK_MEM_CONSTS[0], "a wider multiplier over the budget was still chosen"
    # A budget under every multiplier leaves the conservative fused baseline.
    assert resolve_chunk_mem_const(49152, LARGE_HIDDEN, LARGE_VOCAB, budget_bytes=1) == CHUNK_MEM_CONSTS[-1]


@pytest.mark.parametrize("chunk_mem_const", CHUNK_MEM_CONSTS)
def test_a_chunk_keeps_the_loss_the_accuracy_and_the_entropy_of_the_whole_plane(chunk_mem_const):
    hidden, weight, targets = _rows()
    capped, whole_sum = _whole_plane(hidden, weight, targets)
    supervised = targets != LABEL_IGNORE_INDEX
    whole_entropy = (-(F.log_softmax(capped, dim=-1) * F.log_softmax(capped, dim=-1).exp()).sum(-1) * supervised).sum()
    whole_hits = ((capped.argmax(dim=-1) == targets) & supervised).sum()

    scores = softcapped_ce_scores(hidden, weight, targets, cap=CAP, chunk_mem_const=chunk_mem_const)

    assert torch.allclose(scores.loss_sum, whole_sum, rtol=1e-6)
    assert torch.allclose(scores.entropy_sum, whole_entropy, rtol=1e-5)
    assert int(scores.hits) == int(whole_hits)
    assert int(scores.scored) == int(supervised.sum())


def test_the_denominator_is_the_supervised_rows_or_the_callers_own_count():
    hidden, weight, targets = _rows()
    _, whole_sum = _whole_plane(hidden, weight, targets)
    plain = F.cross_entropy(
        rounded_softcap(hidden @ weight.t(), CAP).float(), targets, ignore_index=LABEL_IGNORE_INDEX, reduction="mean"
    )
    scores = softcapped_ce_scores(hidden, weight, targets, cap=CAP, chunk_mem_const=4)
    assert torch.allclose(scores.loss_sum / scores.scored, plain, rtol=1e-6)
    # Trainer's global count: the same sum over the world's supervised rows.
    assert torch.allclose(scores.loss_sum / 3, whole_sum / 3, rtol=1e-6)


@pytest.mark.parametrize("chunk_mem_const", (4, 1))
def test_fp64_chunks_hold_the_objective_and_both_analytical_gradients(chunk_mem_const):
    """Rows are independent and each sees the whole vocabulary, so the budget may move only the summation order."""
    reference_hidden, reference_weight, targets = _rows(dtype=torch.float64)
    whole = softcapped_ce_scores(reference_hidden, reference_weight, targets, cap=CAP, chunk_mem_const=8)
    (whole.loss_sum / whole.scored).backward()
    reference_grads = (reference_hidden.grad.clone(), reference_weight.grad.clone())
    loss = float((whole.loss_sum / whole.scored).detach())

    hidden, weight, _ = _rows(dtype=torch.float64)
    chunked = softcapped_ce_scores(hidden, weight, targets, cap=CAP, chunk_mem_const=chunk_mem_const)
    (chunked.loss_sum / chunked.scored).backward()

    assert float((chunked.loss_sum / chunked.scored).detach()) == pytest.approx(loss, rel=1e-12)
    assert torch.allclose(hidden.grad, reference_grads[0], atol=1e-12, rtol=1e-10)
    assert torch.allclose(weight.grad, reference_grads[1], atol=1e-12, rtol=1e-10)
    assert reference_grads[0].abs().sum() > 0 and reference_grads[1].abs().sum() > 0


def test_the_bf16_gradient_matches_eager_autograd_through_the_stock_head():
    """A BF16 weight gradient sums its rows in a different order per chunk, so it lands within a couple of BF16 ulps
    of the whole-plane route rather than at the fp64 tolerance the exactness test holds."""
    hidden, weight, targets = _rows()
    _, whole_sum = _whole_plane(hidden, weight, targets)
    whole_sum.backward()
    whole_grads = (hidden.grad.clone(), weight.grad.clone())
    hidden.grad = weight.grad = None

    scores = softcapped_ce_scores(hidden, weight, targets, cap=CAP, chunk_mem_const=4)
    scores.loss_sum.backward()

    for chunked, whole in zip((hidden.grad, weight.grad), whole_grads, strict=True):
        ulp = float(whole.abs().max()) * 2**-8
        assert float((chunked - whole).abs().max()) <= 2 * ulp, (
            "a BF16 head's gradient moved by more than a chunk's order"
        )
        assert float((chunked - whole).norm() / whole.norm()) < 1e-2


@pytest.mark.parametrize("rounded, tolerance", [(False, 1e-6), (True, 1e-2)])
def test_an_incoming_scalar_scales_both_gradients(rounded, tolerance):
    """A trainer scales the loss before backward; the head must not bake the scalar in. A scalar in the head would
    move the gradient by order one, the rounded chain only by the BF16 step it quantises its own backward in."""
    hidden, weight, targets = _rows(dtype=torch.float64)
    plain = softcapped_ce_scores(hidden, weight, targets, cap=CAP, chunk_mem_const=4, rounded=rounded)
    (plain.loss_sum / plain.scored).backward()
    ones = (hidden.grad.clone(), weight.grad.clone())

    hidden.grad = weight.grad = None
    scaled = softcapped_ce_scores(hidden, weight, targets, cap=CAP, chunk_mem_const=4, rounded=rounded)
    ((scaled.loss_sum / scaled.scored) * 2.5).backward()
    for chunked, one in zip((hidden.grad, weight.grad), ones, strict=True):
        expected = one * 2.5
        assert float((chunked - expected).norm() / expected.norm()) < tolerance


def test_a_rank_without_a_supervised_row_stacks_a_zero_that_carries_the_graph():
    """The global denominator is positive elsewhere, so this rank's share is a zero the backward still walks."""
    hidden, weight, _ = _rows()
    hidden.grad = weight.grad = None
    targets = torch.full((ROWS,), LABEL_IGNORE_INDEX)
    scores = softcapped_ce_scores(hidden, weight, targets, cap=CAP, chunk_mem_const=4)
    assert float(scores.loss_sum.detach()) == 0 and int(scores.scored) == 0
    (scores.loss_sum / 5).backward()
    assert hidden.grad is not None and float(hidden.grad.abs().sum()) == 0


def test_a_zero_denominator_keeps_torchs_mean_answer():
    """An all-ignored plane under `mean` is a nan, not a zero, and the fused head must not change that."""
    hidden, weight, _ = _rows()
    targets = torch.full((ROWS,), LABEL_IGNORE_INDEX)
    scores = softcapped_ce_scores(hidden, weight, targets, cap=CAP, chunk_mem_const=4)
    assert torch.isnan(scores.loss_sum / scores.scored)
    assert float(scores.entropy_sum) == 0


def test_an_empty_plane_is_a_zero_that_still_carries_the_graph():
    hidden = torch.empty(0, HIDDEN, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(VOCAB, HIDDEN, dtype=torch.bfloat16, requires_grad=True)
    scores = softcapped_ce_scores(hidden, weight, torch.empty(0, dtype=torch.long), cap=CAP)
    assert float(scores.loss_sum.detach()) == 0 and scores.loss_sum.requires_grad and int(scores.scored) == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
