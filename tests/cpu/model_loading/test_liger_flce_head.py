#!/usr/bin/env python
"""The head's route through Liger's fused linear cross-entropy: the chunk plan the byte budget sets, the call the head
makes, which rows the kernel serves and which keep the torch loop or the stock head, and the kernel itself under the
Triton interpreter against float64. Nothing here compiles Triton, runs a tensor core GEMM or times anything."""

import logging
import types
from unittest.mock import patch

import pytest
import torch
from torch import nn
from torch.distributed.fsdp._fully_shard import _fsdp_init
from transformers.models.gemma4.modeling_gemma4 import Gemma4CausalLMOutputWithPast

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.liger import flce_head
from halo.model_loading.liger.flce_head import (
    CHUNK_BUDGET_BYTES,
    LONG_CHUNK_BUDGET_BYTES,
    LONG_ROWS,
    flce_ce_scores,
    kernel_serves,
    plan_chunk_mem_const,
)
from halo.model_loading.liger.multimodal_head import (
    ENTROPY_SUM_ATTR,
    WRAPPER_FUSED_HEAD_ROUTES,
    HeadTerms,
    _keeps_the_stock_head,
    _loss_output,
    wrapper_head_loss,
)
from halo.model_loading.liger.softcap_head import chunk_rows
from halo.models.head_transform import HeadTransform
from tests.common import flce_head_reference
from tests.common.repo import probe_findings

CAP = 30.0
# The scored run's shape: Gemma 4's vocabulary and hidden size, the BF16 logit plane.
HIDDEN, VOCAB, BF16_BYTES = 2816, 262144, 2
_KERNEL_MARKER = "FLCE_KERNEL_MISMATCHES:"
_MODEL_MARKER = "FLCE_MODEL_MISMATCHES:"


def _probe(check: str, marker: str) -> str:
    return f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.flce_interpreter_reference import {check}
print({marker!r} + "|".join({check}()))
"""


class _Kernel:
    """Stands in for Liger's operator: records the call and scores every supervised row as predicted."""

    def __init__(self):
        self.calls: list[tuple[tuple, dict]] = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        hidden, _, targets = args
        loss = hidden.float().sum() * 0.0 + float((targets != LABEL_IGNORE_INDEX).sum())
        return types.SimpleNamespace(loss=loss, predicted_tokens=targets.clone())


def _rows(count: int = 12, vocab: int = 32, hidden: int = 8):
    generator = torch.Generator().manual_seed(0)
    rows = torch.randn(count, hidden, generator=generator, dtype=torch.bfloat16).requires_grad_()
    weight = torch.randn(vocab, hidden, generator=generator, dtype=torch.bfloat16).requires_grad_()
    targets = torch.randint(0, vocab, (count,), generator=generator)
    targets[::4] = LABEL_IGNORE_INDEX
    return rows, weight, targets


# The rows a chunk holds for each call size at the scored shape: one chunk up to the budget, then 1,024 rows, then 512,
# then the operator's own floor of 1,024 from 24,577 rows up, where its smallest plan is already past 256 MiB.
@pytest.mark.parametrize(
    "tokens, rows_per_chunk",
    [(1, 1), (3, 3), (100, 100), (1024, 1024), (4096, 1024), (5120, 1024), (5121, 512), (8192, 512), (32768, 512)]
    + [(49152, 1024)],
)
def test_the_byte_budget_sets_the_rows_of_a_chunk(tokens, rows_per_chunk):
    """512 MiB of logits a chunk up to 5,120 rows, 256 MiB past it, the fewest chunks that fit."""
    multiplier = plan_chunk_mem_const(tokens, HIDDEN, VOCAB, BF16_BYTES)
    assert chunk_rows(tokens, HIDDEN, VOCAB, multiplier) == rows_per_chunk


@pytest.mark.parametrize("tokens", [1, 3, 100, 129, 1024, 3000, 4096, 5120, 5121, 8192, 16384, 32768])
def test_every_planned_chunk_fits_its_budget_until_the_operators_floor(tokens):
    budget = CHUNK_BUDGET_BYTES if tokens <= LONG_ROWS else LONG_CHUNK_BUDGET_BYTES
    multiplier = plan_chunk_mem_const(tokens, HIDDEN, VOCAB, BF16_BYTES)
    assert chunk_rows(tokens, HIDDEN, VOCAB, multiplier) * VOCAB * BF16_BYTES <= budget


def test_past_the_floor_the_plan_is_the_operators_smallest_chunk_and_exceeds_the_long_budget():
    """No multiplier below 1 exists, so at 49,152 rows the chunk is the 512 MiB the operator's own default holds."""
    assert plan_chunk_mem_const(49152, HIDDEN, VOCAB, BF16_BYTES) == 1
    assert chunk_rows(49152, HIDDEN, VOCAB, 1) * VOCAB * BF16_BYTES > LONG_CHUNK_BUDGET_BYTES


@pytest.mark.parametrize("tokens", [1, 3, 100, 129, 1024, 3000, 4096, 5120, 5121, 8192, 16384, 32768, 49152])
def test_the_plan_takes_the_largest_multiplier_that_fits(tokens):
    """One more would hold a chunk past the budget, unless the whole plane is one chunk already."""
    budget = CHUNK_BUDGET_BYTES if tokens <= LONG_ROWS else LONG_CHUNK_BUDGET_BYTES
    multiplier = plan_chunk_mem_const(tokens, HIDDEN, VOCAB, BF16_BYTES)
    wider = chunk_rows(tokens, HIDDEN, VOCAB, multiplier + 1)
    assert wider * VOCAB * BF16_BYTES > budget or wider == chunk_rows(tokens, HIDDEN, VOCAB, multiplier)


def test_a_budget_no_multiplier_fits_plans_the_operators_floor():
    assert plan_chunk_mem_const(8192, HIDDEN, VOCAB, BF16_BYTES, budget_bytes=1) == 1


def test_the_call_asks_for_the_summed_loss_fp32_accumulation_and_the_planned_chunk():
    """The weight is tied to the embedding, so its gradient accumulates in fp32 over the chunks and is cast once."""
    rows, weight, targets = _rows()
    kernel = _Kernel()
    with patch.object(flce_head, "liger_fused_linear_cross_entropy", kernel):
        scores = flce_ce_scores(rows, weight, targets, cap=CAP)

    ((args, kwargs),) = kernel.calls
    assert args[0] is rows and args[1] is weight and args[2] is targets
    assert kwargs == {
        "ignore_index": LABEL_IGNORE_INDEX,
        "reduction": "sum",
        "softcap": CAP,
        "accum_dtype": torch.float32,
        "return_predicted_tokens": True,
        "chunk_mem_const": plan_chunk_mem_const(12, 8, 32, 2),
    }
    supervised = int((targets != LABEL_IGNORE_INDEX).sum())
    assert int(scores.scored) == supervised
    assert int(scores.hits) == supervised, "an ignored row's -1 prediction must not read as a hit, nor a miss a hit"


def test_an_ignored_row_is_never_a_hit_and_a_wrong_argmax_is_a_miss():
    rows, weight, targets = _rows()
    predicted = targets.clone()
    predicted[targets == LABEL_IGNORE_INDEX] = -1
    predicted[1] = (targets[1] + 1) % 32

    def kernel(*_args, **_kwargs):
        return types.SimpleNamespace(loss=rows.float().sum() * 0.0, predicted_tokens=predicted)

    with patch.object(flce_head, "liger_fused_linear_cross_entropy", kernel):
        scores = flce_ce_scores(rows, weight, targets, cap=CAP)
    assert int(scores.hits) == int(scores.scored) - 1


def test_an_explicit_multiplier_is_the_one_the_call_makes():
    rows, weight, targets = _rows()
    kernel = _Kernel()
    with patch.object(flce_head, "liger_fused_linear_cross_entropy", kernel):
        flce_ce_scores(rows, weight, targets, cap=CAP, chunk_mem_const=3)
    assert kernel.calls[0][1]["chunk_mem_const"] == 3


def test_no_row_is_a_zero_that_still_carries_the_graph_and_never_calls_the_kernel():
    rows, weight, _ = _rows(count=0)
    kernel = _Kernel()
    with patch.object(flce_head, "liger_fused_linear_cross_entropy", kernel):
        scores = flce_ce_scores(rows, weight, torch.empty(0, dtype=torch.long), cap=CAP)
    assert kernel.calls == []
    assert float(scores.loss_sum.detach()) == 0.0 and scores.loss_sum.requires_grad
    assert int(scores.scored) == 0 and int(scores.hits) == 0


@pytest.mark.parametrize(
    "rows, weight_dtype, weight_grad, rows_grad, serves",
    [
        ("cuda", torch.bfloat16, True, True, True),
        ("cpu", torch.bfloat16, True, True, False),
        ("cuda", torch.float32, True, True, False),
        ("cuda", torch.bfloat16, True, False, False),
        ("cuda", torch.bfloat16, False, False, True),
    ],
)
def test_the_kernel_serves_cuda_rows_of_one_dtype_that_produce_the_weights_gradient(
    rows, weight_dtype, weight_grad, rows_grad, serves
):
    """Liger takes no weight gradient from rows that need none, so that call would silently train nothing."""
    hidden = types.SimpleNamespace(is_cuda=rows == "cuda", dtype=torch.bfloat16, requires_grad=rows_grad)
    weight = types.SimpleNamespace(dtype=weight_dtype, requires_grad=weight_grad)
    assert kernel_serves(hidden, weight) is serves


def test_an_operator_without_the_chunk_budget_keeps_the_torch_loop_and_says_so(caplog):
    """A silently dropped keyword would return the operator's 64 small chunks with no error."""
    hidden = types.SimpleNamespace(is_cuda=True, dtype=torch.bfloat16, requires_grad=True)
    weight = types.SimpleNamespace(dtype=torch.bfloat16, requires_grad=True)

    def old_operator(input, weight, target, bias=None, softcap=None):
        raise AssertionError("never called")

    with patch.object(flce_head, "liger_fused_linear_cross_entropy", old_operator), caplog.at_level(logging.WARNING):
        assert not kernel_serves(hidden, weight)
    assert any("chunk_mem_const" in record.getMessage() for record in caplog.records)


def _head(vocab: int = 32, hidden: int = 8) -> nn.Linear:
    torch.manual_seed(0)
    return nn.Linear(hidden, vocab, bias=False).to(torch.bfloat16)


def test_cpu_rows_keep_the_torch_loop_and_its_entropy_and_forced_kernel_rows_report_none():
    head = _head()
    hidden = torch.randn(2, 6, 8, dtype=torch.bfloat16, requires_grad=True)
    labels = torch.randint(0, 32, (2, 6))
    transform = HeadTransform(softcap=CAP)
    kernel = _Kernel()

    torch_terms = wrapper_head_loss(head, transform, hidden, labels)
    assert torch_terms.entropy_sum is not None

    with patch.object(flce_head, "liger_fused_linear_cross_entropy", kernel):
        fused_terms = wrapper_head_loss(head, transform, hidden, labels, fused_kernel=True)
    assert len(kernel.calls) == 1
    assert fused_terms.entropy_sum is None
    assert float(fused_terms.token_accuracy) == 1.0, "the stand-in predicts every target"
    assert float(fused_terms.loss) == pytest.approx(1.0), "the stand-in's summed loss over its own supervised count"


def test_the_trainers_count_divides_the_kernels_sum():
    head = _head()
    hidden = torch.randn(1, 5, 8, dtype=torch.bfloat16, requires_grad=True)
    labels = torch.randint(0, 32, (1, 5))
    with patch.object(flce_head, "liger_fused_linear_cross_entropy", _Kernel()):
        terms = wrapper_head_loss(
            head, HeadTransform(softcap=CAP), hidden, labels, num_items_in_batch=8, fused_kernel=True
        )
    assert float(terms.loss) == pytest.approx(4 / 8)


@pytest.mark.parametrize("media", WRAPPER_FUSED_HEAD_ROUTES["gemma4"].media_inputs)
def test_a_forward_with_media_keeps_the_stock_head_whatever_the_kernel_serves(media):
    """Image features replace the sequence the labels were shifted against, so such a forward needs the stock logits."""
    route = WRAPPER_FUSED_HEAD_ROUTES["gemma4"]
    assert _keeps_the_stock_head(route, {"labels": torch.zeros(1, 4), media: torch.zeros(1)})
    assert not _keeps_the_stock_head(route, {"labels": torch.zeros(1, 4), media: None})


def test_the_sharded_instances_output_comes_from_the_family_module_with_no_entropy_to_carry():
    """FSDP2 re-parents the composite into a class of its own that declares no output class; the fused kernel's answer
    carries no entropy moment, and the output the trainer reads says so."""
    assert not hasattr(_fsdp_init, "Gemma4CausalLMOutputWithPast")
    route = WRAPPER_FUSED_HEAD_ROUTES["gemma4"]
    backbone = types.SimpleNamespace(last_hidden_state=torch.zeros(1, 2, 4))
    terms = HeadTerms(loss=torch.tensor(1.5), token_accuracy=torch.tensor(0.5), entropy_sum=None)
    output = _loss_output(route, backbone, terms)

    assert type(output) is Gemma4CausalLMOutputWithPast
    assert float(output.loss) == 1.5 and output.logits is None
    assert getattr(output, ENTROPY_SUM_ATTR) is None


def test_the_benchmarks_fp32_reference_is_the_autograd_gradient_of_the_objective():
    """The microbench's yardstick: the chunked fp32 loss and both gradients equal fp64 autograd of the capped mean CE, and
    the gap helper reads a known perturbation."""
    rows, weight, targets = _rows(count=37, vocab=64, hidden=8)
    targets = targets.clamp(min=0)
    loss, grad_rows, grad_weight = flce_head_reference.reference(rows.detach(), weight.detach(), targets, rows=16)

    exact_rows = rows.detach().double().requires_grad_()
    exact_weight = weight.detach().double().requires_grad_()
    capped = CAP * torch.tanh((exact_rows @ exact_weight.t()) / CAP)
    expected = torch.nn.functional.cross_entropy(capped, targets)
    expected.backward()
    assert loss == pytest.approx(float(expected), rel=1e-6)
    assert flce_head_reference.gap(grad_rows, exact_rows.grad)["rel"] < 1e-5
    assert flce_head_reference.gap(grad_weight, exact_weight.grad)["rel"] < 1e-5
    perturbed = flce_head_reference.gap(exact_rows.grad * 1.5, exact_rows.grad)
    assert perturbed["rel"] == pytest.approx(0.5, rel=1e-6)
    assert perturbed["max_abs"] == pytest.approx(0.5 * float(exact_rows.grad.abs().max()), rel=1e-6)


def test_the_fused_kernel_holds_float64_at_every_length_batch_and_window_interpreted():
    """1, 3, 100, 129 and 3000 tokens, batch 1 and 3, a window with nothing supervised, one row with nothing, scattered
    ignores and the trainer's count: loss and both gradients in bf16 against float64, a zero window scoring 0.0."""
    assert probe_findings(_probe("kernel_mismatches", _KERNEL_MARKER), _KERNEL_MARKER) == []


def test_the_installed_head_on_the_fused_kernel_keeps_the_stock_loss_and_tied_gradient_interpreted():
    """The whole composite: the head's weight gradient adds to the embedding lookup's on the tied weight, and a window
    with nothing supervised, at 1 token or none, scores 0.0 with a zero gradient where stock reads NaN."""
    assert probe_findings(_probe("model_mismatches", _MODEL_MARKER), _MODEL_MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
