#!/usr/bin/env python
"""``liger_kernel_config.head_chunk_budget`` reaches Liger's fused head as ``chunk_mem_const``, on this module's own
call site and on the forward a delegating family runs from upstream. The kernel is Triton-only, so fp64 torch runs
the same arithmetic here: one head GEMM per chunk and one cross-entropy entry per row, against the stock loss over
the full logits plane."""

import types

import liger_kernel.transformers.model.gpt_oss as gpt_oss
import pytest
import torch
import torch.nn as nn
import triton
from transformers.loss.loss_utils import ForCausalLMLoss

from halo.model_loading.liger import cross_entropy, dispatch
from halo.model_loading.liger.cross_entropy import (
    LIGER_HEAD_CHUNK_BUDGET_ATTR,
    anchor_delegated_fused_head,
    head_chunk_budget,
)

# The gpt-oss and Gemma 4 head shapes, and the tokens per rank the measured points resolve to.
GPT_OSS_HEAD = (201088, 2880)
GEMMA_HEAD = (262144, 2816)
MEASURED_TOKENS = (1024, 2048, 4096, 8192, 16384)


def _planned_chunks(tokens: int, vocab: int, hidden: int, budget: int) -> tuple[int, int]:
    """``(num_chunks, chunk_rows)`` as ``liger_kernel.ops.fused_linear_cross_entropy`` plans them from its budget."""
    inc_factor = triton.cdiv(vocab, budget * hidden)
    chunk_rows = min(triton.next_power_of_2(triton.cdiv(tokens, inc_factor)), tokens)
    return triton.cdiv(tokens, chunk_rows), chunk_rows


def _fp64_fused_loss(
    hidden_states,
    lm_head_weight,
    labels=None,
    hidden_size=None,
    num_items_in_batch=None,
    ignore_index=-100,
    shift_labels=None,
    chunk_mem_const=1,
    **kwargs,
):
    """``LigerForCausalLMLoss``'s arithmetic on CPU: the head GEMM chunk by chunk, the per-row losses summed in fp64."""
    if shift_labels is None:
        labels = nn.functional.pad(labels, (0, 1), value=ignore_index)
        shift_labels = labels[..., 1:]
    flat = hidden_states.reshape(-1, hidden_states.shape[-1])
    targets = shift_labels.reshape(-1)
    vocab, hidden = lm_head_weight.shape
    rows = flat.shape[0]
    inc_factor = triton.cdiv(vocab, chunk_mem_const * hidden)
    chunk_rows = min(triton.next_power_of_2(triton.cdiv(rows, inc_factor)), rows)
    losses = torch.zeros(rows, dtype=torch.float64)
    for start in range(0, rows, chunk_rows):
        logits = flat[start : start + chunk_rows] @ lm_head_weight.T
        losses[start : start + chunk_rows] = nn.functional.cross_entropy(
            logits, targets[start : start + chunk_rows], ignore_index=ignore_index, reduction="none"
        )
    if num_items_in_batch is not None:
        return losses.sum() / num_items_in_batch
    return losses.sum() / (targets != ignore_index).sum()


def _stock_loss(hidden_states, lm_head_weight, labels, ignore_index=-100):
    """The unchunked path in fp64: the whole logits plane, the same label shift, and the cross-entropy mean over the
    supervised rows that ``ForCausalLMLoss`` computes."""
    logits = hidden_states.reshape(-1, hidden_states.shape[-1]) @ lm_head_weight.T
    return nn.functional.cross_entropy(
        logits, _shifted(labels, ignore_index), ignore_index=ignore_index, reduction="mean"
    )


def _shifted(labels, ignore_index=-100):
    """``labels`` as the stock loss shifts them: token ``n`` predicts ``n + 1``, and the last slot is masked."""
    return nn.functional.pad(labels, (0, 1), value=ignore_index)[..., 1:]


class _Capture:
    """Stands in for ``LigerForCausalLMLoss`` and records the keywords the call site passes."""

    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return torch.tensor(0.0), None, None, None


def _stub_model(vocab: int = 64, hidden: int = 8, budget: int | None = None):
    """A model whose head is a plain projection and whose config carries the run's chunk budget."""
    model = types.SimpleNamespace(lm_head=nn.Linear(hidden, vocab, bias=False), config=types.SimpleNamespace())
    if budget is not None:
        setattr(model.config, LIGER_HEAD_CHUNK_BUDGET_ATTR, budget)
    transform = types.SimpleNamespace(scale_hidden=lambda hidden_states: hidden_states, logit_scale=None)
    return model, transform


def _batch(rows: int = 6, hidden: int = 8, vocab: int = 64):
    generator = torch.Generator().manual_seed(3)
    hidden_states = torch.randn(rows, hidden, generator=generator, dtype=torch.float64)
    labels = torch.randint(0, vocab, (rows,), generator=generator)
    labels[: rows // 4] = -100
    return hidden_states, labels


@pytest.mark.parametrize("vocab,hidden", [GPT_OSS_HEAD, GEMMA_HEAD])
@pytest.mark.parametrize("tokens", MEASURED_TOKENS)
def test_the_floor_takes_the_measured_points_from_sixty_four_chunks_to_eight(vocab, hidden, tokens):
    chunks_at_one, _ = _planned_chunks(tokens, vocab, hidden, 1)
    chunks_at_eight, chunk_rows = _planned_chunks(tokens, vocab, hidden, 8)
    assert chunks_at_one == 64
    assert chunks_at_eight == 8
    assert chunk_rows >= tokens // 8, "eight chunks of the planned rows cover the batch"


@pytest.mark.parametrize("vocab,hidden,tokens", [(*GPT_OSS_HEAD, 16384), (*GEMMA_HEAD, 8192)])
def test_the_transient_logits_stay_under_a_gib_at_the_measured_fit(vocab, hidden, tokens):
    """One bf16 buffer of the planned chunk rows, the memory budget 8 spends for its eight chunks."""
    chunk_rows = _planned_chunks(tokens, vocab, hidden, 8)[1]
    assert chunk_rows * vocab * 2 < 1 << 30


def test_the_chunked_head_matches_the_unchunked_path_in_float64():
    """The budget changes how many rows share a chunk, and nothing about the loss those rows add up to."""
    vocab, hidden, rows = 64, 8, 32
    hidden_states, labels = _batch(rows=rows, hidden=hidden, vocab=vocab)
    weight = torch.randn(vocab, hidden, generator=torch.Generator().manual_seed(5), dtype=torch.float64)
    expected = _stock_loss(hidden_states, weight, labels=labels)
    # The fp64 reference is the stock loss: transformers' own implementation agrees to fp32 precision.
    logits = (hidden_states.reshape(-1, hidden_states.shape[-1]) @ weight.T).view(*hidden_states.shape[:-1], -1)
    torch.testing.assert_close(
        ForCausalLMLoss(logits.float(), labels, vocab_size=vocab).double(), expected, rtol=1e-5, atol=1e-5
    )
    assert [_planned_chunks(rows, vocab, hidden, b)[0] for b in (1, 2, 8)] == [8, 4, 1]
    for budget in (1, 2, 8):
        fused = _fp64_fused_loss(hidden_states, weight, labels=labels, chunk_mem_const=budget)
        torch.testing.assert_close(fused, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("budget,expected", [(None, {}), (8, {"chunk_mem_const": 8}), (4, {"chunk_mem_const": 4})])
def test_the_fused_loss_passes_the_run_s_budget_to_the_kernel(monkeypatch, budget, expected):
    model, transform = _stub_model(budget=budget)
    capture = _Capture()
    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", capture)
    hidden_states, labels = _batch()
    cross_entropy._fused_causal_lm_loss(model, transform, hidden_states, labels, None, {})
    seen = capture.calls[0]
    assert {key: seen[key] for key in expected} == expected
    assert ("chunk_mem_const" in seen) is bool(expected)


def test_the_applier_is_called_without_the_budget(monkeypatch):
    """``head_chunk_budget`` is not an applier flag, so it never reaches the call that patches the classes."""
    applied = {}

    def applier(rope=True, cross_entropy=True, fused_linear_cross_entropy=False, rms_norm=True):
        applied.update(
            rope=rope,
            cross_entropy=cross_entropy,
            fused_linear_cross_entropy=fused_linear_cross_entropy,
            rms_norm=rms_norm,
        )

    monkeypatch.setitem(dispatch._TOOLKIT_LIGER_APPLIERS, "qwen3_moe", applier)
    monkeypatch.setitem(dispatch.MODEL_TYPE_TO_APPLY_LIGER_FN, "qwen3_moe", applier)
    applied_config = dispatch._run_resolved_applier(
        "qwen3_moe",
        {"cross_entropy": False, "fused_linear_cross_entropy": True},
        requested_kernels=frozenset(),
        fused_head_budget=8,
    )
    assert applied == {"rope": True, "cross_entropy": False, "fused_linear_cross_entropy": True, "rms_norm": True}
    assert applied_config == {
        "rope": True,
        "cross_entropy": False,
        "fused_linear_cross_entropy": True,
        "rms_norm": True,
    }


def test_sanitize_stamps_the_budget_and_leaves_the_caller_s_dict_alone():
    config = types.SimpleNamespace(model_type="qwen3_moe")
    request = {"cross_entropy": False, "fused_linear_cross_entropy": True, "head_chunk_budget": 8}
    sanitized = dispatch.sanitize_liger_config(request, needs_ep_layers=False, model_config=config)
    assert head_chunk_budget(config) == 8
    assert "head_chunk_budget" not in sanitized
    assert request["head_chunk_budget"] == 8, "the caller's dict can be the trainer's own config"


def test_an_unset_budget_leaves_the_kernel_s_own_default():
    config = types.SimpleNamespace(model_type="qwen3_moe")
    dispatch.sanitize_liger_config({"cross_entropy": True}, needs_ep_layers=False, model_config=config)
    assert head_chunk_budget(config) is None
    assert dispatch._delegates_fused_loss("gpt_oss") is True
    assert dispatch._delegates_fused_loss("no_such_family") is False


@pytest.mark.parametrize("budget", [0, -4, True, "8", 8.0, 2.5])
def test_the_budget_refuses_anything_but_a_positive_integer(budget):
    with pytest.raises(ValueError, match="head_chunk_budget"):
        cross_entropy.resolve_head_chunk_budget({"head_chunk_budget": budget})


def test_the_delegated_forward_takes_the_budget(monkeypatch):
    """Liger's own GPT-OSS forward binds the fused loss as a module global, and calls it with its own budget."""
    capture = _Capture()
    monkeypatch.setattr(gpt_oss, "LigerForCausalLMLoss", capture)
    assert anchor_delegated_fused_head("gpt_oss", 8) is True
    gpt_oss.LigerForCausalLMLoss(
        hidden_states=None, lm_head_weight=None, labels=None, hidden_size=None, chunk_mem_const=8
    )
    assert capture.calls[-1]["chunk_mem_const"] == 8
    # Re-anchored from the original, so a second application does not stack another budget on the first.
    assert anchor_delegated_fused_head("gpt_oss", 4) is True
    gpt_oss.LigerForCausalLMLoss(
        hidden_states=None, lm_head_weight=None, labels=None, hidden_size=None, chunk_mem_const=8
    )
    assert capture.calls[-1]["chunk_mem_const"] == 4
    assert len(capture.calls) == 2


def test_a_family_without_an_upstream_forward_is_left_alone():
    assert anchor_delegated_fused_head("no_such_family", 8) is False
