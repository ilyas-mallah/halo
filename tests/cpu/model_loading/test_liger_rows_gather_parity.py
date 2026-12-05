#!/usr/bin/env python
"""The supervised rows gather against the call it replaces, for the calls every other family makes, and the switch and
the log line that say which path ran. Liger's kernel is Triton-only, so ``cpu_fused_linear_ce`` runs its chunked
algorithm in torch on the same inputs: what these tests prove is the gather's arithmetic and which calls it leaves
alone, not the kernel's bits on a GPU."""

import logging
import types

import liger_kernel.transformers.model.gpt_oss as gpt_oss
import pytest
import torch
import torch.nn as nn

from halo.model_loading.liger import cross_entropy
from scripts.benchmarks.rows_gather_parity import chunk_plan, cpu_fused_linear_ce, parity

LOGGER = "halo.model_loading.liger.cross_entropy"
HIDDEN, VOCAB = 16, 48


class _Flce(torch.autograd.Function):
    """Liger's fused linear cross-entropy: the gradients come out of the forward and backward scales them."""

    @staticmethod
    def forward(ctx, hidden, weight, target, num_items_in_batch, chunk_mem_const):
        loss, grad_hidden, grad_weight = cpu_fused_linear_ce(
            hidden.detach(), weight.detach(), target, num_items_in_batch=num_items_in_batch,
            chunk_mem_const=chunk_mem_const,
        )  # fmt: skip
        ctx.save_for_backward(grad_hidden, grad_weight)
        return loss

    @staticmethod
    def backward(ctx, grad_output):
        grad_hidden, grad_weight = ctx.saved_tensors
        return grad_hidden * grad_output, grad_weight * grad_output, None, None, None


def _emulated_loss(calls=None, chunk_mem_const=1):
    """A stand-in for ``LigerForCausalLMLoss`` that records the call and shifts and flattens as Liger does."""

    def loss(hidden_states, lm_head_weight, labels, hidden_size, num_items_in_batch=None, ignore_index=-100,
             shift_labels=None, final_logit_softcapping=None, return_token_accuracy=False,
             return_predicted_tokens=False, **kwargs):  # fmt: skip
        if calls is not None:
            calls.append({"hidden_states": hidden_states, "labels": labels, "shift_labels": shift_labels, **kwargs})
        if shift_labels is None:
            shift_labels = nn.functional.pad(labels, (0, 1), value=ignore_index)[..., 1:]
        return _Flce.apply(
            hidden_states.reshape(-1, hidden_size), lm_head_weight, shift_labels.reshape(-1), num_items_in_batch,
            kwargs.get("chunk_mem_const", chunk_mem_const),
        ), None, None, None  # fmt: skip

    return loss


def _stub_model(dtype):
    class _Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_head = nn.Linear(HIDDEN, VOCAB, bias=False)

    model = _Head()
    generator = torch.Generator().manual_seed(5)
    model.lm_head.weight = nn.Parameter((torch.randn(VOCAB, HIDDEN, generator=generator) * 0.3).to(dtype))
    model.config = types.SimpleNamespace()
    transform = types.SimpleNamespace(scale_hidden=lambda hidden_states: hidden_states, logit_scale=None)
    return model, transform


def _inputs(dtype, masked, batch=2, seq=20, seed=3):
    generator = torch.Generator().manual_seed(seed)
    hidden = torch.randn(batch, seq, HIDDEN, generator=generator).to(dtype)
    labels = torch.randint(0, VOCAB, (batch, seq), generator=generator)
    labels[torch.rand(batch, seq, generator=generator) < masked] = -100
    return hidden, labels


def _run(path, dtype, hidden, labels, shift_labels=None, **kwargs):
    """``(loss, hidden grad, weight grad)`` of one call through ``path``, and what the head was handed."""
    model, transform = _stub_model(dtype)
    hidden = hidden.clone().requires_grad_(True)
    calls: list[dict] = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cross_entropy, "LigerForCausalLMLoss", _emulated_loss(calls))
        patch.setattr(gpt_oss, "LigerForCausalLMLoss", _emulated_loss(calls))
        if path == "pre_change":
            result = cross_entropy.LigerForCausalLMLoss(
                hidden_states=hidden, lm_head_weight=model.lm_head.weight, labels=labels, shift_labels=shift_labels,
                hidden_size=HIDDEN, **kwargs,
            )  # fmt: skip
            loss = result[0]
        elif path == "halo":
            loss, _ = cross_entropy._fused_causal_lm_loss(model, transform, hidden, labels, shift_labels, kwargs)
        else:
            assert cross_entropy.anchor_delegated_fused_head("gpt_oss") is True
            result = gpt_oss.LigerForCausalLMLoss(
                hidden_states=hidden, lm_head_weight=model.lm_head.weight, labels=labels, shift_labels=shift_labels,
                hidden_size=HIDDEN, **kwargs,
            )  # fmt: skip
            loss = result[0]
    loss.backward()
    return loss.detach(), hidden.grad, model.lm_head.weight.grad, calls[-1]


@pytest.fixture(autouse=True)
def _fresh_report(monkeypatch):
    monkeypatch.delenv(cross_entropy.ROWS_GATHER_ENV, raising=False)
    monkeypatch.setattr(cross_entropy, "_reported_paths", set())
    monkeypatch.setattr(cross_entropy, "is_global_main_process", lambda: True)


@pytest.mark.parametrize("path", ["halo", "delegated"])
@pytest.mark.parametrize("masked", [0.25, 0.0, 0.9])
def test_the_gathered_call_is_the_stock_loss_and_gradients_in_fp64(path, masked):
    hidden, labels = _inputs(torch.float64, masked)
    expected = _run("pre_change", torch.float64, hidden, labels)
    got = _run(path, torch.float64, hidden, labels)
    for name, new, old in zip(("loss", "hidden grad", "weight grad"), got[:3], expected[:3], strict=True):
        torch.testing.assert_close(new, old, rtol=1e-12, atol=1e-12, msg=lambda m, n=name: f"{n}: {m}")
    # Every sequence's last token is masked by the shift, so the head gets fewer rows than the stock call.
    assert got[3]["hidden_states"].shape[0] < hidden.shape[0] * hidden.shape[1]


@pytest.mark.parametrize("path", ["halo", "delegated"])
@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16])
def test_all_rows_supervised_hands_the_head_the_same_rows_and_the_same_bits(path, dtype):
    """A pre-shifted target with nothing ignored (the context-parallel call): the gather keeps every row in order."""
    hidden, labels = _inputs(dtype, 0.0)
    shift_labels = torch.randint(0, VOCAB, labels.shape, generator=torch.Generator().manual_seed(9))
    expected = _run("pre_change", dtype, hidden, None, shift_labels)
    got = _run(path, dtype, hidden, None, shift_labels)
    for new, old in zip(got[:3], expected[:3], strict=True):
        assert torch.equal(new, old)
    assert torch.equal(got[3]["hidden_states"].reshape(-1, HIDDEN), hidden.reshape(-1, HIDDEN))


@pytest.mark.parametrize("path", ["halo", "delegated"])
@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16])
def test_a_batch_with_nothing_supervised_runs_the_stock_call_untouched(path, dtype):
    hidden, _ = _inputs(dtype, 0.0)
    labels = torch.full(hidden.shape[:2], -100)
    expected = _run("pre_change", dtype, hidden, labels)
    got = _run(path, dtype, hidden, labels)
    for new, old in zip(got[:3], expected[:3], strict=True):
        assert torch.equal(new, old)
    assert got[3]["labels"] is labels
    assert got[3]["shift_labels"] is None
    assert got[3]["hidden_states"].shape == hidden.shape


@pytest.mark.parametrize("path", ["halo", "delegated"])
def test_one_supervised_token(path):
    """One scored row reaches the head. In fp64 the gradients are the stock ones; bf16 on this CPU agrees to rounding."""
    hidden, _ = _inputs(torch.float64, 0.0, batch=1, seq=20)
    labels = torch.full((1, 20), -100)
    labels[0, 7] = 11
    expected = _run("pre_change", torch.float64, hidden, labels)
    got = _run(path, torch.float64, hidden, labels)
    for new, old in zip(got[:3], expected[:3], strict=True):
        torch.testing.assert_close(new, old, rtol=1e-12, atol=1e-12)
    assert got[3]["hidden_states"].shape == (1, HIDDEN)
    bf16 = _run(path, torch.bfloat16, hidden.bfloat16(), labels)
    stock = _run("pre_change", torch.bfloat16, hidden.bfloat16(), labels)
    torch.testing.assert_close(bf16[0], stock[0], rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(bf16[1].float(), stock[1].float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(bf16[2].float(), stock[2].float(), rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("kwargs", [{"return_z_loss": True}, {"return_predicted_tokens": True}])
def test_a_z_loss_or_predicted_tokens_call_keeps_the_stock_rows(kwargs):
    model, transform = _stub_model(torch.float64)
    hidden, labels = _inputs(torch.float64, 0.25)
    calls: list[dict] = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cross_entropy, "LigerForCausalLMLoss", _emulated_loss(calls))
        cross_entropy._fused_causal_lm_loss(model, transform, hidden, labels, None, dict(kwargs))
    assert calls[0]["labels"] is labels
    assert calls[0]["hidden_states"].shape == hidden.shape


def test_an_empty_rank_keeps_the_stock_call():
    """No rows at all: nothing is gathered and the head is handed the very tensors the caller built."""
    model, transform = _stub_model(torch.float64)
    hidden, labels = torch.zeros(1, 0, HIDDEN, dtype=torch.float64), torch.zeros(1, 0, dtype=torch.long)
    seen = {}

    def capture(**kwargs):
        seen.update(kwargs)
        return torch.tensor(0.0), None, None, None

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cross_entropy, "LigerForCausalLMLoss", capture)
        cross_entropy._fused_causal_lm_loss(model, transform, hidden, labels, None, {})
    assert seen["hidden_states"] is hidden
    assert seen["labels"] is labels
    assert cross_entropy._supervised_rows(hidden, labels, None) is None


def test_the_normalisation_by_the_batch_budget_is_kept():
    hidden, labels = _inputs(torch.float64, 0.25)
    kwargs = {"num_items_in_batch": 100}
    expected = _run("pre_change", torch.float64, hidden, labels, **kwargs)
    for path in ("halo", "delegated"):
        got = _run(path, torch.float64, hidden, labels, **kwargs)
        for new, old in zip(got[:3], expected[:3], strict=True):
            torch.testing.assert_close(new, old, rtol=1e-12, atol=1e-12)


def test_the_switch_off_hands_the_head_every_row_and_says_so(monkeypatch, caplog):
    monkeypatch.setenv(cross_entropy.ROWS_GATHER_ENV, "0")
    hidden, labels = _inputs(torch.float64, 0.25)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        got = _run("halo", torch.float64, hidden, labels)
    expected = _run("pre_change", torch.float64, hidden, labels)
    for new, old in zip(got[:3], expected[:3], strict=True):
        assert torch.equal(new, old)
    assert got[3]["labels"] is labels
    assert [r.getMessage() for r in caplog.records if "HALO_LOSS_ROWS_GATHER=0" in r.getMessage()]


@pytest.mark.parametrize("value", ["", "yes", "2", "on"])
def test_a_switch_value_that_is_not_listed_raises(monkeypatch, value):
    monkeypatch.setenv(cross_entropy.ROWS_GATHER_ENV, value)
    with pytest.raises(ValueError, match="HALO_LOSS_ROWS_GATHER"):
        cross_entropy.rows_gather_mode()
    hidden, labels = _inputs(torch.float64, 0.25)
    with pytest.raises(ValueError, match="HALO_LOSS_ROWS_GATHER"):
        cross_entropy._supervised_rows(hidden, labels, None)
    with pytest.raises(ValueError, match="HALO_LOSS_ROWS_GATHER"):
        cross_entropy.anchor_delegated_fused_head("gpt_oss")


def test_the_switch_on_raises_where_the_gather_can_never_apply_and_not_for_a_masked_batch(monkeypatch):
    monkeypatch.setenv(cross_entropy.ROWS_GATHER_ENV, "1")
    hidden, labels = _inputs(torch.float64, 0.25)
    assert cross_entropy._supervised_rows(hidden, labels, None) is not None
    with pytest.raises(RuntimeError, match="z loss"):
        cross_entropy._supervised_rows(hidden, labels, None, return_z_loss=True)
    with pytest.raises(RuntimeError, match="predicted tokens"):
        cross_entropy._supervised_rows(hidden, labels, None, return_predicted_tokens=True)
    with pytest.raises(RuntimeError, match="targets for"):
        cross_entropy._supervised_rows(hidden, labels.repeat(1, 2), None)
    with pytest.raises(RuntimeError, match="no Liger forward"):
        cross_entropy.anchor_delegated_fused_head("no_such_family")
    # Data, not a reason to stop a run: a micro batch with nothing supervised takes the stock call.
    assert cross_entropy._supervised_rows(hidden, torch.full_like(labels, -100), None) is None


def test_the_path_is_logged_once_on_rank_zero(monkeypatch, caplog):
    hidden, labels = _inputs(torch.float64, 0.25)
    empty = torch.full_like(labels, -100)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        for _ in range(3):
            cross_entropy._supervised_rows(hidden, labels, None)
            cross_entropy._supervised_rows(hidden, empty, None)
            cross_entropy._supervised_rows(hidden, labels, None, return_z_loss=True)
    messages = [r.getMessage() for r in caplog.records]
    assert len(messages) == 3, messages
    assert all(r.levelno == logging.INFO for r in caplog.records)
    gathered = [m for m in messages if "supervised rows gather" in m]
    assert len(gathered) == 1 and "rows reach the head" in gathered[0] and "halo fused loss" in gathered[0]
    assert any("nothing supervised" in m and "stock call" in m for m in messages)
    assert any("z loss" in m and "stock call" in m for m in messages)
    caplog.clear()
    monkeypatch.setattr(cross_entropy, "_reported_paths", set())
    monkeypatch.setattr(cross_entropy, "is_global_main_process", lambda: False)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        cross_entropy._supervised_rows(hidden, labels, None)
    assert not caplog.records


def test_a_missing_liger_forward_is_reported_and_not_silent(caplog):
    with caplog.at_level(logging.INFO, logger=LOGGER):
        assert cross_entropy.anchor_delegated_fused_head("no_such_family") is False
    assert any("no Liger forward" in r.getMessage() for r in caplog.records)


def test_the_gpt_oss_chunk_plan_the_gather_changes():
    """At 16,384 rows a rank and a quarter masked, the head's eight chunks of 2,048 rows become six."""
    assert chunk_plan(16384, 201088, 2880, 8) == (2048, 8)
    assert chunk_plan(12288, 201088, 2880, 8) == (2048, 6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gather_parity_at_gpt_oss_widths(dtype):
    """Hidden 2880 and vocabulary 201,088 on 256 rows (a quarter masked), the chunk plan scaled down with them: the
    gathered head agrees with the stock one to the dtype's rounding and is no further from the higher precision value."""
    result = parity(256, dtype)
    rtol = {torch.float32: 1e-5, torch.bfloat16: 2e-2}[dtype]
    assert result["chunks_stock"][1] > result["chunks_gathered"][1]
    gap = result["gather_vs_stock"]
    assert gap["loss"]["max_rel_to_max"] < rtol
    assert gap["grad_hidden"]["norm_rel"] < rtol
    assert gap["grad_weight"]["norm_rel"] < rtol
    stock_error = result["stock_vs_reference"]["grad_weight"]["norm_rel"]
    gathered_error = result["gather_vs_reference"]["grad_weight"]["norm_rel"]
    assert gathered_error < 2 * stock_error + rtol


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
