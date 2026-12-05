"""Offline GRPO on the real tokens: the loss and every gradient of the unpadded step match the padded step."""

from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset
from transformers import LlamaConfig, LlamaForCausalLM

from halo.callbacks.gradient_checkpointing_plan import install_token_bound_guard
from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
from halo.models.head_transform import IDENTITY_HEAD_TRANSFORM
from halo.trainers.grpo.offline.checkpointing_plan import offline_row_token_bound
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.grpo.offline.unpadded_rows import (
    MIN_SHARE_ENV,
    UNPADDED_ENV,
    packs_unpadded_rows,
    padded_share,
    unpadded_attn_default,
    unpadded_batch,
    unpadded_refusal,
)
from halo.trainers.metrics.world_metrics import WorldMetrics


def _accelerator() -> SimpleNamespace:
    return SimpleNamespace(unwrap_model=lambda model: model, device=torch.device("cpu"))


VOCAB = 64
# Four rows of unequal prompt and completion length.
ROWS = [(3, 9), (7, 2), (1, 5), (6, 12)]
GRAD_RTOL = 2e-6


def _model(dtype: torch.dtype) -> LlamaForCausalLM:
    config = LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    config._attn_implementation = "sdpa"
    torch.manual_seed(0)
    return LlamaForCausalLM(config).to(dtype)


def _batch() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    features = [
        {
            "prompt_input_ids": torch.randint(1, VOCAB, (prompt,), generator=generator).tolist(),
            "completion_input_ids": torch.randint(1, VOCAB, (completion,), generator=generator).tolist(),
            "group_id": index // 2,
            "group_size": 2,
            "advantage": [1.5, -0.5, 0.7, -0.9][index],
        }
        for index, (prompt, completion) in enumerate(ROWS)
    ]
    return OfflineGRPODataCollatorWithPadding(pad_token_id=0)(features)


def _trainer(model: LlamaForCausalLM, loss_type: str) -> OfflineGRPOTrainer:
    trainer = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
    trainer.model = model
    trainer.accelerator = _accelerator()
    trainer.parallelism_config = SimpleNamespace(is_cp_mode=False)
    trainer.args = SimpleNamespace(
        policy_gradient_formulation="reinforce", per_device_train_batch_size=len(ROWS), per_device_eval_batch_size=1
    )
    trainer._pp_runner = None
    trainer._use_chunked_grpo_logprobs = True
    trainer.temperature = 1.0
    trainer.beta = 0.0
    trainer.min_log_prob = None
    trainer.loss_type = loss_type
    trainer.max_completion_length = 16
    trainer._sign_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}
    trainer._head_transform = lambda _model: IDENTITY_HEAD_TRANSFORM
    # sdpa reads its documents off position_ids, which the model-level refusal (a varlen kernel only) does not allow.
    trainer._unpadded_reason = None
    return trainer


def _step(dtype: torch.dtype, loss_type: str, monkeypatch, *, unpadded: bool, refusing: bool = False):
    monkeypatch.setenv(UNPADDED_ENV, "1" if unpadded else "0")
    monkeypatch.setenv(MIN_SHARE_ENV, "0.1")
    model = _model(dtype)
    trainer = _trainer(model, loss_type)
    if refusing:
        del trainer._unpadded_reason
    calls = []
    original_packed = trainer._packed_hidden_state
    trainer._packed_hidden_state = lambda unwrapped, rows: (
        calls.append(rows.input_ids.shape) or original_packed(unwrapped, rows)
    )
    loss = trainer._compute_loss_inner(model, _batch(), normalizer=None)
    loss.backward()
    grads = [p.grad.clone() for p in model.parameters()]
    return loss.detach(), grads, calls


@pytest.mark.parametrize("loss_type", ["dapo", "grpo", "dr_grpo"])
def test_the_unpadded_step_matches_the_padded_step(loss_type, monkeypatch):
    padded_loss, padded_grads, padded_calls = _step(torch.float64, loss_type, monkeypatch, unpadded=False)
    loss, grads, calls = _step(torch.float64, loss_type, monkeypatch, unpadded=True)
    assert padded_calls == [] and len(calls) == 1
    real = sum(prompt + completion for prompt, completion in ROWS)
    assert calls[0] == (1, real), "the backbone sees the real tokens and no pad"
    assert loss.item() == pytest.approx(padded_loss.item(), rel=1e-12)
    for got, want in zip(grads, padded_grads, strict=True):
        scale = want.abs().max().clamp(min=1e-30)
        assert (got - want).abs().max() / scale <= GRAD_RTOL


def test_the_padded_share_is_the_batch_spread(monkeypatch):
    batch = _batch()
    mask = torch.cat([batch["prompt_attention_mask"], batch["completion_attention_mask"]], dim=1)
    width = mask.size(1)
    real = sum(prompt + completion for prompt, completion in ROWS)
    unpadded = unpadded_batch(mask, batch["completion_input_ids"].size(1), 0.0)
    assert unpadded.padded_share == pytest.approx(1 - real / (len(ROWS) * width))
    assert padded_share(unpadded.spans[0], width) == unpadded.padded_share
    assert unpadded_batch(mask, batch["completion_input_ids"].size(1), 0.99) is None


def test_a_model_the_packed_call_cannot_isolate_keeps_the_padded_path(monkeypatch):
    """sdpa is no varlen kernel, so the run decides once to refuse and every batch takes the padded path."""
    padded_loss, _, _ = _step(torch.float64, "dapo", monkeypatch, unpadded=False)
    loss, _, calls = _step(torch.float64, "dapo", monkeypatch, unpadded=True, refusing=True)
    assert calls == [] and loss.item() == padded_loss.item()
    assert "attention backend" in unpadded_refusal(_model(torch.float32), len(ROWS))
    assert "no pads" in unpadded_refusal(_model(torch.float32), 1)


def test_a_dense_batch_and_the_off_switch_keep_the_padded_path(monkeypatch):
    monkeypatch.setenv(UNPADDED_ENV, "1")
    dense = torch.ones(3, 8, dtype=torch.long)
    assert unpadded_batch(dense, 4, 0.10) is None
    _, _, calls = _step(torch.float32, "dapo", monkeypatch, unpadded=False)
    assert calls == []


def test_a_run_the_gate_accepts_scores_through_the_chunked_path(monkeypatch):
    """A row config that leaves use_chunked_grpo_logprobs unset still takes the unpadded step on a varlen backend."""
    model = _model(torch.float32)
    args = SimpleNamespace(per_device_train_batch_size=len(ROWS))
    monkeypatch.setenv(UNPADDED_ENV, "1")
    model.config._attn_implementation = "flash_attention_3"
    assert packs_unpadded_rows(args, None, model)
    assert not packs_unpadded_rows(args, SimpleNamespace(is_pp_mode=True), model)
    assert not packs_unpadded_rows(SimpleNamespace(per_device_train_batch_size=1), None, model)
    model.config._attn_implementation = "sdpa"
    assert not packs_unpadded_rows(args, None, model)
    monkeypatch.setenv(UNPADDED_ENV, "0")
    model.config._attn_implementation = "flash_attention_3"
    assert not packs_unpadded_rows(args, None, model)


def test_a_run_the_unpadded_step_may_take_loads_a_flash_kernel_in_place_of_sdpa(monkeypatch):
    unpinned, pinned = SimpleNamespace(attn_implementation=None), SimpleNamespace(attn_implementation="sdpa")
    rows8, rows1 = SimpleNamespace(per_device_train_batch_size=8), SimpleNamespace(per_device_train_batch_size=1)
    plain = SimpleNamespace(is_pp_mode=False, is_cp_mode=False)
    monkeypatch.setenv(UNPADDED_ENV, "1")
    assert unpadded_attn_default("sdpa", unpinned, rows8, plain) is None
    assert unpadded_attn_default("sdpa", pinned, rows8, plain) == "sdpa"
    assert unpadded_attn_default("sdpa", unpinned, rows1, plain) == "sdpa"
    assert unpadded_attn_default("sdpa", unpinned, rows8, SimpleNamespace(is_pp_mode=False, is_cp_mode=True)) == "sdpa"
    assert unpadded_attn_default(None, unpinned, rows8, plain) is None
    monkeypatch.setenv(UNPADDED_ENV, "0")
    assert unpadded_attn_default("sdpa", unpinned, rows8, plain) == "sdpa"


def test_the_checkpointing_plans_real_bound_is_the_token_count_the_guard_reads_on_the_unpadded_step(monkeypatch):
    """With every batch unpadded the bound is the rows' real tokens, which the planner's guard at decoder layer 0 sees
    exactly: the guard passes the batch at the bound and raises one token below it."""
    monkeypatch.setenv(UNPADDED_ENV, "1")
    monkeypatch.setenv(MIN_SHARE_ENV, "0")
    model = _model(torch.float32)
    trainer = _trainer(model, "dapo")
    dataset = Dataset.from_dict(
        {
            "prompt_input_ids": [[7] * prompt for prompt, _ in ROWS],
            "completion_input_ids": [[8] * completion for _, completion in ROWS],
        }
    )
    plain = SimpleNamespace(is_cp_mode=False, is_pp_mode=False)
    args = SimpleNamespace(per_device_train_batch_size=len(ROWS))
    bound = offline_row_token_bound(args, plain, dataset, unpadded_share=trainer.unpadded_step_share())
    real = sum(prompt + completion for prompt, completion in ROWS)
    assert bound == real < offline_row_token_bound(args, plain, dataset)
    for limit, passes in ((bound, True), (bound - 1, False)):
        handle = install_token_bound_guard(model, limit)
        try:
            if passes:
                trainer._compute_loss_inner(model, _batch(), normalizer=None)
            else:
                with pytest.raises(RuntimeError, match=f"{real} tokens, past the {limit}"):
                    trainer._compute_loss_inner(model, _batch(), normalizer=None)
        finally:
            handle.remove()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
