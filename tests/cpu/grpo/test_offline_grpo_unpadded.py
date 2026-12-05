"""Offline GRPO on the real tokens: the loss and every gradient of the unpadded step match the padded step."""

import inspect
import logging
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
from halo.models.head_transform import IDENTITY_HEAD_TRANSFORM
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.grpo.offline.unpadded_rows import (
    DEFAULT_MIN_ROWS,
    DEFAULT_MIN_SHARE,
    MIN_ROWS_ENV,
    MIN_SHARE_ENV,
    UNPADDED_ENV,
    log_unpadded_plan,
    packs_unpadded_rows,
    padded_share,
    small_batch_refusal,
    unpadded_attn_default,
    unpadded_batch,
    unpadded_min_rows,
    unpadded_refusal,
    unpadded_step_refusal,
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
    monkeypatch.setenv(MIN_ROWS_ENV, "1")  # the row gate has its own tests below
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


# --- The small batch gate: rows per rank pick the unpadded step or the base's own path for the whole run ----------------


def _flash_model() -> LlamaForCausalLM:
    model = _model(torch.float32).train()
    model.config._attn_implementation = "flash_attention_3"
    return model


PLAIN = SimpleNamespace(is_pp_mode=False, is_cp_mode=False)
UNPINNED = SimpleNamespace(attn_implementation=None)


def _args(rows: int) -> SimpleNamespace:
    return SimpleNamespace(per_device_train_batch_size=rows)


def _gate_trainer(batch_size: int):
    """A trainer whose two scoring paths only record which one ran (no flash kernel on a CPU host). Its chunked flag is
    on, as a config that forces the chunked scorer leaves it, so the row gate alone must keep the padded path."""
    trainer = _trainer(_flash_model(), "dapo")
    del trainer._unpadded_reason
    trainer.args = _args(batch_size)
    taken: list[str] = []

    @contextmanager
    def scoring_unpadded(spans):
        taken.append("unpadded")
        yield

    trainer._scoring_unpadded = scoring_unpadded
    trainer._get_per_token_logps = lambda *args: taken.append("scored") or None
    return trainer, taken


COMPLETION_WIDTH, PROMPT_WIDTH = 8, 12


def _mask(rows: int, real_tokens: int) -> torch.Tensor:
    """Row 0 fills the width; every other row holds ``real_tokens`` real tokens (a left padded prompt, then a right
    padded completion, one contiguous span)."""
    mask = torch.zeros(rows, PROMPT_WIDTH + COMPLETION_WIDTH, dtype=torch.long)
    mask[0] = 1
    prompt = min(real_tokens - 1, PROMPT_WIDTH)
    completion = real_tokens - prompt
    for row in range(1, rows):
        mask[row, PROMPT_WIDTH - prompt : PROMPT_WIDTH + completion] = 1
    return mask


@pytest.fixture(autouse=True)
def _gate_env(monkeypatch):
    monkeypatch.setenv(UNPADDED_ENV, "1")
    monkeypatch.delenv(MIN_ROWS_ENV, raising=False)
    monkeypatch.delenv(MIN_SHARE_ENV, raising=False)


@pytest.mark.parametrize("rows", range(1, 17))
@pytest.mark.parametrize("real_tokens", [20, 19, 18, 12, 4])
def test_the_gate_grid_runs_the_unpadded_step_by_rows_and_padded_share(rows, real_tokens):
    trainer, taken = _gate_trainer(rows)
    mask = _mask(rows, real_tokens)
    share = 1.0 - mask.sum().item() / mask.numel()
    trainer._policy_token_logps(trainer.model, mask, mask, COMPLETION_WIDTH)
    unpadded = rows >= DEFAULT_MIN_ROWS and share >= DEFAULT_MIN_SHARE
    assert taken == (["unpadded", "scored"] if unpadded else ["scored"]), (rows, share)


@pytest.mark.parametrize("rows", range(1, 17))
def test_the_three_switches_agree_on_every_batch_size(rows):
    """The unpadded step, the chunked scorer and the flash default are one plan: all on from the gate's rows, all off
    below it, as the toggle off is (the base's own path)."""
    model = _flash_model()
    on = rows >= DEFAULT_MIN_ROWS
    assert packs_unpadded_rows(_args(rows), PLAIN, model) is on
    assert (unpadded_attn_default("sdpa", UNPINNED, _args(rows), PLAIN) is None) is on
    assert (unpadded_step_refusal(model, rows) is None) is on


def test_the_gate_default_is_five_rows_and_a_named_constant():
    assert DEFAULT_MIN_ROWS == 5 and unpadded_min_rows() == 5
    assert small_batch_refusal(4) is not None and small_batch_refusal(5) is None


def test_the_row_gate_has_an_env_override(monkeypatch):
    monkeypatch.setenv(MIN_ROWS_ENV, "8")
    assert unpadded_min_rows() == 8 and small_batch_refusal(7) is not None
    monkeypatch.setenv(MIN_ROWS_ENV, "2")
    assert small_batch_refusal(1) is not None and small_batch_refusal(2) is None
    monkeypatch.setenv(MIN_ROWS_ENV, "1")
    assert small_batch_refusal(1) is None, "1 turns the row gate off, the head's behaviour"
    for bad in ("0", "-3", "four", "2.5", ""):
        monkeypatch.setenv(MIN_ROWS_ENV, bad)
        with pytest.raises(ValueError, match=MIN_ROWS_ENV):
            unpadded_min_rows()
        with pytest.raises(ValueError, match=MIN_ROWS_ENV):
            packs_unpadded_rows(_args(8), PLAIN, _flash_model())


def test_the_override_moves_the_gate_in_a_running_trainer(monkeypatch):
    monkeypatch.setenv(MIN_ROWS_ENV, "3")
    trainer, taken = _gate_trainer(3)
    mask = _mask(3, 12)
    trainer._policy_token_logps(trainer.model, mask, mask, COMPLETION_WIDTH)
    assert taken == ["unpadded", "scored"]
    assert packs_unpadded_rows(_args(3), PLAIN, trainer.model)
    assert unpadded_attn_default("sdpa", UNPINNED, _args(3), PLAIN) is None


@pytest.mark.parametrize("rows", [8, 10, 16])
def test_the_judged_shapes_stay_on_the_unpadded_step(rows):
    """Per device batch 8 is the 4096x8 Glimmer row, the 6144x8 Qwen row and the 1024x8 Qwen point: the plan reads rows
    per rank, never a row or a point name."""
    model = _flash_model()
    assert unpadded_step_refusal(model, rows) is None
    assert packs_unpadded_rows(_args(rows), SimpleNamespace(is_pp_mode=False), model)
    assert unpadded_attn_default("sdpa", UNPINNED, _args(rows), PLAIN) is None
    trainer, taken = _gate_trainer(rows)
    mask = _mask(rows, 12)
    trainer._policy_token_logps(trainer.model, mask, mask, COMPLETION_WIDTH)
    assert taken == ["unpadded", "scored"]


def test_the_refusal_reasons_keep_their_order():
    flash = _flash_model()
    assert "attention backend" in unpadded_step_refusal(_model(torch.float32), 2), "the model reason comes first"
    assert "no pads" in unpadded_step_refusal(flash, 1)
    assert MIN_ROWS_ENV in unpadded_step_refusal(flash, 4)
    assert unpadded_step_refusal(flash, 5) is None


def test_a_small_batch_run_is_the_base_path_the_toggle_off_gives(monkeypatch):
    """Padded rows, the full-logits scorer (no chunked flag from the gate), the padded default attention."""
    model = _flash_model()
    for rows in (2, 4):
        small = (
            packs_unpadded_rows(_args(rows), PLAIN, model),
            unpadded_attn_default("sdpa", UNPINNED, _args(rows), PLAIN),
        )
        monkeypatch.setenv(UNPADDED_ENV, "0")
        off = (
            packs_unpadded_rows(_args(rows), PLAIN, model),
            unpadded_attn_default("sdpa", UNPINNED, _args(rows), PLAIN),
        )
        monkeypatch.setenv(UNPADDED_ENV, "1")
        assert small == off == (False, "sdpa")


def test_a_pinned_attention_and_a_padded_default_other_than_sdpa_are_left_alone():
    pinned = SimpleNamespace(attn_implementation="sdpa")
    for rows in (2, 8):
        assert unpadded_attn_default("sdpa", pinned, _args(rows), PLAIN) == "sdpa"
        assert unpadded_attn_default(None, UNPINNED, _args(rows), PLAIN) is None
        assert (
            unpadded_attn_default("sdpa", UNPINNED, _args(rows), SimpleNamespace(is_pp_mode=False, is_cp_mode=True))
            == "sdpa"
        )


def _plan_records(caplog, monkeypatch, rows, main=True):
    model = _flash_model()
    monkeypatch.setattr("halo.trainers.grpo.offline.unpadded_rows.is_global_main_process", lambda: main)
    with caplog.at_level(logging.INFO, logger="halo.trainers.grpo.offline.unpadded_rows"):
        log_unpadded_plan(_args(rows), PLAIN, model)
    return [r for r in caplog.records if r.name == "halo.trainers.grpo.offline.unpadded_rows"]


def test_a_base_path_plan_is_one_loud_line_on_the_main_process(monkeypatch, caplog):
    records = _plan_records(caplog, monkeypatch, 4)
    assert len(records) == 1 and records[0].levelno == logging.WARNING
    message = records[0].getMessage()
    assert "base path" in message and MIN_ROWS_ENV in message and "4 rows per rank" in message


def test_a_plan_stays_silent_off_the_main_process_and_when_the_toggle_is_off(monkeypatch, caplog):
    assert _plan_records(caplog, monkeypatch, 4, main=False) == []
    monkeypatch.setenv(UNPADDED_ENV, "0")
    assert _plan_records(caplog, monkeypatch, 4) == []


def test_an_unpadded_plan_is_one_info_line(monkeypatch, caplog):
    records = _plan_records(caplog, monkeypatch, 8)
    assert len(records) == 1 and records[0].levelno == logging.INFO and "unpadded step" in records[0].getMessage()


def test_the_trainer_logs_its_plan_once_at_construction():
    source = inspect.getsource(OfflineGRPOTrainer.__init__)
    assert source.count("log_unpadded_plan(") == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
