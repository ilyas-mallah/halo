#!/usr/bin/env python
"""A multi-row step of a looped decoder, split into token-bounded micro-batches, is the unsplit step: one loss over the
step's token count, the same gradient to float summation order, and the call plan prices the micro-batch it runs."""

import dataclasses
import logging

import pytest
import torch
from datasets import Dataset
from transformers import Qwen3Config, Qwen3ForCausalLM
from trl import SFTConfig

from halo.callbacks.gradient_checkpointing_plan import (
    GradientCheckpointingPlanCallback,
    StepMemoryProbe,
    build_plan_context,
    build_plan_fingerprint,
    micro_batch_refusals,
    micro_batch_rows,
    planned_micro_batch_rows,
)
from halo.env import (
    DEFAULT_MICRO_BATCH_MIN_ROW_TOKENS,
    DEFAULT_MICRO_BATCH_ROWS,
    micro_batch_min_row_tokens,
    micro_batch_split_rows,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.gradient_checkpointing_plan import DENSE_BUDGET_FRACTION, candidate_call_policies, predict_call_peak
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.loop.micro_batches import UnsplittableBatchError, split_batch_rows
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.inkling2 import excite_messages
from tests.common.live_bytes import LiveBytes, memory_reader
from tests.common.offline_grpo import OFFLINE_VOCAB, make_offline_tokenizer
from tests.common.parallelism import make_parallelism_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

ROWS_ENV = "HALO_MICRO_BATCH_ROWS"
MIN_ROW_ENV = "HALO_MICRO_BATCH_MIN_ROW_TOKENS"
SEQ = 16
# Documents per row: unequal lengths, a row that ends in padding, and a row that is all padding. The looped family's
# batched and one-row attention paths differ in loss by about 1e-3 on a row of several documents, so its rows hold one.
DOCUMENTS = {"qwen3": [[6, 10], [16], [3, 3, 4, 2], [9], []], "loop": [[10], [16], [7], [9], []]}
ROWS = len(DOCUMENTS["qwen3"])
PROMPT = 2  # leading tokens of each document that carry no loss
CALLS = 16
GRAD_TOLERANCE = 1e-4
LOOP = "inkling2_loop"


def _split_env(monkeypatch, rows, min_row_tokens: int = SEQ) -> None:
    """Rows a micro-batch holds and the shortest row that splits; the tiny rows are SEQ tokens long."""
    monkeypatch.setenv(ROWS_ENV, str(rows))
    monkeypatch.setenv(MIN_ROW_ENV, str(min_row_tokens))


def _model(family: str):
    torch.manual_seed(0)
    if family == "qwen3":
        return Qwen3ForCausalLM(
            Qwen3Config(
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                vocab_size=len(OFFLINE_VOCAB),
                pad_token_id=0,
                eos_token_id=1,
            )
        )
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    excite_messages(model)
    return model


def _batch(owner, seed: int = 1) -> dict[str, torch.Tensor]:
    """Packed rows as the collator builds them: positions restart at each document, the prompt and the padding carry no
    loss, and the last row is padding alone."""
    config = owner.model.config if hasattr(owner, "model") else owner
    vocab = config.get_text_config().vocab_size
    documents = DOCUMENTS["loop" if "inkling" in config.model_type else "qwen3"]
    generator = torch.Generator().manual_seed(seed)
    input_ids = torch.randint(3, vocab, (ROWS, SEQ), generator=generator)
    labels, position_ids = input_ids.clone(), torch.zeros(ROWS, SEQ, dtype=torch.long)
    attention_mask = torch.ones(ROWS, SEQ, dtype=torch.long)
    for row, lengths in enumerate(documents):
        start = 0
        for length in lengths:
            position_ids[row, start : start + length] = torch.arange(length)
            labels[row, start : start + PROMPT] = LABEL_IGNORE_INDEX
            start += length
        labels[row, start:] = LABEL_IGNORE_INDEX
        input_ids[row, start:] = 0
        if start:
            attention_mask[row, start:] = 0
    return {"input_ids": input_ids, "labels": labels, "position_ids": position_ids, "attention_mask": attention_mask}


def _count(batch: dict[str, torch.Tensor]) -> torch.Tensor:
    return (batch["labels"][:, 1:] != LABEL_IGNORE_INDEX).sum()


def _trainer(
    tmp_path, family: str = LOOP, *, batch_rows: int = ROWS, plan: dict | None = None, mean_loss=None, **config
):
    """A trainer on the tiny ``family``; the looped one carries the call plan callback, built from ``plan``'s keywords
    over a roomy device. ``mean_loss`` (a monkeypatch) makes the model's loss a token mean."""
    model = _model(family)
    if mean_loss is not None:
        # As the release's composite class: its forward takes no ``num_items_in_batch``, so its loss is a token mean.
        mean_loss.setattr(type(model), "accepts_loss_kwargs", False, raising=False)
    args = SFTConfig(
        output_dir=str(tmp_path),
        use_cpu=True,
        bf16=False,
        max_length=SEQ,
        per_device_train_batch_size=batch_rows,
        gradient_checkpointing=False,
        use_liger_kernel=False,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        save_strategy="no",
        report_to="none",
        **config,
    )
    parallelism = make_parallelism_config(world_size=1, gpus_per_node=1)
    callbacks = []
    if family == LOOP:
        context = build_plan_context(
            args, model, parallelism, DistributedSFTTrainer, packed_rows=False, multimodal_rows=False
        )
        assert context.num_calls == CALLS
        callbacks.append(GradientCheckpointingPlanCallback(context, **{"total_device_bytes": 2**40, **(plan or {})}))
    return DistributedSFTTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_dict({"input_ids": [list(range(3, 3 + SEQ))] * 2}),
        processing_class=make_offline_tokenizer(),
        parallelism_config=parallelism,
        callbacks=callbacks,
    )


@pytest.fixture
def inner_calls(monkeypatch):
    """The batches the trainer base's ``training_step`` receives, in order."""
    mro = DistributedSFTTrainer.__mro__
    owner = next(cls for cls in mro[mro.index(DistributedTrainerMixin) + 1 :] if "training_step" in vars(cls))
    original, seen = owner.training_step, []

    def spy(self, model, inputs, num_items_in_batch=None):
        seen.append(inputs)
        return original(self, model, inputs, num_items_in_batch)

    monkeypatch.setattr(owner, "training_step", spy)
    return seen


def _step(trainer, batch, *, counted: bool = True) -> tuple[float, dict[str, torch.Tensor]]:
    trainer.model.zero_grad(set_to_none=True)
    trainer.current_gradient_accumulation_steps = 1
    loss = trainer.training_step(trainer.model, dict(batch), _count(batch) if counted else None)
    grads = {name: p.grad.clone() for name, p in trainer.model.named_parameters() if p.grad is not None}
    assert grads
    return float(loss), grads


def _worst_relative_gap(grads: dict, reference: dict) -> float:
    return max(
        ((grads[name] - reference[name]).abs().max() / reference[name].abs().max().clamp_min(1e-30)).item()
        for name in reference
    )


@pytest.mark.parametrize("family", ["qwen3", LOOP])
@pytest.mark.parametrize("micro_rows", [1, 2, 3, 4])
@pytest.mark.parametrize("loss_kind", ["token sum", "token mean"])
def test_split_step_is_the_unsplit_step_with_unequal_documents_padding_and_an_all_padding_row(
    tmp_path, monkeypatch, inner_calls, family, micro_rows, loss_kind
):
    """Five rows over 1, 2, 3 and 4 rows a micro-batch: [1x5], [2,2,1], [3,2] and [4,1]. The looped family takes its
    rows from the call plan's context; the dense one, which has no call plan, is handed them. Under a token mean the
    model takes no count, so each slice's mean is weighed by its share of the supervised tokens and the all padding
    row's slice does not run."""
    mean = loss_kind == "token mean"
    _split_env(monkeypatch, 0)
    whole = _trainer(tmp_path / "whole", family, mean_loss=monkeypatch if mean else None)
    batch = _batch(whole)
    loss, grads = _step(whole, batch, counted=not mean)
    assert len(inner_calls) == 1

    _split_env(monkeypatch, micro_rows)
    split = _trainer(tmp_path / "split", family, mean_loss=monkeypatch if mean else None)
    assert split.model_accepts_loss_kwargs != mean
    if family == LOOP:
        assert split._micro_batch_rows == micro_rows
    else:
        split._micro_batch_rows = micro_rows
    inner_calls.clear()
    split_loss, split_grads = _step(split, batch, counted=not mean)

    starts = range(0, ROWS, micro_rows)
    expected = [min(micro_rows, ROWS - start) for start in starts]
    if mean:
        supervised = (batch["labels"][:, 1:] != LABEL_IGNORE_INDEX).sum(dim=1).tolist()
        expected = [
            size for start, size in zip(starts, expected, strict=True) if sum(supervised[start : start + size])
        ]
    assert [part["input_ids"].shape[0] for part in inner_calls] == expected
    assert split_loss == pytest.approx(loss, rel=1e-5)
    assert _worst_relative_gap(split_grads, grads) < GRAD_TOLERANCE


@pytest.mark.parametrize("family", ["qwen3", LOOP])
@pytest.mark.parametrize("loss_kind", ["token sum", "token mean"])
def test_an_unweighted_sum_of_micro_batch_losses_would_move_the_loss_far_past_the_tolerance(
    tmp_path, monkeypatch, family, loss_kind
):
    """The split holds only because every slice is weighed by the step's token count: a slice's own mean, or its sum
    over its own count, moves the loss by far more than the tolerance above."""
    mean = loss_kind == "token mean"
    _split_env(monkeypatch, 0)
    trainer = _trainer(tmp_path, family, mean_loss=monkeypatch if mean else None)
    batch = _batch(trainer)
    loss, _ = _step(trainer, batch, counted=not mean)
    parts = [{name: value[start:stop] for name, value in batch.items()} for start, stop in ((0, 2), (2, ROWS))]
    own = [float(trainer.training_step(trainer.model, dict(part), _count(part))) for part in parts]
    assert abs((sum(own) if mean else sum(own) / len(own)) - loss) > 1e-3 * abs(loss)


@pytest.mark.parametrize(
    "batch_rows, split_rows, min_row_tokens",
    [(1, 1, SEQ), (ROWS, ROWS, SEQ), (ROWS, 1, SEQ + 1), (ROWS, 0, SEQ)],
    ids=["one row batch", "slices as wide as the batch", "rows below the minimum", "off"],
)
def test_a_step_that_needs_no_split_reaches_the_base_step_as_the_same_object(
    tmp_path, monkeypatch, inner_calls, batch_rows, split_rows, min_row_tokens
):
    """Batch 1, a slice as wide as the batch and rows too short to split run the base step as they did before."""
    _split_env(monkeypatch, split_rows, min_row_tokens)
    trainer = _trainer(tmp_path, batch_rows=batch_rows)
    batch = {name: value[:batch_rows] for name, value in _batch(trainer).items()}
    monkeypatch.setattr(
        "halo.trainers.distributed_trainer.split_batch_rows",
        lambda *args, **kwargs: pytest.fail("a step that needs no split was sliced"),
    )
    trainer.training_step(trainer.model, batch, _count(batch))
    assert len(inner_calls) == 1 and inner_calls[0] is batch
    assert trainer._micro_batch_rows == 0 and trainer._micro_batch_off is None


def test_a_dense_run_without_a_call_plan_never_splits(tmp_path, monkeypatch, inner_calls):
    _split_env(monkeypatch, 1)
    trainer = _trainer(tmp_path, "qwen3")
    batch = _batch(_model("qwen3").config)
    trainer.training_step(trainer.model, batch, _count(batch))
    assert trainer._micro_batch_rows == 0 and len(inner_calls) == 1 and inner_calls[0] is batch


@pytest.mark.parametrize("setting", ["0", "off", "False", "no", "abc", "-5", "1k", "true"])
def test_the_off_switch_and_a_malformed_row_count_split_nothing(tmp_path, monkeypatch, inner_calls, caplog, setting):
    _split_env(monkeypatch, setting)
    with caplog.at_level(logging.WARNING, logger="halo.env"):
        assert micro_batch_split_rows() == 0
    assert ("Ignoring invalid" in caplog.text) == (setting in {"abc", "-5", "1k", "true"})
    trainer = _trainer(tmp_path)
    batch = _batch(trainer)
    trainer.training_step(trainer.model, batch, _count(batch))
    assert trainer._micro_batch_rows == 0 and len(inner_calls) == 1 and inner_calls[0] is batch


def test_unset_knobs_are_the_defaults_and_set_ones_are_read(monkeypatch):
    monkeypatch.delenv(ROWS_ENV, raising=False)
    monkeypatch.delenv(MIN_ROW_ENV, raising=False)
    assert micro_batch_split_rows() == DEFAULT_MICRO_BATCH_ROWS == 1
    assert micro_batch_min_row_tokens() == DEFAULT_MICRO_BATCH_MIN_ROW_TOKENS == 4096
    monkeypatch.setenv(ROWS_ENV, " 2 ")
    monkeypatch.setenv(MIN_ROW_ENV, " 2048 ")
    assert micro_batch_split_rows() == 2 and micro_batch_min_row_tokens() == 2048
    monkeypatch.setenv(ROWS_ENV, "")
    monkeypatch.setenv(MIN_ROW_ENV, "x")
    assert micro_batch_split_rows() == 1 and micro_batch_min_row_tokens() == 4096


@pytest.mark.parametrize(
    "batch_rows, row_tokens, split_rows, min_row_tokens, expected",
    [
        (16, 1024, 1, 4096, 16),  # 1024x16 stays whole
        (8, 2048, 1, 4096, 8),  # 2048x8 stays whole
        (5, 4096, 1, 4096, 1),  # 4096x5 in five micro-batches
        (2, 8192, 1, 4096, 1),  # 8192x2 in two
        (5, 4096, 2, 4096, 2),
        (5, 4096, 9, 4096, 5),  # a slice as wide as the batch
        (1, 16384, 1, 4096, 1),  # batch 1
        (5, 4095, 1, 4096, 5),  # one token under the minimum
        (5, 4096, 0, 4096, 5),  # off
    ],
)
def test_rows_of_a_micro_batch_are_the_split_rows_from_the_minimum_row_length_on(
    batch_rows, row_tokens, split_rows, min_row_tokens, expected
):
    assert micro_batch_rows(batch_rows, row_tokens, split_rows, min_row_tokens) == expected


def test_slices_are_consecutive_row_views_and_the_last_takes_the_rest():
    batch = _batch(_model("qwen3").config)
    parts = split_batch_rows(batch, 2)
    assert [part["input_ids"].shape[0] for part in parts] == [2, 2, 1]
    for name, value in batch.items():
        assert torch.equal(torch.cat([part[name] for part in parts]), value)
        assert parts[1][name].untyped_storage().data_ptr() == value.untyped_storage().data_ptr()
    assert all(part is not batch for part in parts)


@pytest.mark.parametrize(
    "extra", [{"scalar": torch.tensor(1.0)}, {"other_rows": torch.zeros(3, 4)}, {"note": "text"}, {"ids": [1, 2, 3]}]
)
def test_an_entry_that_does_not_slice_by_row_is_refused(extra):
    with pytest.raises(UnsplittableBatchError, match=next(iter(extra))):
        split_batch_rows({**_batch(_model("qwen3").config), **extra}, 2)


def test_a_step_that_cannot_split_runs_whole_and_turns_the_split_off_for_the_run(
    tmp_path, monkeypatch, inner_calls, caplog
):
    _split_env(monkeypatch, 1)
    trainer = _trainer(tmp_path)
    batch = _batch(trainer)

    def refuse(inputs, rows):
        raise UnsplittableBatchError("'other_rows' does not slice by the batch's rows")

    monkeypatch.setattr("halo.trainers.distributed_trainer.split_batch_rows", refuse)
    with caplog.at_level(logging.WARNING, logger="halo.trainers.distributed_trainer"):
        trainer.training_step(trainer.model, dict(batch), _count(batch))
        trainer.training_step(trainer.model, dict(batch), _count(batch))
    assert [call["input_ids"].shape[0] for call in inner_calls] == [ROWS, ROWS]
    assert caplog.text.count("Micro-batch split off for the run") == 1 and "other_rows" in caplog.text


def test_a_step_with_no_supervised_token_runs_whole_and_says_so(tmp_path, monkeypatch, inner_calls, caplog):
    _split_env(monkeypatch, 1)
    trainer = _trainer(tmp_path, mean_loss=monkeypatch)
    batch = _batch(trainer)
    batch["labels"] = torch.full_like(batch["labels"], LABEL_IGNORE_INDEX)
    trainer.current_gradient_accumulation_steps = 1
    with caplog.at_level(logging.WARNING, logger="halo.trainers.distributed_trainer"):
        trainer.training_step(trainer.model, batch, None)
    assert len(inner_calls) == 1 and "no supervised token" in caplog.text


def test_a_step_without_a_token_count_splits_under_the_mean_the_model_takes(tmp_path, monkeypatch, inner_calls):
    """A model that takes the count and is handed none computes a token mean too, which the slices weigh the same."""
    _split_env(monkeypatch, 0)
    whole = _trainer(tmp_path / "whole")
    batch = _batch(whole)
    loss, grads = _step(whole, batch, counted=False)
    _split_env(monkeypatch, 2)
    split = _trainer(tmp_path / "split")
    inner_calls.clear()
    split_loss, split_grads = _step(split, batch, counted=False)
    assert len(inner_calls) == 2  # the all padding row's slice does not run
    assert split_loss == pytest.approx(loss, rel=1e-5) and _worst_relative_gap(split_grads, grads) < GRAD_TOLERANCE


@pytest.mark.parametrize(
    "config, word",
    [
        ({"gradient_accumulation_steps": 2}, "gradient_accumulation_steps"),
        ({"label_smoothing_factor": 0.1}, "token sum"),
    ],
)
def test_a_run_the_split_cannot_serve_logs_why_and_runs_whole(
    tmp_path, monkeypatch, inner_calls, caplog, config, word
):
    _split_env(monkeypatch, 1)
    with caplog.at_level(logging.WARNING, logger="halo.trainers.distributed_trainer"):
        trainer = _trainer(tmp_path, **config)
    assert word in caplog.text and trainer._micro_batch_rows == 0
    batch = _batch(trainer)
    trainer.training_step(trainer.model, batch, _count(batch))
    assert len(inner_calls) == 1 and inner_calls[0] is batch


class _PlainTrainer:
    SYNCS_TO_EXTERNAL_GENERATOR = False
    SPLITS_BATCH_ROWS = False


class _SplittingTrainer:
    SYNCS_TO_EXTERNAL_GENERATOR = False
    SPLITS_BATCH_ROWS = True


def _config(rows=16, length=1024, **fields):
    return SFTConfig(
        output_dir="out", use_cpu=True, bf16=False, per_device_train_batch_size=rows, max_length=length, **fields
    )


def test_the_planned_rows_follow_the_knobs_and_the_refusals(monkeypatch):
    plain = make_parallelism_config(world_size=1, gpus_per_node=1)
    monkeypatch.delenv(ROWS_ENV, raising=False)
    monkeypatch.delenv(MIN_ROW_ENV, raising=False)
    assert micro_batch_refusals(_config(), plain, _SplittingTrainer) == []
    assert planned_micro_batch_rows(_config(), plain, _SplittingTrainer) == 16
    assert planned_micro_batch_rows(_config(rows=8, length=2048), plain, _SplittingTrainer) == 8
    assert planned_micro_batch_rows(_config(rows=5, length=4096), plain, _SplittingTrainer) == 1
    assert planned_micro_batch_rows(_config(rows=2, length=8192), plain, _SplittingTrainer) == 1
    assert planned_micro_batch_rows(_config(rows=1, length=16384), plain, _SplittingTrainer) == 1
    monkeypatch.setenv(ROWS_ENV, "2")
    assert planned_micro_batch_rows(_config(rows=5, length=4096), plain, _SplittingTrainer) == 2
    monkeypatch.setenv(MIN_ROW_ENV, "8192")
    assert planned_micro_batch_rows(_config(rows=5, length=4096), plain, _SplittingTrainer) == 5
    monkeypatch.setenv(MIN_ROW_ENV, "1024")
    assert planned_micro_batch_rows(_config(), plain, _SplittingTrainer) == 2
    monkeypatch.setenv(ROWS_ENV, "off")
    assert planned_micro_batch_rows(_config(rows=5, length=4096), plain, _SplittingTrainer) == 5
    monkeypatch.delenv(ROWS_ENV)
    monkeypatch.delenv(MIN_ROW_ENV)
    expert_parallel = make_parallelism_config(world_size=2, gpus_per_node=2, ep_size=2)
    refused = {
        "does not normalize": (_config(rows=5, length=4096), plain, _PlainTrainer),
        "gradient_accumulation_steps": (
            _config(rows=5, length=4096, gradient_accumulation_steps=2),
            plain,
            _SplittingTrainer,
        ),
        "parallel axis": (_config(rows=5, length=4096), expert_parallel, _SplittingTrainer),
    }
    for word, args in refused.items():
        reasons = micro_batch_refusals(*args)
        assert any(word in reason for reason in reasons), (word, reasons)
        assert planned_micro_batch_rows(*args) == args[0].per_device_train_batch_size


def test_a_record_made_for_another_split_floors_nothing(monkeypatch):
    model = _model(LOOP)
    parallelism = make_parallelism_config(world_size=1, gpus_per_node=1)

    def fingerprint(rows: str) -> dict:
        _split_env(monkeypatch, rows)
        args = _config(rows=ROWS, length=SEQ)
        context = build_plan_context(
            args, model, parallelism, _SplittingTrainer, packed_rows=False, multimodal_rows=False
        )
        return build_plan_fingerprint(
            args,
            model,
            parallelism,
            num_layers=context.num_layers,
            total_device_bytes=2**30,
            max_step_tokens=context.max_step_tokens,
        )

    assert fingerprint("0")["max_step_tokens"] == ROWS * SEQ
    assert fingerprint("2")["max_step_tokens"] == 2 * SEQ
    assert fingerprint("0") != fingerprint("2")


def _drive(trainer, tracker, batch, steps=3) -> GradientCheckpointingPlanCallback:
    """Steps in the Trainer's order: callback hooks around the trainer's own step and an optimizer step."""
    callback = next(
        cb for cb in trainer.callback_handler.callbacks if isinstance(cb, GradientCheckpointingPlanCallback)
    )
    optimizer = torch.optim.AdamW(trainer.model.parameters(), lr=1e-4, foreach=True)
    state = dataclasses.make_dataclass("State", [("global_step", int, 0)])()
    with tracker:
        for _ in range(steps):
            callback.on_step_begin(trainer.args, state, None, model=trainer.model)
            tracker.reset_peak()
            trainer.training_step(trainer.model, dict(batch), _count(batch))
            callback.on_pre_optimizer_step(trainer.args, state, None)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            state.global_step += 1
            callback.on_step_end(trainer.args, state, None, model=trainer.model)
    return callback


def _looped_trainer(tmp_path, tracker, total_device_bytes: int):
    trainer = _trainer(tmp_path, plan={"total_device_bytes": total_device_bytes, "reader": memory_reader(tracker)})
    enable_scoped_gradient_checkpointing(trainer.model, gradient_checkpointing_kwargs={"use_reentrant": True})
    trainer.model.enable_input_require_grads()
    return trainer


def _unchecked_calls(tmp_path, monkeypatch, split_rows: int, total_device_bytes: int) -> int:
    _split_env(monkeypatch, split_rows)
    tracker = LiveBytes()
    trainer = _looped_trainer(tmp_path / f"rows{split_rows}", tracker, total_device_bytes)
    return _drive(trainer, tracker, _batch(trainer)).plan.unchecked_calls


def test_the_call_plan_prices_the_micro_batch_the_split_runs_and_leaves_more_calls_unchecked(tmp_path, monkeypatch):
    """The plan context bounds a micro-batch at the split's rows, so the measured micro-batch is not short of it and a
    plan is made (a context at the whole batch's tokens would keep every call checkpointed). A device budget between
    the whole batch's fully checkpointed and unchecked peaks then fits more calls in a one-row micro-batch."""
    _split_env(monkeypatch, 0)
    tracker = LiveBytes()
    trainer = _looped_trainer(tmp_path / "reading", tracker, 2**40)
    batch = _batch(trainer)
    optimizer = torch.optim.AdamW(trainer.model.parameters(), lr=1e-4, foreach=True)
    with tracker:
        for step in range(2):
            probe = StepMemoryProbe(trainer.model, memory_reader(tracker), CALLS) if step else None
            tracker.reset_peak()
            trainer.training_step(trainer.model, dict(batch), _count(batch))
            if probe is not None:
                probe.mark_backward_end()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    reading = probe.close()
    assert reading.step_tokens == ROWS * SEQ
    half = (predict_call_peak(reading, 0) + predict_call_peak(reading, CALLS)) // 2
    total_device_bytes = int(half / DENSE_BUDGET_FRACTION)

    whole = _unchecked_calls(tmp_path, monkeypatch, 0, total_device_bytes)
    split = _unchecked_calls(tmp_path, monkeypatch, 1, total_device_bytes)
    ladder = candidate_call_policies(CALLS)
    assert whole in ladder and split in ladder
    assert split > whole


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
