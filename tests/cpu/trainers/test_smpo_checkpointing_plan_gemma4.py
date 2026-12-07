#!/usr/bin/env python
"""``HALO_SMPO_CHECKPOINT_PLAN`` on Gemma 4: the largest micro-batch a sequential sampler builds from the tokenized
pairs, the measured step priced at it, and SMPO's padding-free loss and gradients on a tiny Gemma 4 bitwise the same
under every policy the plan can choose."""

from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset
from torch.utils.data import RandomSampler, SequentialSampler

from halo.callbacks.gradient_checkpointing_plan import StepMemoryProbe
from halo.data.collators.smpo import DataCollatorForSMPO
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.gradient_checkpointing_plan import (
    CHECKPOINTING_OFF,
    StepMemory,
    apply_checkpointing_policy,
    predict_peak,
    scale_step_memory,
)
from halo.models.segment_markers import segment_markers_for
from halo.trainers.preference import checkpointing_plan
from halo.trainers.preference.checkpointing_plan import CHECKPOINT_PLAN_ENV, epoch_batch_tokens
from tests.common.smpo_trainer import smpo_trainer
from tests.common.tiny_models import TINY_MOE_FAMILIES, TINY_MOE_VLM_FAMILIES, tiny_family_model
from tests.cpu.callbacks.test_gradient_checkpointing_plan import _LiveBytes, _reader

PAD = 0
LAYERS = 4
LAYER_TYPES = ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]
# Pair flat tokens 2 * prompt + chosen + rejected: 13, 15, 15, 13, 20.
PAIRS = [(3, 4, 3), (4, 3, 4), (5, 2, 3), (2, 5, 4), (6, 4, 4)]


def _split(pairs=PAIRS) -> Dataset:
    return Dataset.from_dict(
        {
            "prompt_input_ids": [[1] * p for p, _, _ in pairs],
            "chosen_input_ids": [[2] * c for _, c, _ in pairs],
            "rejected_input_ids": [[3] * r for _, _, r in pairs],
        }
    )


def _trainer(batch: int, *, sampler=SequentialSampler, accumulation: int = 1, presharded: bool = True, dp: int = 8):
    split = _split()
    return SimpleNamespace(
        args=SimpleNamespace(per_device_train_batch_size=batch, gradient_accumulation_steps=accumulation),
        train_dataset=split,
        _train_batch_size=batch,
        _dataset_presharded=presharded,
        parallelism_config=SimpleNamespace(data_parallel_size=dp),
        _get_train_sampler=lambda: sampler(split),
    )


@pytest.mark.parametrize("batch, expected", [(1, 20), (2, 28), (3, 43), (4, 56), (5, 76)])
def test_the_bound_is_the_largest_run_of_consecutive_pairs(batch, expected):
    """Batches of 2 hold 28, 28 and 20 tokens, where the two largest pairs would price 35."""
    assert epoch_batch_tokens(_trainer(batch), resumed=False) == expected


@pytest.mark.parametrize(
    "change",
    [
        {"resumed": True},
        {"sampler": RandomSampler},
        {"sampler": type("Ordered", (SequentialSampler,), {})},
        {"accumulation": 2},
        {"presharded": False},
    ],
    ids=["resume", "random sampler", "sampler subclass", "accumulation", "unsharded split across ranks"],
)
def test_batches_the_split_does_not_fix_have_no_bound(change):
    resumed = change.pop("resumed", False)
    assert epoch_batch_tokens(_trainer(2, **change), resumed=resumed) is None


def test_one_rank_unsharded_and_an_untokenized_split():
    assert epoch_batch_tokens(_trainer(2, presharded=False, dp=1), resumed=False) == 28
    trainer = _trainer(2)
    trainer.train_dataset = Dataset.from_dict({"prompt": ["a"], "chosen": ["b"], "rejected": ["c"]})
    assert epoch_batch_tokens(trainer, resumed=False) is None


def test_the_reading_grows_above_the_starting_allocation_in_proportion_to_the_tokens():
    step = StepMemory(
        peak=1_000,
        head_phase_peak=900,
        backward_peak=950,
        layer_recompute_bytes=40,
        layer_input_bytes=8,
        reserved_peak=1_500,
        non_torch_bytes=7,
    )
    scaled = scale_step_memory(step, static=400, tokens=100, token_bound=250)
    assert scaled == StepMemory(1_900, 1_650, 1_775, 100, 20, 2_850, 7)
    assert scale_step_memory(step, static=400, tokens=250, token_bound=250) == step
    assert scale_step_memory(step, static=400, tokens=300, token_bound=250) == step


def _gemma4_text(seed: int = 0):
    torch.manual_seed(seed)
    overrides = {"num_hidden_layers": LAYERS, "layer_types": LAYER_TYPES, "hidden_size": 64, "intermediate_size": 128}
    model = tiny_family_model(TINY_MOE_FAMILIES["gemma4_text"], overrides=overrides).train()
    model.set_experts_implementation("eager")
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    model.enable_input_require_grads()
    return model


def _lm_step(model, tracker, seq: int, before_optimizer=None) -> int:
    tracker.reset_peak()
    with tracker:
        ids = torch.randint(3, model.config.vocab_size, (1, seq), generator=torch.Generator().manual_seed(seq))
        model(input_ids=ids, labels=ids).loss.backward()
        if before_optimizer is not None:
            before_optimizer()
        model.zero_grad(set_to_none=True)
    return tracker.peak


def test_a_step_priced_at_the_bound_covers_the_larger_micro_batch_the_unscaled_one_misses():
    """Measured at 96 decoder tokens, priced at 160: the prediction covers what each relaxed policy then peaks at on a
    160-token micro-batch, where the reading of the measured step alone falls short."""
    tracker = _LiveBytes()
    model = _gemma4_text()
    _lm_step(model, tracker, 96)
    probe = StepMemoryProbe(model, _reader(tracker))
    _lm_step(model, tracker, 96, probe.mark_backward_end)
    assert probe._tokens == 96
    unscaled = probe.close()
    probe = StepMemoryProbe(model, _reader(tracker))
    _lm_step(model, tracker, 96, probe.mark_backward_end)
    priced = probe.close(token_bound=160)
    assert priced.layer_recompute_bytes > unscaled.layer_recompute_bytes
    for k in (CHECKPOINTING_OFF, 2):
        apply_checkpointing_policy(model, k)
        measured = _lm_step(model, tracker, 160)
        assert predict_peak(unscaled, LAYERS, k) < measured <= predict_peak(priced, LAYERS, k), k
    apply_checkpointing_policy(model, 1)


def _batch(vocab: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(5)

    def ids(low, high):
        return torch.randint(
            3, vocab, (int(torch.randint(low, high, (1,), generator=generator)),), generator=generator
        )

    rows = [
        {
            "prompt_input_ids": ids(4, 10).tolist(),
            "chosen_input_ids": ids(2, 7).tolist(),
            "rejected_input_ids": ids(2, 7).tolist(),
        }
        for _ in range(3)
    ]
    return DataCollatorForSMPO(pad_token_id=PAD).torch_call(rows)


def _smpo_grads(model, batch):
    model.zero_grad(set_to_none=True)
    trainer = smpo_trainer(pad_token_id=PAD, padding_free=True, **{"lower_clip_percentile": 0.1, "min_log_prob": -3.0})
    trainer._segment_markers = segment_markers_for(model.config)
    stats = trainer.concatenated_forward(model, dict(batch))
    loss = stats["chosen_logps"].sum() - stats["rejected_logps"].sum() + stats["chosen_sft_loss"]
    (loss + stats["rejected_sft_loss"]).backward()
    return loss.detach(), {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}


def test_every_policy_gives_the_fully_checkpointed_smpo_loss_and_gradients_bitwise():
    """The conditional-generation class the row loads, its padding-free SMPO forward: a policy moves which layers
    recompute, never a number."""
    torch.manual_seed(0)
    overrides = {"num_hidden_layers": LAYERS, "layer_types": LAYER_TYPES, "initializer_range": 0.2}
    model = tiny_family_model(TINY_MOE_VLM_FAMILIES["gemma4"], overrides=overrides).train()
    model.set_experts_implementation("eager")
    model.config._attn_implementation = "sdpa"
    model.config.get_text_config()._attn_implementation = "sdpa"
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    model.enable_input_require_grads()
    batch = _batch(model.config.get_text_config().vocab_size)
    assert apply_checkpointing_policy(model, 1) == LAYERS
    loss_full, grads_full = _smpo_grads(model, batch)
    assert len(grads_full) > 10
    for k in (CHECKPOINTING_OFF, 2, 3):
        apply_checkpointing_policy(model, k)
        loss, grads = _smpo_grads(model, batch)
        assert torch.equal(loss, loss_full), k
        assert grads.keys() == grads_full.keys() and all(torch.equal(grads[n], grads_full[n]) for n in grads), k


def test_the_switch_adds_the_plan_priced_at_the_world_bound(monkeypatch):
    built = []
    monkeypatch.setattr(
        checkpointing_plan,
        "build_gradient_checkpointing_plan_callback",
        lambda config, *_a, **kw: built.append((config.gradient_checkpointing, kw)) or "plan",
    )
    trainer = _trainer(2)
    trainer.args.padding_free = True
    added = []
    trainer.add_callback = added.append
    context = SimpleNamespace(resume_checkpoint=None, parallelism_config=None, trainer_cls=None)
    config = SimpleNamespace(gradient_checkpointing=False)

    monkeypatch.delenv(CHECKPOINT_PLAN_ENV, raising=False)
    checkpointing_plan.add_smpo_checkpointing_plan(trainer, config, None, context, gradient_checkpointing=True)
    assert added == [] and built == []

    monkeypatch.setenv(CHECKPOINT_PLAN_ENV, "1")
    trainer.args.padding_free = False
    checkpointing_plan.add_smpo_checkpointing_plan(trainer, config, None, context, gradient_checkpointing=True)
    assert added == []

    trainer.args.padding_free = True
    checkpointing_plan.add_smpo_checkpointing_plan(trainer, config, None, context, gradient_checkpointing=True)
    assert added == ["plan"] and built[0][0] is True and config.gradient_checkpointing is False
    assert built[0][1] == {"packed_rows": False, "multimodal_rows": False, "token_bound": 28}

    context.resume_checkpoint = "checkpoint-10"
    checkpointing_plan.add_smpo_checkpointing_plan(trainer, config, None, context, gradient_checkpointing=True)
    assert added == ["plan"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
