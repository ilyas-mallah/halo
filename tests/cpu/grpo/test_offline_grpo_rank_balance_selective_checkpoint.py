#!/usr/bin/env python
"""Offline GRPO's rank balance and its selective checkpoint on one step. The checkpoint is chosen in
``_get_num_items_in_batch``, before the micro-batch's rows are dealt in ``compute_loss``, so the choice counts the
tokens the deal will give each rank (the budget's ``rank_max`` reads the widest rank after the deal, and a stock step's
allocator reading is filed under the tokens it ran), and the four arms of a GPU run come from the three switches."""

import os
from types import SimpleNamespace

import pytest
import torch
from transformers import MuseGlimmerConfig

import halo.trainers.grpo.offline.rank_balance as rank_balance_module
from halo.trainers.grpo.offline import liger_default
from halo.trainers.grpo.offline.liger_default import LIGER_DEFAULT_ENV, ROLE_ENVS, apply_offline_grpo_liger_default
from halo.trainers.grpo.offline.rank_balance import RANK_BALANCE_ENV
from halo.trainers.grpo.offline.selective_checkpoint_budget import (
    MAX_TOKENS_ENV,
    SELECTIVE_ENV,
    selective_checkpoint_budget,
)
from halo.trainers.grpo.offline.unpadded_rows import MIN_SHARE_ENV, UNPADDED_ENV
from tests.common.gloo import run_gloo_ranks
from tests.cpu.grpo.test_offline_grpo_selective_checkpoint_budget import _budget
from tests.cpu.grpo.test_offline_grpo_selective_checkpoint_liger_roles import _tiny
from tests.cpu.grpo.test_offline_rank_balance import _collate, _features, _gathered, _tokens, _trainer
from tests.cpu.grpo.test_offline_rank_balance import _model as _llama


def _micro_batches(rank: int, nprocs: int) -> list[dict]:
    """Two micro-batches of one optimizer step (gradient accumulation), each as the sampler hands them."""
    return [_collate(_features(rank, nprocs, seed=seed)) for seed in (5, 17)]


def _choice_worker(rank: int, nprocs: int) -> None:
    os.environ[UNPADDED_ENV] = "1"
    os.environ[MIN_SHARE_ENV] = "0.1"
    batches = _micro_batches(rank, nprocs)

    os.environ[RANK_BALANCE_ENV] = "1"
    trainer = _trainer(_llama(torch.float32), "dapo", rank, nprocs)
    dealt = [trainer._rank_balanced(batch) for batch in batches]
    dealt_tokens = [_tokens(batch) for batch in dealt]
    sampler_tokens = [_tokens(batch) for batch in batches]
    widest_dealt = max(max(_gathered(tokens)) for tokens in dealt_tokens)
    widest_sampler = max(max(_gathered(tokens)) for tokens in sampler_tokens)
    assert widest_dealt < widest_sampler, "the deal must lower the widest rank for the test to mean anything"

    # A bound that holds the dealt step and not the sampler's: with the deal counted the step is selective on every rank.
    trainer = _trainer(_llama(torch.float32), "dapo", rank, nprocs)
    trainer._selective_checkpoint = _budget(max_tokens=widest_dealt)
    trainer._choose_checkpoint_policy(batches)
    assert trainer._selective_checkpoint.selective, "the budget read the sampler's widest rank, not the dealt one"
    # This rank's count, the one a stock step's reading is filed under, is the tokens its rows hold in the step.
    assert trainer._selective_checkpoint._local_tokens == max(dealt_tokens)
    assert trainer._rank_balance_steps == 0, "the choice is no deal: the step counter belongs to compute_loss"
    assert trainer._rank_balance_values is None

    # The same bound with the off switch: the sampler's widest rank does not fit, the whole world takes the stock one.
    os.environ[RANK_BALANCE_ENV] = "0"
    trainer = _trainer(_llama(torch.float32), "dapo", rank, nprocs)
    trainer._selective_checkpoint = _budget(max_tokens=widest_dealt)
    trainer._choose_checkpoint_policy(batches)
    assert not trainer._selective_checkpoint.selective
    assert trainer._selective_checkpoint._local_tokens == max(sampler_tokens)

    # A bound under the dealt widest rank refuses the step with the deal counted too.
    os.environ[RANK_BALANCE_ENV] = "1"
    trainer = _trainer(_llama(torch.float32), "dapo", rank, nprocs)
    trainer._selective_checkpoint = _budget(max_tokens=widest_dealt - 1)
    trainer._choose_checkpoint_policy(batches)
    assert not trainer._selective_checkpoint.selective


def test_the_checkpoint_choice_counts_the_rows_the_deal_gives_each_rank():
    run_gloo_ranks(_choice_worker, 4, 4)


def _agreement_worker(rank: int, nprocs: int) -> None:
    """The count the choice made is the tokens ``compute_loss``'s deal then gives the rank, micro-batch by micro-batch,
    so the heaviest layer input the step sees is the one the budget priced."""
    os.environ[UNPADDED_ENV] = "1"
    os.environ[MIN_SHARE_ENV] = "0.1"
    os.environ[RANK_BALANCE_ENV] = "1"
    chooser = _trainer(_llama(torch.float32), "dapo", rank, nprocs)
    chooser.model.eval()  # a checkpoint loaded for training is in eval mode when the first step's choice is made
    runner = _trainer(_llama(torch.float32), "dapo", rank, nprocs)
    for batch in _micro_batches(rank, nprocs):
        assert chooser._dealt_backbone_tokens(batch) == _tokens(runner._rank_balanced(batch))
    # A micro-batch the deal would leave under the unpadded share is kept by both: the choice has no count of its own.
    os.environ[MIN_SHARE_ENV] = "0.999"
    chooser = _trainer(_llama(torch.float32), "dapo", rank, nprocs)
    batch = _micro_batches(rank, nprocs)[0]
    assert chooser._dealt_backbone_tokens(batch) is None


def test_the_count_of_the_choice_is_what_the_deal_then_gives_the_rank():
    run_gloo_ranks(_agreement_worker, 4, 4)


def test_a_step_the_deal_does_not_touch_keeps_the_sampler_count(monkeypatch):
    """Off switch, evaluation, one rank, a batch carrying a tensor the deal does not move: no collective, no count."""
    monkeypatch.setenv(UNPADDED_ENV, "1")
    monkeypatch.setenv(RANK_BALANCE_ENV, "1")
    batch = _collate(_features(0, 2))
    seen = []
    monkeypatch.setattr(rank_balance_module, "plan_deal", lambda *a, **k: seen.append(1))

    monkeypatch.setattr(rank_balance_module, "get_global_world_size", lambda: 1)
    trainer = _trainer(_llama(torch.float32), "dapo", 0, 1)
    assert trainer._dealt_backbone_tokens(batch) is None

    monkeypatch.setattr(rank_balance_module, "get_global_world_size", lambda: 8)
    trainer = _trainer(_llama(torch.float32), "dapo", 0, 8)
    trainer.model.eval()
    assert trainer._rank_balance_share(batch) is None, "an evaluation micro-batch keeps the sampler's rows"
    assert trainer._rank_balance_share(batch, train_loop=True) is not None, (
        "a model loaded for training is in eval mode until its first training step, and the choice is made before it"
    )
    trainer = _trainer(_llama(torch.float32), "dapo", 0, 8)
    assert trainer._dealt_backbone_tokens(batch | {"extra": torch.zeros(batch["advantage"].size(0))}) is None
    monkeypatch.setenv(RANK_BALANCE_ENV, "0")
    trainer = _trainer(_llama(torch.float32), "dapo", 0, 8)
    assert trainer._dealt_backbone_tokens(batch) is None
    assert not seen, "no plan, so no all-gather, was made"

    trainer = _trainer(_llama(torch.float32), "dapo", 0, 8)
    trainer._selective_checkpoint = SimpleNamespace(choose=lambda tokens: seen.append(("choose", tokens)))
    trainer._choose_checkpoint_policy([batch])
    assert seen == [("choose", trainer._backbone_tokens(batch))]


@pytest.mark.parametrize(
    "arm, env, liger_on, selective_on, balance_on",
    [
        ("A stock", {SELECTIVE_ENV: "0", LIGER_DEFAULT_ENV: "0", RANK_BALANCE_ENV: "0"}, False, False, False),
        ("B selective only", {LIGER_DEFAULT_ENV: "0", RANK_BALANCE_ENV: "0"}, False, True, False),
        ("C selective and Liger", {RANK_BALANCE_ENV: "0"}, True, True, False),
        ("D all on", {}, True, True, True),
    ],
)
def test_the_four_arms_of_a_gpu_run_come_from_the_three_switches(
    monkeypatch, arm, env, liger_on, selective_on, balance_on
):
    """One tree, four behaviours, by ``HALO_GRPO_SELECTIVE_CHECKPOINT``, ``HALO_OFFLINE_GRPO_LIGER`` and
    ``HALO_OFFLINE_RANK_BALANCE`` alone: each switch's default is on, and an arm only names what it turns off."""
    for name in (SELECTIVE_ENV, LIGER_DEFAULT_ENV, RANK_BALANCE_ENV, *ROLE_ENVS.values()):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv(MAX_TOKENS_ENV, "4096")  # a CPU host has no card to read the budget from
    monkeypatch.setenv(UNPADDED_ENV, "1")
    monkeypatch.setattr(liger_default, "fetch_checkpoint_config", lambda model_config, *, tag: MuseGlimmerConfig())
    monkeypatch.setattr(liger_default, "is_hopper_gpu", lambda: True)
    plain = SimpleNamespace(is_pp_mode=False, is_cp_mode=False)
    training = SimpleNamespace(use_liger_kernel=False, liger_kernel_config=None, per_device_train_batch_size=8)
    apply_offline_grpo_liger_default(training, SimpleNamespace(), plain)
    assert training.use_liger_kernel is liger_on, arm

    args = SimpleNamespace(
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}, bf16=True
    )
    assert (selective_checkpoint_budget(args, plain, _tiny(torch.float32), unpadded=True) is not None) is selective_on

    monkeypatch.setattr(rank_balance_module, "get_global_world_size", lambda: 8)
    trainer = _trainer(_llama(torch.float32), "dapo", 0, 8, rows=8)
    batch = _collate(_features(0, 2))
    assert (trainer._rank_balance_share(batch) is not None) is balance_on, arm
    assert (trainer._rank_balance_state == "") is balance_on
    if not balance_on:
        assert RANK_BALANCE_ENV in trainer._rank_balance_state


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
