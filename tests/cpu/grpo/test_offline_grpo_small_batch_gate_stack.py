#!/usr/bin/env python
"""The row gate (``HALO_UNPADDED_MIN_ROWS``) against the rest of the offline GRPO stack: below five rows per rank nothing
of the stack runs (no unpadded step, no selective checkpoint, no rank balance, no Liger roles, no flash default), at
eight rows all of it does.

Two parts. The Liger default and the flash default, which are applied at model load before the trainer, read the same
gate as the trainer does. The real run: ``OfflineGRPOTrainer.train()`` on tiny Glimmer in two gloo ranks with the
stack's defaults, at 4 and at 8 rows a rank, through the real constructor and step path."""

import functools
import os
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.distributed as dist
from transformers import MuseGlimmerConfig

import halo.distributed.fsdp as fsdp
from halo.distributed.mesh import build_dp_mesh
from halo.distributed.parallelism_config import ParallelismConfig
from halo.trainers.grpo.offline import liger_default, rank_balance, unpadded_rows
from halo.trainers.grpo.offline import selective_checkpoint_budget as budget_module
from halo.trainers.grpo.offline import trainer as trainer_module
from halo.trainers.grpo.offline.liger_default import LIGER_DEFAULT_ENV, ROLE_ENVS, apply_offline_grpo_liger_default
from halo.trainers.grpo.offline.rank_balance import RANK_BALANCE_ENV
from halo.trainers.grpo.offline.selective_checkpoint_budget import SELECTIVE_ENV
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.grpo.offline.unpadded_rows import (
    DEFAULT_MIN_ROWS,
    MIN_ROWS_ENV,
    MIN_SHARE_ENV,
    UNPADDED_ENV,
    may_take_unpadded_step,
    unpadded_attn_default,
)
from tests.common.gloo import run_gloo_ranks
from tests.common.offline_grpo import make_offline_tokenizer, offline_grpo_config
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model
from tests.cpu.grpo.test_offline_grpo_rank_balance_selective_run import _recorded_dataset
from tests.cpu.grpo.test_offline_grpo_selective_checkpoint_run import CARD, _RunAllocator

PLAIN = SimpleNamespace(is_pp_mode=False, is_cp_mode=False)
STEPS = 4
STACK_ENVS = (
    UNPADDED_ENV,
    MIN_SHARE_ENV,
    MIN_ROWS_ENV,
    SELECTIVE_ENV,
    LIGER_DEFAULT_ENV,
    RANK_BALANCE_ENV,
    *ROLE_ENVS.values(),
)


@pytest.fixture(autouse=True)
def _stack_defaults(monkeypatch):
    for env in STACK_ENVS:
        monkeypatch.delenv(env, raising=False)


@pytest.fixture
def liger_run(monkeypatch):
    monkeypatch.setattr(liger_default, "fetch_checkpoint_config", lambda model_config, *, tag: MuseGlimmerConfig())
    monkeypatch.setattr(liger_default, "is_hopper_gpu", lambda: True)


def _config(rows: int) -> SimpleNamespace:
    return SimpleNamespace(use_liger_kernel=False, liger_kernel_config=None, per_device_train_batch_size=rows)


@pytest.mark.parametrize("rows", range(1, 13))
def test_the_liger_default_and_the_flash_default_follow_the_row_gate(liger_run, rows):
    """Both are applied before the model loads, from the training config's rows per rank; below the gate the run keeps
    the eager roles and the padded default, as with the unpadded toggle off."""
    config = _config(rows)
    apply_offline_grpo_liger_default(config, SimpleNamespace(), PLAIN)
    on = rows >= DEFAULT_MIN_ROWS
    assert config.use_liger_kernel is on, rows
    assert (config.liger_kernel_config is not None) is on
    assert may_take_unpadded_step(config, PLAIN) is on
    assert (unpadded_attn_default("sdpa", SimpleNamespace(attn_implementation=None), config, PLAIN) is None) is on


def test_the_row_gate_override_moves_the_liger_default_with_the_rest(liger_run, monkeypatch):
    monkeypatch.setenv(MIN_ROWS_ENV, "2")
    config = _config(2)
    apply_offline_grpo_liger_default(config, SimpleNamespace(), PLAIN)
    assert config.use_liger_kernel is True
    monkeypatch.setenv(MIN_ROWS_ENV, "9")
    config = _config(8)
    apply_offline_grpo_liger_default(config, SimpleNamespace(), PLAIN)
    assert config.use_liger_kernel is False and config.liger_kernel_config is None


def test_a_run_below_the_gate_reads_no_checkpoint_config_for_liger(monkeypatch):
    """The collective config read of the Liger default is not made for a run the gate sends to the base's path."""
    reads = []
    monkeypatch.setattr(liger_default, "fetch_checkpoint_config", lambda *a, **k: reads.append(1))
    monkeypatch.setattr(liger_default, "is_hopper_gpu", lambda: True)
    apply_offline_grpo_liger_default(_config(4), SimpleNamespace(), PLAIN)
    assert reads == []


def _train_arm(output_dir: str, rows: int, env: dict[str, str], *, chunked: bool = False) -> dict:
    """One real ``train()`` of this rank at ``rows`` rows a rank with the env of the arm, the stack's defaults otherwise."""
    for name in STACK_ENVS:
        os.environ.pop(name, None)
    os.environ[MIN_SHARE_ENV] = "0"
    os.environ.update(env)
    calls = {"unpadded_batch": 0, "plan_deal": 0, "deal_rows": 0}

    def counted(name, function):
        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            calls[name] += 1
            return function(*args, **kwargs)

        return wrapper

    allocator = _RunAllocator()
    tokenizer = make_offline_tokenizer()
    with (
        mock.patch.object(fsdp, "build_dp_mesh", functools.partial(build_dp_mesh, device_type="cpu")),
        mock.patch.object(unpadded_rows, "reject_unpackable_model", lambda model, attn_impl: None),
        mock.patch.object(budget_module, "CUDA_MEMORY", allocator.reader()),
        mock.patch.object(budget_module, "_device_total_bytes", lambda: CARD),
        mock.patch.object(trainer_module, "unpadded_batch", counted("unpadded_batch", trainer_module.unpadded_batch)),
        mock.patch.object(rank_balance, "plan_deal", counted("plan_deal", rank_balance.plan_deal)),
        mock.patch.object(
            rank_balance, "deal_rows_across_ranks", counted("deal_rows", rank_balance.deal_rows_across_ranks)
        ),
    ):
        torch.manual_seed(0)
        model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"], tokenizer).float()
        args = offline_grpo_config(
            output_dir,
            steps=STEPS,
            save_steps=STEPS,
            seed=0,
            kl_beta=0.0,
            learning_rate=0.0,
            sequence_length=256,
            evaluate=False,
            save=False,
            loss_type="dapo",
            per_device_train_batch_size=rows,
            gradient_accumulation_steps=1,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            use_chunked_grpo_logprobs=chunked,
            use_cpu=True,
            bf16=False,
        )
        trainer = OfflineGRPOTrainer(
            model=model,
            args=args,
            train_dataset=_recorded_dataset(),
            processing_class=tokenizer,
            parallelism_config=ParallelismConfig(),
            moe_balancing="none",
            resume_checkpoint=None,
        )
        allocator.model = trainer.model
        constructed = {
            "chunked": trainer._use_chunked_grpo_logprobs,
            "budget": trainer._selective_checkpoint is not None,
            "refusal": trainer._unpadded_refusal(),
        }
        losses = []
        inner = trainer._compute_loss_inner

        def record(m, inputs, normalizer=None):
            loss = inner(m, inputs, normalizer)
            losses.append(float((loss[0] if isinstance(loss, tuple) else loss).detach()))
            return loss

        trainer._compute_loss_inner = record
        trainer.model.eval()  # as a checkpoint loaded for training is, until its first training step
        trainer.train()
        return {
            **constructed,
            **calls,
            "losses": losses,
            "state": trainer._rank_balance_state,
            "balanced_steps": trainer._rank_balance_steps,
            "policies": [chosen for chosen, _ in trainer._selective_checkpoint.history]
            if trainer._selective_checkpoint is not None
            else None,
        }


BASE_ARM = {UNPADDED_ENV: "0", SELECTIVE_ENV: "0", LIGER_DEFAULT_ENV: "0", RANK_BALANCE_ENV: "0"}


def _worker(rank: int, root: str) -> None:
    arms = {
        "gate4": (4, {}, False),
        "gate4_chunked": (4, {}, True),
        "base4": (4, BASE_ARM, False),
        "stack8": (8, {}, False),
    }
    out = {}
    for name, (rows, env, chunked) in arms.items():
        mine = _train_arm(os.path.join(root, name, str(rank)), rows, env, chunked=chunked)
        everyone = [None] * dist.get_world_size()
        dist.all_gather_object(everyone, mine)
        out[name] = everyone
    for name, ranks in out.items():
        assert all(len(entry["losses"]) == STEPS for entry in ranks), name

    for entry in out["gate4"]:
        assert entry["chunked"] is False and entry["budget"] is False, "4 rows: no chunked scorer, no selective budget"
        assert MIN_ROWS_ENV in entry["refusal"]
        assert entry["unpadded_batch"] == entry["plan_deal"] == entry["deal_rows"] == 0, entry
        assert entry["state"] != "" and entry["balanced_steps"] == 0, entry
        assert entry["policies"] is None
    for entry in out["gate4_chunked"]:
        # A user's own chunked scorer at 4 rows: the unpadded step, the budget and the deal still refuse.
        assert entry["chunked"] is True and entry["budget"] is False, entry
        assert MIN_ROWS_ENV in entry["refusal"]
        assert entry["unpadded_batch"] == entry["plan_deal"] == entry["deal_rows"] == 0, entry
        assert entry["state"] and "refused" in entry["state"] and entry["balanced_steps"] == 0, entry
    # The stack's defaults at 4 rows are the base's own run: the same losses to the last bit as every switch off.
    for gated, base in zip(out["gate4"], out["base4"], strict=True):
        assert gated["losses"] == base["losses"], (gated["losses"], base["losses"])
    for entry in out["base4"]:
        assert entry["unpadded_batch"] == entry["plan_deal"] == entry["deal_rows"] == 0 and not entry["budget"]

    for entry in out["stack8"]:
        assert entry["chunked"] is True and entry["budget"] is True and entry["refusal"] is None, entry
        assert entry["unpadded_batch"] > 0 and entry["plan_deal"] > 0 and entry["deal_rows"] > 0, entry
        assert entry["state"] == "" and entry["balanced_steps"] > 0, entry
        assert len(entry["policies"]) == STEPS
    if rank == 0:
        print("small batch gate x stack:", {name: ranks[0] for name, ranks in out.items()})


def test_four_rows_a_rank_take_the_base_path_and_eight_take_the_whole_stack(tmp_path):
    run_gloo_ranks(_worker, 2, str(tmp_path))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
