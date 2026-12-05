#!/usr/bin/env python
"""The offline GRPO checkpointing plan sees the user's ``gradient_checkpointing`` after the real trainer constructor has
run on a Nemotron-H model with EP layers: that constructor turns the flag off once its scoped checkpointing is on, so the
script reads the flag first and hands it to the plan."""

import logging
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from accelerate import PartialState

import halo.callbacks.gradient_checkpointing_plan as plan_callback
from halo.callbacks.gradient_checkpointing_plan import GradientCheckpointingPlanCallback
from halo.configs.grpo_offline import OfflineGRPOConfig
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.trainers.grpo.offline.checkpointing_plan import add_checkpointing_plan, longest_rows, padded_batch_bound
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.offline_grpo import make_offline_tokenizer, offline_grpo_dataset
from tests.common.parallelism import make_parallelism_config, single_process_ep_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

PartialState()

NO_PLAN_LINE = "Gradient checkpointing stays as configured, with no plan"
ROW_BATCH = 2


def _constructed(tmp_path):
    """The real constructor on a tiny Nemotron-H with its EP layers, as the script builds it with the setting on."""
    model = apply_ep_layers(tiny_family_model(TINY_MOE_FAMILIES["nemotron_h"]), single_process_ep_config())
    args = OfflineGRPOConfig(
        output_dir=str(tmp_path),
        use_cpu=True,
        bf16=False,
        use_liger_kernel=False,
        report_to="none",
        gradient_checkpointing=True,
        per_device_train_batch_size=ROW_BATCH,
    )
    parallelism = make_parallelism_config(world_size=1, gpus_per_node=1)
    configured = bool(args.gradient_checkpointing)
    trainer = OfflineGRPOTrainer(
        model=model,
        args=args,
        train_dataset=offline_grpo_dataset(2),
        processing_class=make_offline_tokenizer(),
        parallelism_config=parallelism,
    )
    context = SimpleNamespace(parallelism_config=parallelism, trainer_cls=OfflineGRPOTrainer)
    return trainer, args, model, context, configured


def _add_plan(trainer, args, model, context, *, gradient_checkpointing):
    script_args = SimpleNamespace(gradient_checkpointing_plan="auto")
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "current_device", return_value=0),
        mock.patch.object(torch.cuda, "get_device_properties", return_value=SimpleNamespace(total_memory=2**37)),
        mock.patch.object(plan_callback, "detect_gpu_model", return_value="H200"),
    ):
        add_checkpointing_plan(
            trainer, script_args, args, model, context, gradient_checkpointing=gradient_checkpointing
        )


def _plans(trainer):
    return [cb for cb in trainer.callback_handler.callbacks if isinstance(cb, GradientCheckpointingPlanCallback)]


def test_the_constructor_turns_the_flag_off_and_the_plan_built_from_the_setting_read_before_it_installs(
    tmp_path, caplog
):
    trainer, args, model, context, configured = _constructed(tmp_path)
    assert configured and not args.gradient_checkpointing, "the constructor clears the flag the plan used to read"
    with caplog.at_level(logging.INFO, logger=plan_callback.__name__):
        _add_plan(trainer, args, model, context, gradient_checkpointing=configured)
    assert NO_PLAN_LINE not in caplog.text
    (plan,) = _plans(trainer)
    bound = padded_batch_bound(ROW_BATCH, longest_rows(trainer.train_dataset))
    assert plan.context.gradient_checkpointing and plan.context.row_token_bound == bound


def test_the_flag_read_after_the_constructor_refuses_the_plan(tmp_path, caplog):
    trainer, args, model, context, _ = _constructed(tmp_path)
    with caplog.at_level(logging.INFO, logger=plan_callback.__name__):
        _add_plan(trainer, args, model, context, gradient_checkpointing=bool(args.gradient_checkpointing))
    assert NO_PLAN_LINE in caplog.text and "gradient_checkpointing is off" in caplog.text
    assert _plans(trainer) == []


def test_the_plan_leaves_the_trainers_own_config_as_the_constructor_set_it(tmp_path):
    trainer, args, model, context, configured = _constructed(tmp_path)
    _add_plan(trainer, args, model, context, gradient_checkpointing=configured)
    assert args.gradient_checkpointing is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
