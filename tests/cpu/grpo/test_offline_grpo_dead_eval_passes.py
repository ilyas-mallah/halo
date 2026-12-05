#!/usr/bin/env python
"""Offline GRPO drops the two passes a no-evaluation run never reads: the eval split's expansion and the
eval-generation prep. A run that does evaluate keeps both.
"""

from pathlib import Path

import pytest
import yaml
from accelerate import PartialState
from transformers import LlamaConfig, LlamaForCausalLM

from halo.configs.grpo_offline import OfflineGRPOConfig
from halo.distributed.parallelism_config import ParallelismConfig
from halo.trainers.construction.training_args_overrides import uses_evaluation
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.offline_grpo import make_offline_tokenizer, offline_grpo_dataset

PartialState(cpu=True)

MISTRAL_ROW = Path(__file__).parents[3] / "scripts/benchmarks/reference/configs/mistral-small-4-offline-grpo-ep8.yaml"


def _policy():
    return LlamaForCausalLM(
        LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
    )


def build_trainer(tmp_path, monkeypatch, *, evaluate: bool, evaluation_fields: dict | None = None):
    """``evaluation_fields`` replaces the ``eval_*`` keys the ``evaluate`` switch sets."""
    eval_fields = evaluation_fields or {
        "eval_strategy": "steps" if evaluate else "no",
        "eval_steps": 1,
        "per_device_eval_batch_size": 2,
    }
    args = OfflineGRPOConfig(
        output_dir=str(tmp_path),
        kl_beta=0.0,
        use_cpu=True,
        bf16=False,
        use_liger_kernel=False,
        report_to="none",
        max_prompt_length=16,
        max_completion_length=16,
        dataset_num_proc=1,
        remove_unused_columns=False,
        **eval_fields,
    )
    dataset = offline_grpo_dataset(2)
    monkeypatch.setattr(OfflineGRPOTrainer, "_configure_distributed_modes", lambda self: None)
    return OfflineGRPOTrainer(
        model=_policy(),
        args=args,
        train_dataset=dataset,
        eval_dataset=dataset,
        processing_class=make_offline_tokenizer(),
        parallelism_config=ParallelismConfig(),
    )


def test_a_no_eval_run_hands_the_trainer_no_eval_split(tmp_path, monkeypatch):
    """The eval split is not expanded and not swept: a run that never evaluates reads no row of it."""
    trainer = build_trainer(tmp_path, monkeypatch, evaluate=False)
    assert trainer.eval_dataset is None
    assert trainer._cached_eval_group_ids is None


def test_a_run_that_evaluates_keeps_its_eval_split(tmp_path, monkeypatch):
    """The refusal is the config's, not the row's: asking for an evaluation keeps the split, tokenized."""
    trainer = build_trainer(tmp_path, monkeypatch, evaluate=True)
    assert trainer.eval_dataset is not None
    assert "group_id" in trainer.eval_dataset.column_names
    assert trainer._cached_eval_group_ids is not None


def test_the_mistral_row_config_is_a_no_eval_run_and_gets_the_cut(tmp_path, monkeypatch):
    """The row's own keys (``eval_strategy: "no"``, no ``eval_on_start``) leave nothing that reads the eval split."""
    row = yaml.safe_load(MISTRAL_ROW.read_text())
    assert row["eval_strategy"] == "no" and "eval_on_start" not in row
    fields = {"eval_strategy": row["eval_strategy"], "per_device_eval_batch_size": row["per_device_eval_batch_size"]}
    trainer = build_trainer(tmp_path, monkeypatch, evaluate=False, evaluation_fields=fields)
    assert not uses_evaluation(trainer.args)
    assert trainer.eval_dataset is None
    assert trainer._cached_eval_group_ids is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
