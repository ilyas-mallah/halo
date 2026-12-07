#!/usr/bin/env python
"""W26 (``HALO_EP_DEFER_DP_PARAMS``) is on by default only for a padding-free SMPO run, the row that measured its gain:
the SMPO trainer constructor turns it on, the env still wins, and every other trainer path (padded SMPO, SFT, offline
GRPO, and by source scan the rest) keeps the backward hooks while it is unset."""

import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from accelerate import PartialState
from datasets import Dataset
from transformers import modeling_flash_attention_utils as flash_utils
from trl import SFTConfig

import halo
from halo.configs.grpo_offline import OfflineGRPOConfig
from halo.configs.preference import SMPOConfig
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.parallelism_config import ParallelismConfig
from halo.models import segment_markers
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.preference.smpo import SMPOTrainer
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.offline_grpo import make_offline_tokenizer, offline_grpo_dataset
from tests.common.parallelism import make_parallelism_config, single_process_ep_config
from tests.common.segment_isolation import PAD_ID, tiny_model
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

PartialState()

FA2 = "flash_attention_2"
SWITCH = "HALO_EP_DEFER_DP_PARAMS"
_FLASH_STATE = (
    "_loaded_implementation",
    "_flash_fn",
    "_flash_varlen_fn",
    "_flash_with_kvcache_fn",
    "_process_flash_kwargs_fn",
    "_is_packed_sequence",
    "_prepare_from_posids",
    "_upad_input",
)


@pytest.fixture(autouse=True)
def _state(monkeypatch):
    for name in _FLASH_STATE:
        monkeypatch.setattr(flash_utils, name, getattr(flash_utils, name))
    monkeypatch.setattr(segment_markers, "GDN_SEGMENT_AWARE_BACKENDS", (("fla", lambda: True),))
    monkeypatch.delenv(SWITCH, raising=False)


def _defers() -> bool:
    """What a real EP config reads for the switch now."""
    return single_process_ep_config().defers_dp_params


def _smpo(tmp_path, *, padding_free: bool) -> SMPOTrainer:
    return SMPOTrainer(
        model=tiny_model("qwen3", FA2),
        args=SMPOConfig(output_dir=str(tmp_path), padding_free=padding_free, bf16=False, report_to="none"),
        processing_class=SimpleNamespace(pad_token_id=PAD_ID, eos_token_id=1),
        parallelism_config=ParallelismConfig(),
        is_vlm=False,
    )


def test_a_padding_free_smpo_trainer_turns_the_sweep_on(tmp_path):
    assert not _defers()
    _smpo(tmp_path, padding_free=True)
    assert _defers()


def test_the_environment_still_wins_on_a_padding_free_smpo_trainer(tmp_path, monkeypatch):
    monkeypatch.setenv(SWITCH, "0")
    _smpo(tmp_path, padding_free=True)
    assert not _defers()


def test_a_padded_smpo_trainer_keeps_the_hooks(tmp_path):
    _smpo(tmp_path, padding_free=False)
    assert not _defers()


def test_an_sft_trainer_keeps_the_hooks(tmp_path):
    args = SFTConfig(
        output_dir=str(tmp_path),
        use_cpu=True,
        bf16=False,
        per_device_train_batch_size=1,
        gradient_checkpointing=False,
        use_liger_kernel=False,
        dataloader_num_workers=0,
        save_strategy="no",
        report_to="none",
        disable_tqdm=True,
    )
    DistributedSFTTrainer(
        model=tiny_model("qwen3", FA2),
        args=args,
        train_dataset=Dataset.from_dict({"input_ids": [[5, 6, 7]]}),
        processing_class=make_offline_tokenizer(),
        parallelism_config=make_parallelism_config(world_size=1, gpus_per_node=1),
    )
    assert not _defers()


def test_an_offline_grpo_trainer_keeps_the_hooks(tmp_path):
    args = OfflineGRPOConfig(
        output_dir=str(tmp_path),
        use_cpu=True,
        bf16=False,
        use_liger_kernel=False,
        report_to="none",
        per_device_train_batch_size=2,
    )
    OfflineGRPOTrainer(
        model=apply_ep_layers(tiny_family_model(TINY_MOE_FAMILIES["nemotron_h"]), single_process_ep_config()),
        args=args,
        train_dataset=offline_grpo_dataset(2),
        processing_class=make_offline_tokenizer(),
        parallelism_config=make_parallelism_config(world_size=1, gpus_per_node=1),
    )
    assert not _defers()


def test_only_the_smpo_trainer_sets_the_default():
    """Every other trainer (DPO, KTO, reward, classification, embedding, online and environmental GRPO, the distillation
    trainers) neither calls it nor turns the switch on some other way."""
    root = Path(halo.__file__).parent
    callers = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*.py")
        if re.search(r"set_defers_dp_params_default\(", path.read_text())
    }
    assert callers == {"distributed/expert_parallel/config.py", "trainers/preference/smpo.py"}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
