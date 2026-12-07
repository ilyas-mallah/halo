#!/usr/bin/env python
"""A padding-free SMPO trainer sizes its DeepEP arena for the run's largest forward from the first dispatch; every other
run, SMPO's padded one included, keeps the 1.5 default."""

from types import SimpleNamespace

import pytest
from transformers import modeling_flash_attention_utils as flash_utils

from halo.configs.preference import SMPOConfig
from halo.distributed.expert_parallel.deepep import capacity as capacity_mod
from halo.distributed.expert_parallel.deepep.capacity import ARENA_HEADROOM, arena_headroom
from halo.distributed.parallelism_config import ParallelismConfig
from halo.models import segment_markers
from halo.trainers.preference.smpo import PADDING_FREE_ARENA_HEADROOM, SMPOTrainer
from tests.common.segment_isolation import PAD_ID, tiny_model

FA2 = "flash_attention_2"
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
    monkeypatch.delenv("HALO_DEEPEP_ARENA_HEADROOM", raising=False)
    monkeypatch.setattr(capacity_mod, "_default_arena_headroom", ARENA_HEADROOM)


def _trainer(tmp_path, *, padding_free: bool) -> SMPOTrainer:
    return SMPOTrainer(
        model=tiny_model("qwen3", FA2),
        args=SMPOConfig(output_dir=str(tmp_path), padding_free=padding_free, bf16=False, report_to="none"),
        processing_class=SimpleNamespace(pad_token_id=PAD_ID, eos_token_id=1),
        parallelism_config=ParallelismConfig(),
        is_vlm=False,
    )


def test_a_padding_free_trainer_sets_the_smpo_headroom(tmp_path):
    _trainer(tmp_path, padding_free=True)
    assert PADDING_FREE_ARENA_HEADROOM == 3.0 and arena_headroom() == 3.0


def test_a_padded_trainer_keeps_the_default(tmp_path):
    _trainer(tmp_path, padding_free=False)
    assert arena_headroom() == ARENA_HEADROOM == 1.5


def test_the_environment_overrides_the_trainer_default(tmp_path, monkeypatch):
    monkeypatch.setenv("HALO_DEEPEP_ARENA_HEADROOM", "1.5")
    _trainer(tmp_path, padding_free=True)
    assert arena_headroom() == 1.5


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
