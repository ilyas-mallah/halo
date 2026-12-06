#!/usr/bin/env python
"""An SMPO run that leaves ``padding_free`` unset flattens its batch exactly where the flattened forward is safe, and
the flattened forward scores a batch as the padded one does where padding cannot matter."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from halo.configs.preference import SMPOConfig
from halo.data.collators.smpo import DataCollatorForSMPO
from halo.distributed.parallelism_config import ParallelismConfig
from halo.trainers.preference import smpo
from halo.trainers.preference.preference_rules import PADDING_FREE_ENV, padding_free_refusal
from tests.common.segment_isolation import tiny_model
from tests.common.smpo_trainer import smpo_trainer
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

PAD_ID = 0
VOCAB = 40
FLASH, SDPA = "flash_attention_2", "sdpa"
_CP = SimpleNamespace(cp_size=2, is_pp_mode=False)
_PP = SimpleNamespace(cp_size=1, is_pp_mode=True)
# Same tokens and weights, only the reduction order differs.
PARITY_TOL = 1e-5


def _nemotron_h_config():
    return tiny_family_model(TINY_MOE_FAMILIES["nemotron_h"]).config


@pytest.mark.parametrize(
    ("case", "config", "parallelism", "kwargs", "env", "turns_on"),
    [
        ("flash with markers", _nemotron_h_config, None, {"attn_impl": FLASH}, None, True),
        ("flash, parallelism off", _nemotron_h_config, ParallelismConfig(), {"attn_impl": FLASH}, None, True),
        ("sdpa", _nemotron_h_config, None, {"attn_impl": SDPA}, None, False),
        ("flash without markers", lambda: tiny_model("qwen3", FLASH).config, None, {"attn_impl": FLASH}, None, False),
        ("VLM", _nemotron_h_config, None, {"attn_impl": FLASH, "is_vlm": True}, None, False),
        ("CP", _nemotron_h_config, _CP, {"attn_impl": FLASH}, None, False),
        ("PP", _nemotron_h_config, _PP, {"attn_impl": FLASH}, None, False),
        ("env off", _nemotron_h_config, None, {"attn_impl": FLASH}, "0", False),
    ],
)
def test_unset_padding_free_resolves_by_table(monkeypatch, case, config, parallelism, kwargs, env, turns_on):
    if env is None:
        monkeypatch.delenv(PADDING_FREE_ENV, raising=False)
    else:
        monkeypatch.setenv(PADDING_FREE_ENV, env)
    refusal = padding_free_refusal(config(), parallelism, **{"is_vlm": False, **kwargs})
    assert (refusal is None) is turns_on, f"{case}: {refusal}"


class _Policy(nn.Module):
    """Embedding and a linear head: every position's logits read its own token alone, so padding cannot matter."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.embed = nn.Embedding(VOCAB, 8)
        self.head = nn.Linear(8, VOCAB)

    def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=None, **_):
        return SimpleNamespace(logits=self.head(self.embed(input_ids)))


def _pairs(seed: int, count: int = 5) -> dict[str, torch.Tensor]:
    """Random pairs of unequal prompt, chosen and rejected lengths, through the SMPO collator."""
    generator = torch.Generator().manual_seed(seed)

    def ids(low, high):
        length = int(torch.randint(low, high, (1,), generator=generator))
        return torch.randint(1, VOCAB, (length,), generator=generator)

    rows = [
        {
            "prompt_input_ids": ids(2, 7).tolist(),
            "chosen_input_ids": ids(1, 9).tolist(),
            "rejected_input_ids": ids(1, 9).tolist(),
        }
        for _ in range(count)
    ]
    return DataCollatorForSMPO(pad_token_id=PAD_ID).torch_call(rows)


def _forward(monkeypatch, batch, *, padding_free: bool, **args):
    """The forward's outputs plus the (sum, count) the sequence means were taken from."""
    seen = []
    mean = smpo.cp_global_mean

    def recording_mean(total, count, cp):
        seen.append((total, count))
        return mean(total, count, cp)

    monkeypatch.setattr(smpo, "cp_global_mean", recording_mean)
    trainer = smpo_trainer(pad_token_id=PAD_ID, padding_free=padding_free, **args)
    trainer._segment_markers = smpo.SegmentMarkers()
    with torch.no_grad():
        out = trainer.concatenated_forward(_Policy(), batch)
    monkeypatch.undo()
    return out, seen[0]


CLIPPED = {"lower_clip_percentile": 0.1, "upper_clip_percentile": 0.9, "min_log_prob": -2.0}


@pytest.mark.parametrize("clip", [{}, CLIPPED])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_flattened_forward_matches_the_padded_one(monkeypatch, seed, clip):
    batch = _pairs(seed)
    padded, (padded_sums, padded_counts) = _forward(monkeypatch, batch, padding_free=False, **clip)
    flat, (flat_sums, flat_counts) = _forward(monkeypatch, batch, padding_free=True, **clip)
    assert torch.equal(padded_counts, flat_counts)
    assert flat_counts.min() > 0
    torch.testing.assert_close(padded_sums, flat_sums, atol=PARITY_TOL, rtol=PARITY_TOL)
    assert padded.keys() == flat.keys()
    for key in padded:
        torch.testing.assert_close(padded[key], flat[key], atol=PARITY_TOL, rtol=PARITY_TOL, msg=f"{key} differs")


class _Loaded(Exception):
    """Raised at the distributed setup, which follows the policy load and the padding_free resolution."""


@pytest.mark.parametrize(
    ("padding_free", "env", "expected"),
    [(None, None, True), (None, "0", False), (False, None, False), (True, "0", True)],
)
def test_the_trainer_resolves_an_unset_padding_free(monkeypatch, tmp_path, padding_free, env, expected):
    """Only an unset field resolves; an explicit one is the user's, whatever the A/B switch says."""
    from halo.trainers.distributed_trainer import DistributedTrainerMixin


    def stop(*_args, **_kwargs):
        raise _Loaded

    monkeypatch.setattr(DistributedTrainerMixin, "_init_distributed_config", stop)
    monkeypatch.delenv(PADDING_FREE_ENV, raising=False)
    if env is not None:
        monkeypatch.setenv(PADDING_FREE_ENV, env)
    model = tiny_family_model(TINY_MOE_FAMILIES["nemotron_h"])
    model.config._attn_implementation = FLASH
    args = SMPOConfig(output_dir=str(tmp_path), padding_free=padding_free, bf16=False, report_to="none")
    with pytest.raises(_Loaded):
        smpo.SMPOTrainer(
            model=model,
            args=args,
            processing_class=SimpleNamespace(pad_token_id=PAD_ID, eos_token_id=1),
            parallelism_config=ParallelismConfig(),
            is_vlm=False,
        )
    assert args.padding_free is expected


def test_dpo_keeps_its_own_padding_free():
    """DPO is TRL's trainer over TRL's config: it reads neither the SMPO field nor the resolution."""
    from trl import DPOConfig

    from halo.trainers.preference import dpo

    assert DPOConfig("out", bf16=False, report_to="none").padding_free is False
    assert "padding_free_refusal" not in vars(dpo)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
