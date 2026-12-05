"""The remainder master and the compact bf16 expert gradients both store bf16 expert gradients: they are refused together."""

import types

import pytest
import torch

from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.optimizers.remainder_master import REMAINDER_MASTER_ENV, mark_remainder_master
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer


@pytest.mark.parametrize("remainder", ["1", None], ids=["remainder-explicit", "remainder-default"])
def test_the_trainer_refuses_both_switches_before_it_builds_an_optimizer(monkeypatch, remainder):
    monkeypatch.setenv("HALO_MISTRAL_BF16_EXPERT_GRADS", "1")
    if remainder is None:
        monkeypatch.delenv(REMAINDER_MASTER_ENV, raising=False)
    else:
        monkeypatch.setenv(REMAINDER_MASTER_ENV, remainder)
    with pytest.raises(
        ValueError,
        match=r"HALO_MISTRAL_BF16_EXPERT_GRADS=1 with the remainder master on.*refused.*HALO_BF16_REMAINDER_MASTER=0",
    ):
        OfflineGRPOTrainer.create_optimizer(types.SimpleNamespace(), None)


@pytest.mark.parametrize(
    "env",
    [{}, {REMAINDER_MASTER_ENV: "1"}, {"HALO_MISTRAL_BF16_EXPERT_GRADS": "1", REMAINDER_MASTER_ENV: "0"}],
    ids=["defaults", "remainder-alone", "compact-grads-with-remainder-off"],
)
def test_either_switch_alone_is_not_refused_by_the_check(monkeypatch, env):
    monkeypatch.delenv("HALO_MISTRAL_BF16_EXPERT_GRADS", raising=False)
    monkeypatch.delenv(REMAINDER_MASTER_ENV, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    # Past the check the stub has no trainer state: the build is reached and fails there, not with the refusal.
    with pytest.raises((AttributeError, TypeError)):
        OfflineGRPOTrainer.create_optimizer(types.SimpleNamespace(), None)


def test_the_optimizer_refuses_compact_gradients_for_a_remainder_master():
    weight = torch.nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))
    mark_remainder_master(weight)
    optimizer = AdamWBF16([{"params": [weight], "param_names": ["w"]}], lr=1e-3)
    with pytest.raises(ValueError, match="remainder master.*HALO_MISTRAL_BF16_EXPERT_GRADS"):
        optimizer.store_compact_expert_gradients([weight], 8)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
