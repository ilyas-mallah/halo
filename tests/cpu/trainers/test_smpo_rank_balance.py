#!/usr/bin/env python
"""SMPO's pair deal (``HALO_SMPO_RANK_BALANCE``): the deal itself, and on 2 gloo ranks with a tiny Gemma 4 the dealt
ranks' summed loss, summed gradients and world-mean signals equal the sampler's, percentile clips binding, while the
busiest rank holds fewer tokens."""

import pytest
import torch
import torch.distributed as dist

from halo.data.collators.smpo import DataCollatorForSMPO
from halo.env import smpo_rank_balance
from halo.models.segment_markers import segment_markers_for
from halo.trainers.preference.smpo_rank_balance import deal_pairs, regroup_pairs
from tests.common.gloo import run_gloo_ranks
from tests.common.smpo_trainer import smpo_trainer
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES, tiny_family_model

PAD = 0
WORLD = 2
TOLERANCE = 1e-5
CLIPS = {"lower_clip_percentile": 0.2, "upper_clip_percentile": 0.8, "min_log_prob": -30.0}
# (prompt, chosen, rejected) lengths; rank 0 samples the two long pairs.
LENGTHS = [(20, 12, 9), (16, 10, 14), (5, 4, 3), (6, 3, 5)]


def test_the_deal_puts_the_longest_rows_on_the_lightest_rank_an_equal_count_each():
    # Flat costs 2p + c + r: 61, 56, 17, 20.
    assert deal_pairs(LENGTHS, 2) == [[0, 2], [1, 3]]
    assert deal_pairs([(4, 2, 2)] * 4, 2) is None  # nothing lowers the busiest rank
    assert deal_pairs([(1, 1, 1), (9, 9, 9), (1, 1, 1), (9, 9, 9)], 2) is None  # already balanced
    assert sorted(p for pairs in deal_pairs(LENGTHS * 2, 4) for p in pairs) == list(range(8))


def test_the_switch_is_on_unless_turned_off(monkeypatch):
    monkeypatch.delenv("HALO_SMPO_RANK_BALANCE", raising=False)
    assert smpo_rank_balance()
    monkeypatch.setenv("HALO_SMPO_RANK_BALANCE", "0")
    assert not smpo_rank_balance()


def _step(trainer, model, batch, regroup):
    """Loss and signals world-reduced as the trainer reduces them (loss and gradients summed, signals averaged)."""
    model.zero_grad(set_to_none=True)
    loss, metrics, _ = trainer.get_batch_loss_metrics(model, batch, "train", regroup=regroup)
    loss.backward()
    grads = torch.cat([torch.zeros(p.numel()) if p.grad is None else p.grad.flatten() for p in model.parameters()])
    keys = sorted(metrics)
    values = torch.stack([loss.detach(), *(metrics[key].detach().float() / WORLD for key in keys)])
    dist.all_reduce(grads)
    dist.all_reduce(values)
    return grads, dict(zip(["loss", *keys], values.tolist(), strict=True))


def _worker(rank: int) -> None:
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_VLM_FAMILIES["gemma4"], overrides={"initializer_range": 0.1}).eval()
    model.set_experts_implementation("eager")
    model.config._attn_implementation = "sdpa"  # CPU: the flex kernels are CUDA; the document mask is the same
    model.config.get_text_config()._attn_implementation = "sdpa"
    generator = torch.Generator().manual_seed(3)
    rows = [
        {
            f"{side}_input_ids": torch.randint(3, model.config.get_text_config().vocab_size, (n,), generator=generator)
            for side, n in zip(("prompt", "chosen", "rejected"), lengths, strict=True)
        }
        for lengths in LENGTHS
    ]
    trainer = smpo_trainer(pad_token_id=PAD, padding_free=True, chosen_sft_ratio=0.7, **CLIPS)
    trainer._segment_markers = segment_markers_for(model.config)
    sampled = DataCollatorForSMPO(pad_token_id=PAD).torch_call(rows[2 * rank : 2 * rank + 2])

    base_grads, base = _step(trainer, model, sampled, None)
    dealt, regroup = regroup_pairs(sampled, PAD, ranks=WORLD, rank=rank)
    assert regroup is not None and regroup.origin.tolist() == [0, 1, 0, 1]
    assert dealt["chosen_attention_mask"].sum(dim=1).tolist() == [LENGTHS[rank][1], LENGTHS[rank + 2][1]]
    grads, balanced = _step(trainer, model, dealt, regroup)

    assert balanced.keys() == base.keys()
    for key in base:
        assert balanced[key] == pytest.approx(base[key], abs=TOLERANCE, rel=TOLERANCE), key
    torch.testing.assert_close(grads, base_grads, atol=TOLERANCE, rtol=TOLERANCE)
    # Anti-vacuity: the same dealt pairs scored with their new rank's token means and clip bounds move the loss.
    _, naive = _step(trainer, model, dealt, None)
    assert abs(naive["loss"] - base["loss"]) > 1e-3


def test_dealt_ranks_train_the_sampler_loss_gradients_and_signals():
    run_gloo_ranks(_worker, WORLD)
