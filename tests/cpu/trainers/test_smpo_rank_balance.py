#!/usr/bin/env python
"""SMPO's pair deal (``HALO_SMPO_RANK_BALANCE``): the deal itself, and on 2 gloo ranks with a tiny Gemma 4 the dealt
ranks' summed loss, summed gradients and world-mean signals equal the sampler's, percentile clips binding, while the
busiest rank holds fewer tokens."""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from halo.configs.preference import SMPOConfig
from halo.data.collators.smpo import DataCollatorForSMPO
from halo.distributed.parallelism_config import ParallelismConfig
from halo.env import smpo_rank_balance
from halo.models import segment_markers
from halo.models.segment_markers import segment_markers_for
from halo.trainers.preference import smpo
from halo.trainers.preference.smpo_rank_balance import deal_pairs, regroup_pairs
from tests.common.gloo import run_gloo_ranks
from tests.common.segment_isolation import PAD_ID, tiny_model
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


# The real recipe's objective (smooth_lower_bound, beta 1, ratio 0.75) with binding clips; two pairs a rank, rank 0's
# about five times rank 1's tokens, as the busiest of the real data sits 1.5x over the mean.
RECIPE = {"loss_type": "smooth_lower_bound", "beta": 1.0, "target_margin": 0.2, "chosen_sft_ratio": 0.75, **CLIPS}
UNEQUAL = [(40, 30, 24), (8, 26, 33), (6, 4, 5), (3, 7, 2)]


def _trainer_step(trainer, model, batch) -> tuple[torch.Tensor, dict[str, float], float]:
    """``compute_loss`` as the trainer runs it, then each quantity world-reduced as the run logs it: the loss and the
    gradients averaged over the ranks (HF's gathered loss mean, FSDP2's reduce-scatter), the stored metrics flushed;
    ``local`` is this rank's own loss."""
    model.zero_grad(set_to_none=True)
    loss = trainer.compute_loss(model, batch)
    loss.backward()
    grads = torch.cat([torch.zeros(p.numel()) if p.grad is None else p.grad.flatten() for p in model.parameters()])
    reduced = torch.stack([loss.detach()])
    dist.all_reduce(grads)
    dist.all_reduce(reduced)
    metrics = trainer._stored_metrics.pop("train").flush()
    return grads / WORLD, {"loss": reduced.item() / WORLD, **metrics}, loss.item()


def _trainer_worker(rank: int) -> None:
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_VLM_FAMILIES["gemma4"], overrides={"initializer_range": 0.1}).eval()
    model.set_experts_implementation("eager")
    model.config._attn_implementation = "sdpa"
    model.config.get_text_config()._attn_implementation = "sdpa"
    generator = torch.Generator().manual_seed(5)
    rows = [
        {
            f"{side}_input_ids": torch.randint(3, model.config.get_text_config().vocab_size, (n,), generator=generator)
            for side, n in zip(("prompt", "chosen", "rejected"), lengths, strict=True)
        }
        for lengths in UNEQUAL
    ]
    sampled = DataCollatorForSMPO(pad_token_id=PAD).torch_call(rows[2 * rank : 2 * rank + 2])
    arms = {}
    for balanced in (False, True):
        trainer = smpo_trainer(pad_token_id=PAD, padding_free=True, **RECIPE)
        trainer._segment_markers = segment_markers_for(model.config)
        trainer._peft_has_been_casted_to_bf16 = False
        trainer.accelerator = SimpleNamespace(device=torch.device("cpu"))
        trainer._rank_balance = balanced
        arms[balanced] = _trainer_step(trainer, model, sampled)
    (base_grads, base, base_local), (grads, dealt, dealt_local) = arms[False], arms[True]
    assert abs(dealt_local - base_local) > 1e-2  # the pairs moved: each rank's own loss is another one
    assert dealt.keys() == base.keys()
    for key in base:
        assert dealt[key] == pytest.approx(base[key], abs=TOLERANCE, rel=TOLERANCE), key
    torch.testing.assert_close(grads, base_grads, atol=TOLERANCE, rtol=TOLERANCE)


def test_the_trainer_logs_the_sampler_loss_gradients_and_signals_on_unequal_ranks():
    run_gloo_ranks(_trainer_worker, WORLD)


@pytest.mark.parametrize(
    ("padding_free", "env", "balanced", "raises"),
    [(True, None, True, False), (False, None, False, False), (False, "1", False, True), (True, "0", False, False)],
)
def test_the_trainer_skips_a_deal_it_cannot_run_and_raises_only_when_asked_for_it(
    monkeypatch, tmp_path, caplog, padding_free, env, balanced, raises
):
    """On 2 ranks a padded row (or a TP, CP or PP one) trains as the base does: the default deal is skipped with one INFO
    line. Only an explicit HALO_SMPO_RANK_BALANCE=1 refuses it; the padding free, one batch a rank run keeps the deal."""
    monkeypatch.setattr(segment_markers, "GDN_SEGMENT_AWARE_BACKENDS", (("fla", lambda: True),))
    monkeypatch.setattr(smpo, "get_global_world_size", lambda: 2)
    monkeypatch.delenv("HALO_SMPO_RANK_BALANCE", raising=False)
    if env is not None:
        monkeypatch.setenv("HALO_SMPO_RANK_BALANCE", env)

    def build():
        return smpo.SMPOTrainer(
            model=tiny_model("qwen3_next", "flash_attention_2"),
            args=SMPOConfig(output_dir=str(tmp_path), padding_free=padding_free, bf16=False, report_to="none"),
            processing_class=SimpleNamespace(pad_token_id=PAD_ID, eos_token_id=1),
            parallelism_config=ParallelismConfig(),
            is_vlm=False,
        )

    if raises:
        with pytest.raises(ValueError, match="HALO_SMPO_RANK_BALANCE needs padding_free"):
            build()
        return
    with caplog.at_level("INFO", logger=smpo.logger.name):
        trainer = build()
    assert trainer._rank_balance is balanced
    skipped = [r for r in caplog.records if "SMPO rank balance skipped" in r.getMessage()]
    assert len(skipped) == (1 if env is None and not padding_free else 0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
