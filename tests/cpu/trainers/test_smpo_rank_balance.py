#!/usr/bin/env python
"""SMPO's pair regroup (``HALO_SMPO_RANK_BALANCE``) on real gloo ranks and a tiny Nemotron-H: the regrouped ranks' summed
loss, summed gradients and world-mean signals equal the sampler's ranks', with the percentile clips and the SFT token
means that read a rank's own tokens, while the busiest rank carries fewer."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from halo.data.collators.smpo import DataCollatorForSMPO
from halo.env import smpo_rank_balance, smpo_rank_balance_requested
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.segment_markers import segment_markers_for
from halo.trainers.preference import smpo
from halo.trainers.preference import smpo_rank_balance as rank_balance
from halo.trainers.preference.smpo_rank_balance import (
    PairShares,
    _deal,
    rank_balance_applies,
    regroup_pairs,
    reject_unbalanceable,
)
from tests.common.gloo import run_gloo_ranks
from tests.common.parallelism import make_parallelism_config
from tests.common.smpo_trainer import smpo_trainer
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

PAD = 0
WORLD = 4
PAIRS = 2
TOLERANCE = 1e-5
LAYERS = ["mamba", "moe", "attention", "mamba", "moe", "attention"]
CLIPPED = {"lower_clip_percentile": 0.2, "upper_clip_percentile": 0.8, "min_log_prob": -8.0}
# Rank 0 holds the long pairs, so the sampler's split is imbalanced; a pair's (prompt, chosen, rejected) lengths.
LENGTHS = [(30, 14, 10), (24, 12, 9), (8, 5, 3), (6, 4, 6), (9, 7, 4), (7, 3, 5), (10, 6, 6), (5, 8, 2)]


def _model():
    torch.manual_seed(0)
    return tiny_family_model(TINY_MOE_FAMILIES["nemotron_h"], overrides={"layers_block_type": LAYERS}).eval()


def _rows(vocab: int) -> list[dict[str, list[int]]]:
    """``WORLD * PAIRS`` pairs of the lengths above, drawn from one seed so every rank builds the same ones."""
    generator = torch.Generator().manual_seed(3)
    return [
        {
            key: torch.randint(3, vocab, (length,), generator=generator).tolist()
            for key, length in zip(
                ("prompt_input_ids", "chosen_input_ids", "rejected_input_ids"), lengths, strict=True
            )
        }
        for lengths in LENGTHS
    ]


def _collate(rows) -> dict[str, torch.Tensor]:
    return DataCollatorForSMPO(pad_token_id=PAD).torch_call(rows)


def _flat_tokens(rows) -> list[int]:
    return [
        2 * len(row["prompt_input_ids"]) + len(row["chosen_input_ids"]) + len(row["rejected_input_ids"])
        for row in rows
    ]


def _step(trainer, model, batch, shares):
    """One rank's loss, gradient and signals of ``get_batch_loss_metrics``, each reduced over the world as the trainer does:
    losses and gradients summed (a mean's 1/world is common to both sides), signals averaged."""
    model.zero_grad(set_to_none=True)
    loss, metrics, _ = trainer.get_batch_loss_metrics(model, batch, "train", shares=shares)
    loss.backward()
    grads = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten() for p in model.parameters()])
    keys = sorted(metrics)
    signals = torch.stack([loss.detach(), *(metrics[key].float() for key in keys)])
    for tensor in (grads, signals):
        dist.all_reduce(tensor)
    return grads, dict(
        zip(["loss", *keys], (signals / torch.tensor([1.0] + [WORLD] * len(keys))).tolist(), strict=True)
    )


class _LocalClip(PairShares):
    """The regroup with each rank clipping at its own tokens' quantile, as an unmoved pair would."""

    def clip_bound(self, values, valid, q, token_origin):
        return torch.quantile(values[valid].detach().float(), q).expand_as(values)


def _worker(rank: int) -> None:
    apply_nemotron_h_patches()
    model = _model()
    rows = _rows(model.config.vocab_size)
    trainer = smpo_trainer(pad_token_id=PAD, padding_free=True, **CLIPPED)
    trainer._segment_markers = segment_markers_for(model.config)
    local = _collate(rows[rank * PAIRS : (rank + 1) * PAIRS])

    base_grads, base = _step(trainer, model, local, None)
    regrouped, shares = regroup_pairs(local, PAD, ranks=WORLD, rank=rank)
    assert shares is not None
    # The prompt skip is on by default: the regrouped step scores the kept positions alone, with the chunks held.
    with patch.object(smpo, "selective_logprobs", wraps=smpo.selective_logprobs) as scored:
        grads, balanced = _step(trainer, model, regrouped, shares)
    assert scored.call_count == 1 and scored.call_args.kwargs == {"keep": True}

    # Every rank took its own pairs, and together they are the step's pairs, each once, held in the deal's order.
    held = [row for row in range(len(rows)) if any(_same_pair(rows[row], regrouped, i) for i in range(PAIRS))]
    assert len(held) == PAIRS
    everyone = [torch.zeros(PAIRS, dtype=torch.long) for _ in range(WORLD)]
    dist.all_gather(everyone, torch.tensor(held))
    assert sorted(int(pair) for rank_pairs in everyone for pair in rank_pairs) == list(range(len(rows)))
    tokens = _flat_tokens(rows)
    assert max(sum(tokens[p] for p in pairs.tolist()) for pairs in everyone) < max(
        sum(tokens[r * PAIRS : (r + 1) * PAIRS]) for r in range(WORLD)
    )
    # Anti-vacuity: the moved pairs read other ranks' token means and clip bounds, so a regroup without the shares, or
    # with the weights and a local clip, moves the loss.
    _, naive = _step(trainer, model, regrouped, None)
    _, local_clip = _step(trainer, model, regrouped, _LocalClip(**vars(shares)))
    assert abs(naive["loss"] - base["loss"]) > 1e-3
    assert abs(local_clip["loss"] - base["loss"]) > 1e-3

    assert balanced.keys() == base.keys()
    for key in base:
        assert balanced[key] == pytest.approx(base[key], abs=TOLERANCE, rel=TOLERANCE), key
    torch.testing.assert_close(grads, base_grads, atol=TOLERANCE, rtol=TOLERANCE)
    assert base_grads.abs().max() > 1e-4


def _same_pair(row: dict[str, list[int]], batch: dict[str, torch.Tensor], index: int) -> bool:
    return all(
        batch[key][index][batch[key.replace("input_ids", "attention_mask")][index].bool()].tolist() == row[key]
        for key in row
    )


def test_regrouped_ranks_train_the_samplers_loss_gradients_and_signals():
    run_gloo_ranks(_worker, WORLD)


def _kept_worker(rank: int) -> None:
    """Equal pairs on every rank: no deal is lighter, so the batch stays as it is after the one gather of the lengths."""
    rows = [{key: [5, 6, 7] for key in ("prompt_input_ids", "chosen_input_ids", "rejected_input_ids")}] * PAIRS
    local = _collate(rows)
    with patch.object(rank_balance, "all_gather_cat", wraps=rank_balance.all_gather_cat) as gathers:
        batch, shares = regroup_pairs(local, PAD, ranks=WORLD, rank=rank)
    assert batch is local and shares is None
    assert gathers.call_count == 1


def test_a_step_no_deal_lightens_keeps_its_rows_after_one_gather():
    run_gloo_ranks(_kept_worker, WORLD)


def _gathers_worker(rank: int) -> None:
    rows = _rows(1024)
    with patch.object(rank_balance, "all_gather_cat", wraps=rank_balance.all_gather_cat) as gathers:
        _, shares = regroup_pairs(_collate(rows[rank * PAIRS : (rank + 1) * PAIRS]), PAD, ranks=WORLD, rank=rank)
    assert shares is not None and gathers.call_count == 2


def test_a_regroup_is_two_gathers():
    run_gloo_ranks(_gathers_worker, WORLD)


def test_the_deal_is_a_pure_longest_first_split_in_equal_counts():
    cost = [30, 5, 5, 5, 20, 20, 10, 1]
    order = _deal(cost, 4)
    assert order == _deal(list(cost), 4)
    assert sorted(order) == list(range(8))
    assert [sum(cost[i] for i in order[k * 2 : (k + 1) * 2]) for k in range(4)] == [31, 25, 25, 15]
    # Ties go to the lowest rank and the lowest pair.
    assert _deal([7] * 8, 4) == [0, 4, 1, 5, 2, 6, 3, 7]


@pytest.mark.parametrize(
    ("padding_free", "replication"), [(False, 1), (True, 2)], ids=["padded", "tensor parallel peers"]
)
def test_a_step_that_cannot_regroup_is_refused(padding_free, replication):
    with pytest.raises(ValueError, match="HALO_SMPO_RANK_BALANCE"):
        reject_unbalanceable(
            SimpleNamespace(padding_free=padding_free), SimpleNamespace(non_dp_replication_factor=replication)
        )
    # The kit row: 8 ranks, EP 8, every rank its own data-parallel slice.
    reject_unbalanceable(SimpleNamespace(padding_free=True), make_parallelism_config(world_size=8, ep_size=8))


def test_the_switch_is_on_unless_zero(monkeypatch):
    monkeypatch.delenv("HALO_SMPO_RANK_BALANCE", raising=False)
    assert smpo_rank_balance() and not smpo_rank_balance_requested()
    monkeypatch.setenv("HALO_SMPO_RANK_BALANCE", "")
    assert smpo_rank_balance() and not smpo_rank_balance_requested()
    monkeypatch.setenv("HALO_SMPO_RANK_BALANCE", "1")
    assert smpo_rank_balance() and smpo_rank_balance_requested()
    monkeypatch.setenv("HALO_SMPO_RANK_BALANCE", "0")
    assert not smpo_rank_balance() and not smpo_rank_balance_requested()


def test_zero_keeps_the_forwards_own_loss_and_a_step_calls_no_regroup(monkeypatch):
    """With the switch ``0`` the trainer does not regroup, ``compute_loss`` never reaches it, and its loss is the
    forward's own, bit for bit."""
    monkeypatch.setenv("HALO_SMPO_RANK_BALANCE", "0")
    apply_nemotron_h_patches()
    model = _model()
    batch = _collate(_rows(model.config.vocab_size)[:PAIRS])
    trainer = smpo_trainer(pad_token_id=PAD, padding_free=True, per_device_train_batch_size=PAIRS, **CLIPPED)
    trainer._segment_markers = segment_markers_for(model.config)
    trainer._rank_balance = rank_balance_applies(trainer.args, trainer.parallelism_config, ranks=WORLD)
    assert trainer._rank_balance is False
    trainer._peft_has_been_casted_to_bf16 = False
    trainer.accelerator = SimpleNamespace(device=torch.device("cpu"))
    monkeypatch.setattr(smpo, "regroup_pairs", lambda *args, **kwargs: pytest.fail("regrouped with the switch off"))
    direct, _, _ = trainer.get_batch_loss_metrics(model, batch, "train")
    assert torch.equal(trainer.compute_loss(model, batch), direct)


@pytest.mark.parametrize("env", [None, "1"], ids=["default", "explicit"])
def test_a_run_with_pairs_to_deal_on_its_own_slice_regroups(monkeypatch, env):
    """The kit row: 8 ranks, EP 8, padding-free, several pairs a rank."""
    monkeypatch.delenv("HALO_SMPO_RANK_BALANCE", raising=False)
    if env is not None:
        monkeypatch.setenv("HALO_SMPO_RANK_BALANCE", env)
    args = SimpleNamespace(padding_free=True, per_device_train_batch_size=4)
    assert rank_balance_applies(args, make_parallelism_config(world_size=8, ep_size=8), ranks=8)


@pytest.mark.parametrize(
    ("padding_free", "replication"), [(False, 1), (True, 2)], ids=["padded", "tensor parallel peers"]
)
def test_a_run_that_cannot_regroup_stays_off_by_default_and_raises_when_asked(monkeypatch, padding_free, replication):
    args = SimpleNamespace(padding_free=padding_free, per_device_train_batch_size=4)
    config = SimpleNamespace(non_dp_replication_factor=replication)
    monkeypatch.delenv("HALO_SMPO_RANK_BALANCE", raising=False)
    assert not rank_balance_applies(args, config, ranks=8)
    monkeypatch.setenv("HALO_SMPO_RANK_BALANCE", "0")
    assert not rank_balance_applies(args, config, ranks=8)
    monkeypatch.setenv("HALO_SMPO_RANK_BALANCE", "1")
    with pytest.raises(ValueError, match="HALO_SMPO_RANK_BALANCE"):
        rank_balance_applies(args, config, ranks=8)


@pytest.mark.parametrize("env", [None, "1"], ids=["default", "explicit"])
@pytest.mark.parametrize(("ranks", "pairs"), [(1, 4), (8, 1)], ids=["one rank", "one pair a rank"])
def test_a_run_with_nothing_to_deal_never_regroups(monkeypatch, env, ranks, pairs):
    """The hidden points 4096 x 1 to 4096 x 3 run batch 1 a rank: the regroup is off, and so is its all-gather."""
    monkeypatch.delenv("HALO_SMPO_RANK_BALANCE", raising=False)
    if env is not None:
        monkeypatch.setenv("HALO_SMPO_RANK_BALANCE", env)
    args = SimpleNamespace(padding_free=True, per_device_train_batch_size=pairs)
    assert not rank_balance_applies(args, make_parallelism_config(world_size=8, ep_size=8), ranks=ranks)


def _one_pair_worker(rank: int) -> None:
    """Even without the construction gate, one pair a rank deals every pair back to a rank of the same load."""
    lengths = [(30, 14, 10), (8, 5, 3), (24, 12, 9), (6, 4, 6)]
    prompt, chosen, rejected = lengths[rank]
    row = {
        "prompt_input_ids": [5] * prompt,
        "chosen_input_ids": [6] * chosen,
        "rejected_input_ids": [7] * rejected,
    }
    local = _collate([row])
    batch, shares = regroup_pairs(local, PAD, ranks=WORLD, rank=rank)
    assert batch is local and shares is None


def test_one_pair_a_rank_is_a_no_op_of_the_regroup_itself():
    run_gloo_ranks(_one_pair_worker, WORLD)


def test_a_clip_bound_is_the_quantile_of_the_original_ranks_tokens_and_nan_for_none():
    shares = PairShares(weight=torch.ones(2), origin=torch.zeros(2, dtype=torch.long), ranks=1, width=4)
    values, origin = torch.tensor([-3.0, -1.0, -2.0, -5.0]), torch.zeros(4, dtype=torch.long)
    valid = torch.tensor([True, True, True, False])
    assert shares.clip_bound(values, valid, 0.5, origin).tolist() == [-2.0] * 4
    assert shares.clip_bound(values, torch.zeros_like(valid), 0.5, origin).isnan().all()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
