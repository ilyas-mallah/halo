#!/usr/bin/env python
"""Offline GRPO's rank balance deals a micro-batch's rows across the data-parallel ranks by attended tokens: the deal
is the same on every rank, loses no row, is exactly what the collator would have built for the rows a rank receives,
leaves the micro-batch the recorder digested alone, and moves the world's loss and gradient only by their summation
order. The setups that cannot use it (a batch of one, TP, CP, PP, the padded path, the off switch) keep the sampler's
rows."""

import os
import random
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from transformers import LlamaConfig, LlamaForCausalLM

import halo.trainers.grpo.offline.rank_balance as rank_balance_module
from halo.data.collators.offline_grpo import REF_PER_TOKEN_LOGPS_COLUMN, OfflineGRPODataCollatorWithPadding
from halo.models.head_transform import IDENTITY_HEAD_TRANSFORM
from halo.trainers.grpo.objective.offline_loss import offline_loss, offline_loss_normalizer
from halo.trainers.grpo.offline.rank_balance import (
    RANK_BALANCE_ENV,
    SPREAD_AFTER_KEY,
    SPREAD_BEFORE_KEY,
    deal_order,
    deal_rows_across_ranks,
    rank_balance_refusal,
    row_cost,
    unbalanceable_keys,
)
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.grpo.offline.unpadded_rows import MIN_SHARE_ENV, UNPADDED_ENV
from halo.trainers.grpo.rounds.microbatch_plan import balanced_partition
from halo.trainers.metrics.world_metrics import WorldMetrics
from scripts.benchmarks.reference.recording import batch_digest
from tests.common.gloo import run_gloo_ranks

VOCAB = 64
ROWS_PER_RANK = 4
GROUP = 4
# The chunked scorer (the unpadded step's head) runs in fp32 whatever the model's dtype, so a float64 model's gradients
# agree with themselves only to about 3e-7 of the largest one (test_offline_grpo_unpadded.py allows 2e-6 across paths).
FP64_MODEL_RTOL = 2e-6
FP32_MODEL_RTOL = 1e-4
# The reduction itself, with no model in the way: offline_loss sums in fp32 (cp_sum_rows), so its value and gradient
# are the sampler step's to fp32 rounding.
REDUCTION_RTOL = 1e-6


def _features(rank: int, nprocs: int, *, with_reference: bool = False, seed: int = 5) -> list[dict]:
    """The rows the sampler hands ``rank``: lengths grow with the rank so the ranks start far apart. Every row tells
    itself apart by its advantage, and its group straddles ranks as the sampler's groups do."""
    generator = torch.Generator().manual_seed(seed + rank)
    scale = 1 + 5 * rank // max(nprocs - 1, 1)
    rows = []
    for index in range(ROWS_PER_RANK):
        prompt = int(torch.randint(2, 6, (1,), generator=generator)) * scale
        completion = int(torch.randint(2, 9, (1,), generator=generator)) * scale
        global_row = rank * ROWS_PER_RANK + index
        row = {
            "prompt_input_ids": torch.randint(1, VOCAB, (prompt,), generator=generator).tolist(),
            "completion_input_ids": torch.randint(1, VOCAB, (completion,), generator=generator).tolist(),
            "group_id": global_row // GROUP,
            "group_size": GROUP,
            "advantage": global_row + 0.25,
        }
        if with_reference:
            row[REF_PER_TOKEN_LOGPS_COLUMN] = (-torch.rand(completion, generator=generator)).tolist()
        rows.append(row)
    return rows


def _collate(features: list[dict]) -> dict:
    return OfflineGRPODataCollatorWithPadding(pad_token_id=0)(features)


def _gathered(value):
    out = [None] * dist.get_world_size()
    dist.all_gather_object(out, value)
    return out


def _row_table(batch: dict) -> dict[float, tuple]:
    """Each row's real tokens and per-row values, keyed by its advantage, padding stripped."""
    prompt, completion = batch["prompt_attention_mask"].bool(), batch["completion_attention_mask"].bool()
    table = {}
    for i in range(batch["advantage"].numel()):
        reference = batch.get(REF_PER_TOKEN_LOGPS_COLUMN)
        table[float(batch["advantage"][i])] = (
            batch["prompt_input_ids"][i][prompt[i]].tolist(),
            batch["completion_input_ids"][i][completion[i]].tolist(),
            int(batch["group_id"][i]),
            int(batch["group_size"][i]),
            None if reference is None else reference[i][completion[i]].tolist(),
        )
    return table


def _tokens(batch: dict) -> int:
    return int(batch["prompt_attention_mask"].sum() + batch["completion_attention_mask"].sum())


def _deal_worker(rank: int, nprocs: int, with_reference: bool) -> None:
    features = _features(rank, nprocs, with_reference=with_reference)
    batch = _collate(features)
    before_copy = {key: value.clone() for key, value in batch.items()}
    digest_before = batch_digest(batch)
    dealt = deal_rows_across_ranks(batch, pad_token_id=0)

    assert dealt.moved
    tokens_before, tokens_after = _gathered(_tokens(batch)), _gathered(_tokens(dealt.batch))
    assert sum(tokens_after) == sum(tokens_before)
    assert dealt.spread.before == pytest.approx(max(tokens_before) / (sum(tokens_before) / nprocs))
    assert dealt.spread.after == pytest.approx(max(tokens_after) / (sum(tokens_after) / nprocs))
    assert dealt.spread.before > 1.5 and dealt.spread.after < 1.15, (tokens_before, tokens_after)
    assert len(set(_gathered((dealt.spread.before, dealt.spread.after)))) == 1, "ranks computed different deals"

    # The micro-batch the recorder digested is the sampler's: neither the dict nor a tensor of it was written.
    assert dealt.batch is not batch
    assert batch_digest(batch) == digest_before
    assert all(torch.equal(batch[key], before_copy[key]) for key in before_copy)

    # No row is lost, duplicated or changed: group, size, advantage, tokens and references travel with it.
    original = {k: v for table in _gathered(_row_table(batch)) for k, v in table.items()}
    received = _gathered(_row_table(dealt.batch))
    flat = {k: v for table in received for k, v in table.items()}
    assert [len(table) for table in received] == [ROWS_PER_RANK] * nprocs, "a rank's row count changed"
    assert len(flat) == nprocs * ROWS_PER_RANK and flat == original
    assert any(set(table) != set(_row_table(batch)) for table in received), "no row left its rank"
    assert len({row[2] for table in received for row in table.values()}) > 1

    # The dealt batch is the one the collator builds for the rows the rank received, bit for bit: padding trimmed to
    # the rank's own widest rows, pad token and zero mask elsewhere.
    by_advantage = {f["advantage"]: f for rows in _gathered(features) for f in rows}
    mine = [by_advantage[advantage] for advantage in dealt.batch["advantage"].tolist()]
    expected = _collate(mine)
    assert set(expected) == set(dealt.batch)
    for key, value in expected.items():
        assert value.dtype == dealt.batch[key].dtype and torch.equal(value, dealt.batch[key]), key


@pytest.mark.parametrize("with_reference", [False, True])
@pytest.mark.parametrize("nprocs", [2, 4])
def test_every_rank_computes_the_same_deal_that_loses_no_row_and_equals_the_collators_batch(nprocs, with_reference):
    run_gloo_ranks(_deal_worker, nprocs, nprocs, with_reference)


def _identical_rows_worker(rank: int) -> None:
    batch = _collate(_features(0, 2))
    dealt = deal_rows_across_ranks(batch, pad_token_id=0)
    assert not dealt.moved and dealt.batch is batch and dealt.spread.after == dealt.spread.before == 1.0


def test_ranks_that_hold_equal_rows_keep_them_and_the_batch_itself_comes_back():
    run_gloo_ranks(_identical_rows_worker, 2)


def _padding_guard_worker(rank: int) -> None:
    batch = _collate(_features(rank, 2))
    kept = deal_rows_across_ranks(batch, pad_token_id=0, min_padded_share=0.999)
    assert not kept.moved and kept.batch is batch
    assert deal_rows_across_ranks(batch, pad_token_id=0, min_padded_share=0.0).moved


def test_a_deal_that_would_leave_a_rank_too_dense_for_the_unpadded_step_is_not_made():
    run_gloo_ranks(_padding_guard_worker, 2)


# ----- the world's loss and gradient -----


def _model(dtype: torch.dtype) -> LlamaForCausalLM:
    config = LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
    )
    config._attn_implementation = "sdpa"
    torch.manual_seed(0)
    return LlamaForCausalLM(config).to(dtype)


def _trainer(model, loss_type: str, rank: int, world: int, rows: int = ROWS_PER_RANK) -> OfflineGRPOTrainer:
    trainer = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
    trainer.model = model
    trainer.accelerator = SimpleNamespace(unwrap_model=lambda m: m, device=torch.device("cpu"))
    trainer.parallelism_config = SimpleNamespace(
        is_cp_mode=False,
        is_pp_mode=False,
        is_tp_mode=False,
        is_expert_tp_mode=False,
        data_parallel_size=world,
        get_data_parallel_rank=lambda: rank,
    )
    trainer._dataset_presharded = False
    trainer.args = SimpleNamespace(
        policy_gradient_formulation="reinforce", per_device_train_batch_size=rows, per_device_eval_batch_size=1
    )
    trainer._pp_runner = None
    trainer._use_chunked_grpo_logprobs = True
    trainer.temperature = 1.0
    trainer.beta = 0.0
    trainer.min_log_prob = None
    trainer.loss_type = loss_type
    trainer.max_completion_length = 64
    trainer.padding_value = 0
    trainer._sign_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}
    trainer._head_transform = lambda _model: IDENTITY_HEAD_TRANSFORM
    # sdpa reads its documents off position_ids, which the model-level refusal (a varlen kernel only) does not allow.
    trainer._unpadded_reason = None
    trainer._peft_has_been_casted_to_bf16 = False
    return trainer


def _world_step(features, rank: int, world: int, dtype, loss_type: str, balance: bool):
    """One optimizer step as the kit runs it: this rank's rows, the step's denominator the mean over ranks of the
    sampler's batches' (``_get_num_items_in_batch``), FSDP's mean of the gradients."""
    os.environ[RANK_BALANCE_ENV] = "1" if balance else "0"
    os.environ[UNPADDED_ENV] = "1"
    os.environ[MIN_SHARE_ENV] = "0.1"
    model = _model(dtype)
    trainer = _trainer(model, loss_type, rank, world)
    batch = _collate(features)
    normalizer = offline_loss_normalizer(
        batch["completion_attention_mask"].sum(dim=1, dtype=torch.float32),
        batch["group_size"],
        loss_type=loss_type,
        max_completion_length=trainer.max_completion_length,
    )
    dist.all_reduce(normalizer)
    normalizer = normalizer / world
    calls = []
    original_packed = trainer._packed_hidden_state
    trainer._packed_hidden_state = lambda unwrapped, rows: (
        calls.append(tuple(rows.input_ids.shape)) or original_packed(unwrapped, rows)
    )
    loss = trainer.compute_loss(model, batch, num_items_in_batch=normalizer)
    loss.backward()
    flat = torch.cat([p.grad.reshape(-1) for p in model.parameters()])
    dist.all_reduce(flat)
    logged = loss.detach().clone()
    dist.all_reduce(logged)
    return (logged / world).item(), flat / world, calls, trainer


def _objective_worker(rank: int, world: int, dtype_name: str, loss_type: str, rtol: float) -> None:
    dtype = getattr(torch, dtype_name)
    features = _features(rank, world)
    plain_loss, plain_grads, plain_calls, _ = _world_step(features, rank, world, dtype, loss_type, balance=False)
    loss, grads, calls, trainer = _world_step(features, rank, world, dtype, loss_type, balance=True)

    real_plain = sum(len(f["prompt_input_ids"]) + len(f["completion_input_ids"]) for f in features)
    assert plain_calls == [(1, real_plain)]
    assert len(calls) == 1 and calls[0][0] == 1, "the backbone runs one varlen row of the real tokens"
    # The backbone sees the real tokens of the rows the rank received and no pad.
    after = _gathered(calls[0][1])
    assert sum(after) == sum(_gathered(real_plain))
    assert max(after) < max(_gathered(real_plain)), "the heaviest rank did not get lighter"
    assert trainer._rank_balance_state == ""
    logged = trainer._drain_rank_balance_metrics()
    assert logged[SPREAD_AFTER_KEY] < logged[SPREAD_BEFORE_KEY]

    assert abs(plain_loss) > 1e-4, "a vanishing loss compares nothing"
    assert loss == pytest.approx(plain_loss, rel=rtol)
    scale = plain_grads.abs().max()
    assert scale > 1e-6
    assert (grads - plain_grads).abs().max() / scale <= rtol, (grads - plain_grads).abs().max() / scale


@pytest.mark.parametrize("loss_type", ["dapo", "grpo", "dr_grpo"])
@pytest.mark.parametrize("nprocs", [2, 4])
def test_the_dealt_step_has_the_sampler_rows_loss_and_gradient_in_float64(nprocs, loss_type):
    run_gloo_ranks(_objective_worker, nprocs, nprocs, "float64", loss_type, FP64_MODEL_RTOL)


@pytest.mark.parametrize("loss_type", ["dapo", "grpo"])
def test_the_dealt_step_has_the_sampler_rows_loss_and_gradient_in_float32(loss_type):
    run_gloo_ranks(_objective_worker, 4, 4, "float32", loss_type, FP32_MODEL_RTOL)


def _reduction_step(features, rank: int, world: int, loss_type: str, theta: torch.Tensor, balance_rows):
    """The step's reduction on a float64 function of the rows' tokens alone, so nothing but the reduction is compared:
    per-token objective ``-theta[token] * advantage``, the step's denominator the mean over ranks of the sampler's
    batches', the rank's loss from :func:`offline_loss`, gradients and logged loss averaged over ranks."""
    batch = _collate(features)
    maximum = 64
    normalizer = offline_loss_normalizer(
        batch["completion_attention_mask"].sum(dim=1, dtype=torch.float32),
        batch["group_size"],
        loss_type=loss_type,
        max_completion_length=maximum,
    )
    dist.all_reduce(normalizer)
    normalizer = normalizer / world
    if balance_rows:
        batch = deal_rows_across_ranks(batch, pad_token_id=0).batch
    param = theta.clone().requires_grad_(True)
    per_token = -(param[batch["completion_input_ids"]] * batch["advantage"].double().unsqueeze(1))
    loss = offline_loss(
        per_token,
        batch["completion_attention_mask"],
        batch["group_size"],
        loss_type=loss_type,
        max_completion_length=maximum,
        normalizer=normalizer,
    )
    loss.backward()
    grad = param.grad.clone()
    dist.all_reduce(grad)
    logged = loss.detach().clone()
    dist.all_reduce(logged)
    return (logged / world).item(), grad / world


def _reduction_worker(rank: int, world: int, loss_type: str) -> None:
    features = _features(rank, world)
    theta = torch.randn(VOCAB, dtype=torch.float64, generator=torch.Generator().manual_seed(11))
    plain_loss, plain_grad = _reduction_step(features, rank, world, loss_type, theta, balance_rows=False)
    loss, grad = _reduction_step(features, rank, world, loss_type, theta, balance_rows=True)
    assert abs(plain_loss) > 1e-3 and plain_grad.abs().max() > 1e-3, "a vanishing loss compares nothing"
    assert loss == pytest.approx(plain_loss, rel=REDUCTION_RTOL), (rank, loss, plain_loss, loss - plain_loss)
    assert (grad - plain_grad).abs().max() <= REDUCTION_RTOL * plain_grad.abs().max()
    # And it is the global token-weighted objective: every row's weight is its own ``1/group_size`` over the step's
    # denominator, whichever rank trains it.
    rows = [f for fs in _gathered(features) for f in fs]
    weights = [1.0 / f["group_size"] for f in rows]
    numerator = sum(
        -w * f["advantage"] * theta[torch.tensor(f["completion_input_ids"])].sum().item()
        for w, f in zip(weights, rows, strict=True)
    )
    if loss_type == "dapo":
        denominator = sum(w * len(f["completion_input_ids"]) for w, f in zip(weights, rows, strict=True))
    elif loss_type == "dr_grpo":
        denominator = sum(weights) * 64
    else:
        return  # grpo averages each row over its own tokens first, which the dapo form below does not state
    assert loss == pytest.approx(numerator / denominator, rel=1e-5)


@pytest.mark.parametrize("loss_type", ["dapo", "grpo", "dr_grpo"])
@pytest.mark.parametrize("nprocs", [2, 3, 4])
def test_the_reduction_of_the_dealt_step_is_the_sampler_steps_to_fp32_rounding(nprocs, loss_type):
    run_gloo_ranks(_reduction_worker, nprocs, nprocs, loss_type)


# ----- the deal and its refusals -----


def test_the_deal_gives_each_rank_its_share_and_keeps_every_row():
    rng = random.Random(0)
    for ranks in (2, 4, 8):
        for _ in range(50):
            costs = [rng.randint(60, 1500) * 64 for _ in range(ranks * 8)]
            order = deal_order(costs, ranks)
            assert sorted(order) == list(range(len(costs)))
            shares = [order[r * 8 : (r + 1) * 8] for r in range(ranks)]
            assert all(rows == sorted(rows) for rows in shares)
            loads = [sum(costs[row] for row in rows) for rows in shares]
            greedy = [sum(costs[row] for row in rows) for rows in balanced_partition(costs, ranks, capacity=8)]
            assert max(loads) <= max(greedy), "the swaps made the greedy deal worse"
            assert deal_order(costs, ranks) == order, "the deal is a pure function of the costs"


def test_a_swap_between_the_heaviest_rank_and_another_beats_the_greedy_deal():
    costs = [8, 7, 6, 5, 4, 3, 2, 1] + [0] * 0
    greedy = [sum(costs[r] for r in rows) for rows in balanced_partition(costs, 2, capacity=4)]
    order = deal_order(costs, 2)
    refined = [sum(costs[r] for r in order[:4]), sum(costs[r] for r in order[4:])]
    assert max(refined) <= max(greedy) and sorted(refined) == [18, 18]
    with pytest.raises(ValueError, match="equal shares"):
        deal_order([1, 2, 3], 2)


def test_a_row_costs_its_tokens_and_a_weighted_square_of_them():
    assert row_cost(10, 20) == 30 * 64
    assert row_cost(10, 20, attention_weight=0.01) == round(64 * (30 + 0.01 * 900))


def test_a_batch_that_carries_a_tensor_the_deal_does_not_move_is_named():
    batch = _collate(_features(0, 2))
    assert unbalanceable_keys(batch) == []
    assert unbalanceable_keys(batch | {"pixel_values": torch.zeros(4, 3)}) == ["pixel_values"]
    assert unbalanceable_keys(batch | {"note": "text", "scalar": torch.tensor(1.0)}) == []


_PLAIN = {"is_pp_mode": False, "is_cp_mode": False, "is_tp_mode": False, "is_expert_tp_mode": False}
_EIGHT = {"pp": False, "data_parallel_ranks": 8, "world_size": 8}


@pytest.mark.parametrize(
    ("config", "kwargs", "match"),
    [
        ({}, {"world_size": 1}, "one rank"),
        ({}, {"pp": True}, "pipeline"),
        ({"is_cp_mode": True}, {}, "context"),
        ({"is_tp_mode": True}, {}, "tensor-parallel"),
        ({"is_expert_tp_mode": True}, {}, "tensor-parallel"),
        ({}, {"data_parallel_ranks": 4}, "share rows"),
    ],
)
def test_a_setup_where_ranks_share_rows_or_run_another_schedule_keeps_the_samplers_rows(config, kwargs, match):
    assert match in rank_balance_refusal(SimpleNamespace(**(_PLAIN | config)), **(_EIGHT | kwargs))
    assert rank_balance_refusal(SimpleNamespace(**_PLAIN), **_EIGHT) is None


def _single(monkeypatch, *, rows: int = ROWS_PER_RANK, env: str = "1", world: int = 8):
    monkeypatch.setenv(RANK_BALANCE_ENV, env)
    monkeypatch.setenv(UNPADDED_ENV, "1")
    monkeypatch.setattr(rank_balance_module, "get_global_world_size", lambda: world)
    model = _model(torch.float32)
    trainer = _trainer(model, "dapo", 0, world, rows)
    return trainer, _collate(_features(0, 2))


def test_a_batch_of_one_row_keeps_the_unpadded_refusal_and_the_sampler_batch(monkeypatch):
    trainer, batch = _single(monkeypatch, rows=1)
    del trainer._unpadded_reason
    assert trainer._rank_balanced(batch) is batch
    assert "no pads" in trainer._rank_balance_state


def test_the_off_switch_evaluation_and_the_padded_path_keep_the_samplers_rows(monkeypatch):
    trainer, batch = _single(monkeypatch, env="0")
    assert trainer._rank_balanced(batch) is batch and RANK_BALANCE_ENV in trainer._rank_balance_state
    trainer, batch = _single(monkeypatch)
    monkeypatch.setenv(UNPADDED_ENV, "0")
    assert trainer._rank_balanced(batch) is batch
    assert "unpadded step is not in use" in trainer._rank_balance_state
    trainer, batch = _single(monkeypatch)
    trainer.model.eval()
    assert trainer._rank_balanced(batch) is batch and trainer._rank_balance_state is None
    trainer, batch = _single(monkeypatch)
    trainer._use_chunked_grpo_logprobs = False
    assert trainer._rank_balanced(batch) is batch and trainer._rank_balance_state


def test_one_rank_has_nothing_to_deal_and_says_so(monkeypatch):
    trainer, batch = _single(monkeypatch, world=1)
    assert trainer._rank_balanced(batch) is batch and trainer._rank_balance_state is None


def test_the_spread_metrics_are_the_mean_since_the_last_log_and_empty_when_nothing_was_dealt(monkeypatch):
    trainer, _ = _single(monkeypatch)
    assert trainer._drain_rank_balance_metrics() == {}
    trainer._rank_balance_values = {SPREAD_BEFORE_KEY: [1.2, 1.4], SPREAD_AFTER_KEY: [1.0, 1.02]}
    assert trainer._drain_rank_balance_metrics() == pytest.approx({SPREAD_BEFORE_KEY: 1.3, SPREAD_AFTER_KEY: 1.01})
    assert trainer._drain_rank_balance_metrics() == {}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
