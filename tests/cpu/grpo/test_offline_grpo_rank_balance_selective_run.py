#!/usr/bin/env python
"""The selective checkpoint's gate on the rows the rank balance deals, on the stack run's own numbers. Two parts.

The recorded series: the widest rank's real tokens at each of the 100 steps of the Modal stack run (the sampler's, from
``test_offline_grpo_selective_checkpoint_run``) and the same steps after the deal of each step's 64 rows (``deal_order``
over the row's rows of ``rank_balance_census.py``, 4,645 tokens at the widest step against 6,543), through the real
budget with the stack run's allocator numbers: the dealt widest rank fits more steps.

The real run: ``OfflineGRPOTrainer.train()`` on tiny Glimmer in two gloo ranks over the same recorded rows (the first 96
groups, lengths cut to an eighth and the budget's bytes a token multiplied by ten), once with the rank balance on and
once off. Each step's choice counts what the backbone is then given, the deal lowers the widest rank every step, and
the dealt run takes the selective checkpoint on more steps."""

import functools
import json
import os
from unittest import mock

import pytest
import torch
import torch.distributed as dist
from datasets import Dataset

import halo.distributed.fsdp as fsdp
from halo.distributed.mesh import build_dp_mesh
from halo.distributed.parallelism_config import ParallelismConfig
from halo.models.gradient_checkpointing_plan import plan_layers
from halo.trainers.grpo.offline import selective_checkpoint_budget as budget_module
from halo.trainers.grpo.offline import unpadded_rows
from halo.trainers.grpo.offline.rank_balance import RANK_BALANCE_ENV
from halo.trainers.grpo.offline.selective_checkpoint_budget import BUDGET_FRACTION, CARD_SHARE_ENV, StockStep
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.grpo.offline.unpadded_rows import MIN_SHARE_ENV, UNPADDED_ENV
from tests.common.gloo import run_gloo_ranks
from tests.common.offline_grpo import OFFLINE_TEXT_WORDS, make_offline_tokenizer, offline_grpo_config
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model
from tests.cpu.grpo.test_offline_grpo_selective_checkpoint_run import (
    CARD,
    GLIMMER_LAYERS,
    GLIMMER_RETAINED_PER_TOKEN,
    GRADIENTS,
    HELD_AT_BEGIN,
    MEASURED_FROM_STEP,
    NON_TORCH,
    RECORDED_WIDEST_RANK,
    RUN_CARD_SHARE,
    STOCK_PEAK,
    _planner_budget,
    _RunAllocator,
)

# The widest rank's real tokens after the deal at each of the 100 steps, from the row's 8192 rows in the sampler's order:
# ``deal_order`` of each step's 64 rows over 8 ranks (tokens a row, 64 units a token), the heaviest rank's sum.
RECORDED_DEALT_WIDEST_RANK = (
    4234, 4331, 4100, 4466, 4123, 4191, 3554, 3630, 4068, 4087,
    4259, 4137, 4308, 4049, 4165, 4015, 3519, 3871, 4248, 3734,
    3920, 4441, 4119, 3925, 4079, 3666, 3957, 3672, 4121, 4272,
    3671, 3894, 4083, 3724, 4102, 3486, 3957, 3856, 3842, 4222,
    3975, 4284, 4393, 4036, 4364, 4642, 3952, 4073, 3868, 4004,
    4094, 4088, 4201, 4034, 3946, 4348, 3774, 4104, 3795, 4448,
    4448, 3924, 4212, 4220, 3812, 4224, 4175, 3994, 4092, 3826,
    3699, 4073, 3712, 3726, 3801, 4593, 4371, 3710, 3764, 4102,
    4457, 4199, 3918, 4019, 3976, 4253, 4645, 3870, 4240, 4157,
    3839, 4121, 4273, 3961, 3911, 3798, 4291, 3390, 4344, 4104,
)  # fmt: skip

RECORDED_GROUPS = (
    62, 157, 392, 371, 291,
    142, 854, 722, 556, 626,
    65, 173, 364, 715, 512,
    118, 242, 699, 517, 470,
    292, 23, 91, 120, 120,
    59, 444, 449, 295, 244,
    142, 1026, 574, 760, 764,
    148, 433, 84, 555, 158,
    146, 166, 870, 848, 465,
    131, 80, 432, 54, 258,
    51, 17, 271, 346, 70,
    169, 229, 115, 404, 252,
    138, 141, 238, 32, 490,
    130, 532, 461, 279, 426,
    70, 156, 490, 463, 510,
    512, 37, 418, 267, 484,
    512, 316, 116, 25, 369,
    55, 39, 388, 124, 96,
    149, 818, 826, 849, 819,
    263, 503, 143, 152, 264,
    57, 134, 433, 371, 442,
    340, 311, 278, 156, 30,
    119, 212, 411, 344, 329,
    99, 413, 41, 570, 48,
    54, 168, 54, 276, 459,
    64, 141, 81, 168, 56,
    59, 103, 411, 737, 324,
    133, 147, 49, 721, 233,
    62, 145, 560, 438, 348,
    63, 149, 401, 444, 213,
    512, 26, 270, 124, 380,
    307, 55, 304, 158, 66,
    95, 815, 333, 954, 760,
    117, 235, 253, 321, 333,
    58, 147, 228, 371, 420,
    125, 186, 884, 802, 756,
    127, 547, 654, 624, 347,
    55, 100, 406, 377, 129,
    64, 264, 541, 340, 215,
    72, 82, 376, 186, 532,
    56, 416, 696, 526, 834,
    60, 405, 466, 299, 419,
    70, 75, 243, 386, 127,
    190, 377, 399, 306, 388,
    77, 199, 325, 245, 160,
    62, 107, 463, 185, 243,
    137, 243, 776, 703, 583,
    56, 341, 105, 359, 306,
    60, 171, 189, 62, 154,
    63, 407, 370, 330, 448,
    61, 82, 87, 154, 426,
    119, 1034, 877, 791, 816,
    62, 73, 623, 452, 348,
    465, 34, 430, 191, 354,
    137, 176, 399, 526, 583,
    65, 499, 248, 829, 248,
    260, 145, 467, 379, 375,
    56, 92, 192, 476, 205,
    119, 37, 669, 763, 619,
    512, 16, 128, 75, 95,
    72, 99, 248, 167, 236,
    149, 724, 453, 737, 451,
    122, 150, 610, 547, 580,
    405, 354, 133, 37, 20,
    151, 275, 515, 788, 551,
    159, 299, 168, 329, 91,
    112, 207, 456, 424, 475,
    60, 196, 203, 170, 183,
    64, 110, 476, 163, 190,
    340, 479, 338, 217, 341,
    512, 15, 122, 97, 203,
    66, 174, 230, 324, 449,
    512, 484, 76, 275, 333,
    67, 144, 728, 590, 327,
    161, 897, 875, 842, 310,
    115, 84, 111, 281, 113,
    58, 110, 378, 559, 526,
    141, 373, 792, 877, 610,
    421, 88, 334, 441, 394,
    57, 77, 456, 242, 53,
    162, 365, 950, 790, 711,
    113, 250, 447, 206, 105,
    125, 719, 749, 628, 751,
    512, 492, 251, 99, 59,
    132, 599, 313, 777, 676,
    128, 99, 420, 164, 165,
    512, 468, 457, 175, 196,
    139, 618, 814, 823, 804,
    56, 288, 160, 344, 413,
    54, 315, 528, 650, 73,
    104, 196, 880, 871, 892,
    461, 349, 499, 544, 308,
    56, 83, 600, 340, 263,
    58, 124, 191, 242, 261,
    512, 363, 313, 487, 407,
    512, 37, 471, 493, 196,
)  # fmt: skip

# The recorded rows' lengths: each group is the prompt's tokens and its four completions' tokens, the first 96 groups of
# the row's 8192 rows.
STEPS = 24
LENGTH_DIVISOR = 8
# The bytes a token of the layers keep, at the multiple of Glimmer's that puts the recorded rows' widest ranks at the
# gate's edge on these 2 ranks (an eighth of the tokens, so ten times the bytes a token reads as 1.25 times the row's).
BYTES_MULTIPLE = 10
GLOO_TIMEOUT_S = 300


def _fits_series(widest: tuple[int, ...] | list[int], card_share: float = RUN_CARD_SHARE) -> list[bool]:
    """The policy of each step by the budget's arithmetic through the real ``choose``, a stock step the reference."""
    budget = _planner_budget()
    budget.card_share = card_share
    chosen = []
    for step, tokens in enumerate(widest, start=1):
        chosen.append(budget.choose(tokens))
        if step == 1 or not chosen[-1]:
            budget.stock = StockStep(tokens, HELD_AT_BEGIN, HELD_AT_BEGIN + GRADIENTS, STOCK_PEAK, NON_TORCH)
    return chosen


# Steps 6 to 100 that take the selective checkpoint at the card share, of the 95 measured: (sampler's widest rank, dealt).
RECORDED_WINDOW_COUNTS = {0.93: (92, 95), 0.90: (84, 95), 0.88: (47, 94)}


@pytest.mark.parametrize("card_share", sorted(RECORDED_WINDOW_COUNTS, reverse=True))
def test_the_dealt_widest_rank_of_the_recorded_run_fits_more_steps(monkeypatch, card_share):
    monkeypatch.setattr(budget_module, "rank_max", lambda values: list(values))
    assert len(RECORDED_DEALT_WIDEST_RANK) == len(RECORDED_WIDEST_RANK) == 100
    assert max(RECORDED_WIDEST_RANK) == 6543 and max(RECORDED_DEALT_WIDEST_RANK) == 4645, "the census's two numbers"
    assert all(a <= b for a, b in zip(RECORDED_DEALT_WIDEST_RANK, RECORDED_WIDEST_RANK, strict=True))
    sampled = _fits_series(RECORDED_WIDEST_RANK, card_share)
    dealt = _fits_series(RECORDED_DEALT_WIDEST_RANK, card_share)
    window = slice(MEASURED_FROM_STEP - 1, None)
    counts = (sum(sampled[window]), sum(dealt[window]))
    print(
        f"recorded series, card share {card_share}: steps 6 to 100 selective, sampler {counts[0]}, dealt {counts[1]} of 95"
    )
    assert counts == RECORDED_WINDOW_COUNTS[card_share]
    if card_share >= 0.90:
        assert counts[1] == 95, "every measured step takes the selective checkpoint on the dealt rows"
    assert not dealt[0], "step 1 has no stock reading"
    assert [step for step, ok in enumerate(sampled, start=1) if not ok][:2] == [1, 2]


def test_the_default_card_share_is_the_measured_runs_and_takes_94_of_95_steps_on_the_dealt_rows(monkeypatch):
    """The shipped default is the share the Modal run ran at: with the deal it takes 94 of the 95 measured steps."""
    monkeypatch.setattr(budget_module, "rank_max", lambda values: list(values))
    assert BUDGET_FRACTION == 0.88
    dealt = _fits_series(RECORDED_DEALT_WIDEST_RANK, BUDGET_FRACTION)
    assert sum(dealt[MEASURED_FROM_STEP - 1 :]) == RECORDED_WINDOW_COUNTS[BUDGET_FRACTION][1] == 94


def _recorded_dataset() -> Dataset:
    """The recorded groups as text of the offline tokenizer's words, lengths cut to an eighth (a row is at least one
    token each of prompt and completion)."""
    rows = []
    for index in range(0, len(RECORDED_GROUPS), 5):
        prompt, *completions = RECORDED_GROUPS[index : index + 5]
        words = [
            OFFLINE_TEXT_WORDS[(index // 5 + k) % len(OFFLINE_TEXT_WORDS)] for k in range(len(OFFLINE_TEXT_WORDS))
        ]

        def text(count: int, words=words) -> str:
            return " ".join(words[k % len(words)] for k in range(max(1, round(count / LENGTH_DIVISOR))))

        rows.append(
            {"prompt": text(prompt), "completions": [text(c) for c in completions], "rewards": [1.0, 0.5, -0.5, -1.0]}
        )
    return Dataset.from_list(rows)


def _tokens(batch: dict) -> int:
    return int(batch["prompt_attention_mask"].sum() + batch["completion_attention_mask"].sum())


def _train_arm(output_dir: str, balance: bool) -> dict:
    """One real ``train()`` of this rank. Returns what the step chose on, what the backbone was given, and the history."""
    os.environ[RANK_BALANCE_ENV] = "1" if balance else "0"
    os.environ[UNPADDED_ENV] = "1"
    os.environ[CARD_SHARE_ENV] = str(RUN_CARD_SHARE)
    os.environ[MIN_SHARE_ENV] = "0"
    allocator = _RunAllocator()
    tokenizer = make_offline_tokenizer()
    with (
        mock.patch.object(fsdp, "build_dp_mesh", functools.partial(build_dp_mesh, device_type="cpu")),
        mock.patch.object(unpadded_rows, "reject_unpackable_model", lambda model, attn_impl: None),
        mock.patch.object(budget_module, "CUDA_MEMORY", allocator.reader()),
        mock.patch.object(budget_module, "_device_total_bytes", lambda: CARD),
    ):
        torch.manual_seed(0)
        model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"], tokenizer).float()
        args = offline_grpo_config(
            output_dir,
            steps=STEPS,
            save_steps=STEPS,
            seed=0,
            kl_beta=0.0,
            learning_rate=0.0,
            sequence_length=256,
            evaluate=False,
            save=False,
            loss_type="dapo",
            per_device_train_batch_size=8,
            gradient_accumulation_steps=1,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            use_chunked_grpo_logprobs=True,
            use_cpu=True,
            bf16=False,
        )
        trainer = OfflineGRPOTrainer(
            model=model,
            args=args,
            train_dataset=_recorded_dataset(),
            processing_class=tokenizer,
            parallelism_config=ParallelismConfig(),
            moe_balancing="none",
            resume_checkpoint=None,
        )
        allocator.model = trainer.model
        budget = trainer._selective_checkpoint
        assert budget is not None
        # The tiny model's depth and width stand in for Glimmer's in the memory arithmetic only.
        budget.num_layers = GLIMMER_LAYERS
        budget.retained_per_token = GLIMMER_RETAINED_PER_TOKEN * BYTES_MULTIPLE
        chosen_on, given = [], []
        choose = budget.choose
        budget.choose = lambda tokens: chosen_on.append(tokens) or choose(tokens)
        inner = trainer._compute_loss_inner
        trainer._compute_loss_inner = lambda m, inputs, normalizer=None: given.append(_tokens(inputs)) or inner(
            m, inputs, normalizer
        )
        trainer.model.eval()  # as a checkpoint loaded for training is, until its first training step
        trainer.train()
        return {
            "chosen": chosen_on,
            "given": given,
            "history": [chosen for chosen, _ in budget.history],
            "reasons": [kind for _, kind in budget.history],
            "state": trainer._rank_balance_state,
            "layers": len(plan_layers(trainer.model)),
        }


def _expected_policies(widest_by_rank: list[list[int]]) -> list[bool]:
    """The world's policy of each step by arithmetic alone: every rank's verdict on its own tokens against its own last
    stock step, all must fit, a stock step becomes every rank's reference."""
    policies, reference = [], None
    for step in range(len(widest_by_rank[0])):
        tokens = [series[step] for series in widest_by_rank]
        if reference is None:
            policies.append(False)
            reference = tokens
            continue
        fits = []
        for mine, ref in zip(tokens, reference, strict=True):
            activations = (STOCK_PEAK - HELD_AT_BEGIN - GRADIENTS) * max(1.0, mine / ref)
            predicted = HELD_AT_BEGIN + GRADIENTS + int(activations)
            predicted += GLIMMER_LAYERS * GLIMMER_RETAINED_PER_TOKEN * BYTES_MULTIPLE * mine
            fits.append(predicted <= int(CARD * RUN_CARD_SHARE) - NON_TORCH)
        policies.append(all(fits))
        if not all(fits):
            reference = tokens
    return policies


def _real_run_worker(rank: int, root: str) -> None:
    results = {}
    for name, balance in (("sampler", False), ("dealt", True)):
        mine = _train_arm(os.path.join(root, name, str(rank)), balance)
        everyone = [None] * dist.get_world_size()
        dist.all_gather_object(everyone, mine)
        results[name] = everyone
    for name, ranks in results.items():
        for entry in ranks:
            assert len(entry["chosen"]) == len(entry["given"]) == len(entry["history"]) == STEPS, name
            assert entry["chosen"] == entry["given"], f"{name}: the choice counted other rows than the backbone got"
        assert ranks[0]["history"] == ranks[1]["history"], "the ranks took different policies"
        expected = _expected_policies([entry["chosen"] for entry in ranks])
        assert ranks[0]["history"] == expected, f"{name}: the gate's verdicts are not the arithmetic's"
    assert results["dealt"][0]["state"] == "" and "HALO_OFFLINE_RANK_BALANCE" in results["sampler"][0]["state"]
    widest = {name: [max(e["chosen"][s] for e in ranks) for s in range(STEPS)] for name, ranks in results.items()}
    assert all(d <= s for d, s in zip(widest["dealt"], widest["sampler"], strict=True))
    assert any(d < s for d, s in zip(widest["dealt"], widest["sampler"], strict=True)), "the deal moved nothing"
    # The same tokens go through the world either way: the deal moves rows, it does not drop or add any.
    totals = {name: [sum(e["given"][s] for e in ranks) for s in range(STEPS)] for name, ranks in results.items()}
    assert totals["dealt"] == totals["sampler"]
    selective = {name: sum(ranks[0]["history"]) for name, ranks in results.items()}
    if rank == 0:
        summary = {
            "steps": STEPS,
            "selective_steps": selective,
            "widest_rank_tokens_sampler": widest["sampler"],
            "widest_rank_tokens_dealt": widest["dealt"],
            "policies_sampler": [int(x) for x in results["sampler"][0]["history"]],
            "policies_dealt": [int(x) for x in results["dealt"][0]["history"]],
        }
        with open(os.path.join(root, "summary.json"), "w") as out:
            json.dump(summary, out)
    assert selective["dealt"] > selective["sampler"], selective


def test_the_real_trainer_takes_the_selective_checkpoint_on_more_steps_when_the_rows_are_dealt(tmp_path):
    run_gloo_ranks(_real_run_worker, 2, str(tmp_path))
    summary = json.loads((tmp_path / "summary.json").read_text())
    print("real trainer, 2 gloo ranks:", json.dumps(summary))
    assert summary["selective_steps"] == {"sampler": 10, "dealt": 20}, "of 24 steps, the first having no reading"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
