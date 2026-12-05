#!/usr/bin/env python
"""The selective checkpoint engages in the offline GRPO run it was built for. The first Modal run of the stack (Glimmer
30B, 4096x8, 8 H200) ran it on 0 of 95 steps: its gate asked a 0.84 reserved-to-allocated ratio of the stock step, 105.21
reserved over 88.77 allocated GiB, to scale a budget the retained set (31.6 GiB at the first step's 4,934 tokens) could not
fit under at any of the row's step widths. This runs the real trainer constructor and the real train loop on tiny
Glimmer, with the allocator readings and the per-step widest-rank token counts of that run, and checks which step takes
which policy, that the layers really replay through the selective function, that loss gradients equal the stock run's, and
that no stock reading missing at step 3 can pass in silence."""

import datetime

import pytest
import torch
from datasets import Dataset
from transformers import TrainerCallback

from halo.callbacks.gradient_checkpointing_plan import MemoryReader
from halo.distributed.parallelism_config import ParallelismConfig
from halo.models.gradient_checkpointing_plan import plan_layers
from halo.models.selective_checkpoint import is_selective
from halo.trainers.grpo.offline import selective_checkpoint_budget as budget_module
from halo.trainers.grpo.offline import unpadded_rows
from halo.trainers.grpo.offline.selective_checkpoint_budget import (
    GIB,
    MARGIN_CAP,
    SELECTIVE_ENV,
    SelectiveCheckpointBudget,
    StockStep,
)
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.gloo import run_gloo_ranks
from tests.common.offline_grpo import OFFLINE_WORDS, make_offline_tokenizer, offline_grpo_config
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

# The widest rank's real backbone tokens at each of the 100 steps of the stack run's rows (``rank_batches`` of the row's
# 8 rows a rank in the collator's order, prompt plus completion tokens): step 1 is the 4,934 its log line states.
RECORDED_WIDEST_RANK = (
    4934, 5571, 5278, 5593, 4760, 5313, 4444, 4280, 4795, 5181,
    5386, 5171, 5010, 4915, 4942, 4766, 4194, 5829, 5145, 4840,
    4328, 5552, 5300, 4454, 4717, 4838, 4425, 4514, 5163, 4727,
    4294, 5335, 5142, 5072, 5070, 4796, 4996, 4954, 4464, 5115,
    4595, 5239, 5164, 4524, 5460, 5363, 4451, 5365, 4762, 4638,
    5659, 5174, 5287, 4741, 4774, 6287, 4201, 5097, 5710, 6543,
    5121, 5377, 4712, 4793, 5279, 5162, 5059, 5129, 4975, 4533,
    4833, 5633, 4472, 4690, 4591, 5390, 5751, 5059, 4553, 4946,
    5069, 4791, 5115, 5294, 4826, 5042, 6354, 4271, 5155, 5065,
    4356, 4895, 5430, 4697, 5373, 4803, 5641, 4161, 5476, 5230,
)  # fmt: skip
MEASURED_FROM_STEP = 6
# Glimmer 30B: 52 layers keeping 132,224 B a token a layer in bf16.
GLIMMER_LAYERS = 52
GLIMMER_RETAINED_PER_TOKEN = 132_224
# The card and the stock step of that run (the kit's maxima: 88.77 GiB allocated, 105.21 GiB reserved of 139.81), with the
# split of the allocated bytes a stock step reads as: 45 GiB held at its begin, 15 GiB of gradients once its backward ended.
CARD = int(139.81 * GIB)
# These runs are worked at 0.93 of the card (their step counts and byte multipliers are set for it), not the default.
RUN_CARD_SHARE = 0.93
STOCK_PEAK = int(88.77 * GIB)
RESERVED_PEAK = int(105.21 * GIB)
HELD_AT_BEGIN = 45 * GIB
GRADIENTS = 15 * GIB
NON_TORCH = 2 * GIB
STEPS = 12
GLOO_TIMEOUT = datetime.timedelta(seconds=60)


def _retained(tokens: int) -> int:
    return GLIMMER_LAYERS * GLIMMER_RETAINED_PER_TOKEN * tokens


def _budget_of_old_gate() -> int:
    """What the first run's gate allowed: 90 percent of the card less the bytes outside the allocator, scaled by the stock
    step's allocated-to-reserved ratio."""
    return (int(CARD * 0.90) - NON_TORCH) * STOCK_PEAK // RESERVED_PEAK


def _expected_policies(widest: tuple[int, ...]) -> list[bool]:
    """The policy of each step by arithmetic alone: the latest stock step is the reference (its tokens, and the
    activation peak over the bytes held when its backward ended), step 1 has none."""
    policies, reference_tokens = [], None
    for tokens in widest:
        if reference_tokens is None:
            policies.append(False)
            reference_tokens = tokens
            continue
        activations = (STOCK_PEAK - HELD_AT_BEGIN - GRADIENTS) * max(1.0, tokens / reference_tokens)
        predicted = HELD_AT_BEGIN + GRADIENTS + int(activations) + _retained(tokens)
        fits = predicted <= int(CARD * RUN_CARD_SHARE) - NON_TORCH
        policies.append(fits)
        if not fits:
            reference_tokens = tokens
    return policies


def _planner_budget() -> SelectiveCheckpointBudget:
    reader = MemoryReader(
        allocated=lambda: HELD_AT_BEGIN,
        peak=lambda: STOCK_PEAK,
        reserved_peak=lambda: RESERVED_PEAK,
        reset_peak=lambda: None,
        non_torch=lambda: NON_TORCH,
    )
    return SelectiveCheckpointBudget(
        num_layers=GLIMMER_LAYERS,
        retained_per_token=GLIMMER_RETAINED_PER_TOKEN,
        total_device_bytes=CARD,
        reader=reader,
        card_share=RUN_CARD_SHARE,
    )


def test_the_first_run_refused_every_recorded_step_and_the_gate_now_runs_most_of_them(monkeypatch):
    """The 95 measured steps of the stack run, from the widest-rank token counts the rows give and that run's allocator
    numbers. The old budget is below the stock peak plus the retained set of even the narrowest step; the gate holds the
    same readings to the allocated bytes alone."""
    monkeypatch.setattr(budget_module, "rank_max", lambda values: list(values))
    assert RECORDED_WIDEST_RANK[0] == 4934 and len(RECORDED_WIDEST_RANK) == 100
    assert _retained(4934) == pytest.approx(31.6 * GIB, rel=0.002), "the 31.6 GiB its first log line states"
    narrowest = min(RECORDED_WIDEST_RANK)
    assert STOCK_PEAK + _retained(narrowest) > _budget_of_old_gate(), "refused whatever the step's width"

    budget = _planner_budget()
    chosen = []
    for step, tokens in enumerate(RECORDED_WIDEST_RANK, start=1):
        chosen.append(budget.choose(tokens))
        if step == 1 or not chosen[-1]:
            budget.stock = StockStep(tokens, HELD_AT_BEGIN, HELD_AT_BEGIN + GRADIENTS, STOCK_PEAK, NON_TORCH)
    assert chosen == _expected_policies(RECORDED_WIDEST_RANK)
    window = chosen[MEASURED_FROM_STEP - 1 :]
    assert not chosen[0], "step 1 has no stock reading"
    assert sum(window) >= 90, f"{sum(window)} of {len(window)} measured steps selective"
    widest_selective = max(t for t, c in zip(RECORDED_WIDEST_RANK, chosen, strict=True) if c)
    assert _retained(widest_selective) < 42 * GIB, "the largest step it takes keeps under 42 GiB"
    refused = [t for t, c in zip(RECORDED_WIDEST_RANK[1:], chosen[1:], strict=True) if not c]
    assert refused and min(refused) >= 5500, f"refused steps are the widest ones: {refused}"


class _RunAllocator:
    """This run's allocator readings, from the real model: the bytes held at a step's begin, plus the gradients while the
    real model holds them, and the stock peak the kit read."""

    def __init__(self, selective_overshoot: int = 0):
        self.model: torch.nn.Module | None = None
        # Bytes a step's peak reads over the stock peak while the layers hold the selective function.
        self.selective_overshoot = selective_overshoot

    def peak(self) -> int:
        selective = self.model is not None and is_selective(plan_layers(self.model)[0])
        return STOCK_PEAK + (self.selective_overshoot if selective else 0)

    def allocated(self) -> int:
        has_gradients = self.model is not None and any(p.grad is not None for p in self.model.parameters())
        return HELD_AT_BEGIN + (GRADIENTS if has_gradients else 0)

    def reader(self) -> MemoryReader:
        return MemoryReader(
            allocated=self.allocated,
            peak=self.peak,
            reserved_peak=lambda: RESERVED_PEAK,
            reset_peak=lambda: None,
            non_torch=lambda: NON_TORCH,
        )


def _dataset() -> Dataset:
    """Twelve groups of two completions of 1 and 3 words, so every micro-batch holds pads."""
    words = OFFLINE_WORDS
    return Dataset.from_list(
        [
            {
                "prompt": f"question {words[group % len(words)]} answer",
                "completions": ["yes", f"no {words[(group + 3) % len(words)]} {words[(group + 5) % len(words)]}"],
                "rewards": [1.0, -1.0],
            }
            for group in range(STEPS)
        ]
    )


class _StepProbe(TrainerCallback):
    """Each optimizer step's gradients and, from the budget, which function the layers held and what the selective policy
    had saved, read before the update."""

    def __init__(self, model, budget):
        self.model, self.budget = model, budget
        self.gradients: list[dict[str, torch.Tensor]] = []
        self.layers_selective: list[bool] = []
        self.saved_mm: list[int] = []

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        self.gradients.append(
            {n: p.grad.detach().clone() for n, p in self.model.named_parameters() if p.grad is not None}
        )
        layers = plan_layers(self.model)
        self.layers_selective.append(all(is_selective(layer) for layer in layers))
        self.saved_mm.append(self.budget.policy.saved["aten::mm"] if self.budget is not None else 0)


def _real_trainer(tmp_path, monkeypatch, allocator: _RunAllocator, widest):
    """The real constructor on tiny Glimmer with gradient checkpointing on, whose unpadded step the CPU cannot run on the
    flash backend it needs: the packing refusal is lifted (sdpa keeps packed documents apart on CPU, in
    ``test_muse_glimmer_support``), the pad share is zero and the step's token count is the recorded one."""
    monkeypatch.setattr(unpadded_rows, "reject_unpackable_model", lambda model, attn_impl: None)
    monkeypatch.setenv("HALO_UNPADDED_MIN_SHARE", "0")
    monkeypatch.setenv("HALO_GRPO_SELECTIVE_CHECKPOINT_CARD_SHARE", str(RUN_CARD_SHARE))
    monkeypatch.setenv("HALO_UNPADDED_MIN_ROWS", "1")  # the toy run steps on 2 rows, below the row gate's 5
    monkeypatch.setattr(budget_module, "CUDA_MEMORY", allocator.reader())
    monkeypatch.setattr(budget_module, "_device_total_bytes", lambda: CARD)
    counts = iter(widest)
    monkeypatch.setattr(OfflineGRPOTrainer, "_backbone_tokens", staticmethod(lambda batch: next(counts)))
    tokenizer = make_offline_tokenizer()
    torch.manual_seed(0)
    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"], tokenizer).float()
    args = offline_grpo_config(
        str(tmp_path),
        steps=STEPS,
        save_steps=1,
        seed=0,
        kl_beta=0.0,
        learning_rate=0.0,
        evaluate=False,
        save=False,
        loss_type="dapo",
        per_device_train_batch_size=2,
        gradient_accumulation_steps=1,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        use_chunked_grpo_logprobs=True,
        use_cpu=True,
        bf16=False,
        max_completion_length=8,
    )
    trainer = OfflineGRPOTrainer(
        model=model,
        args=args,
        train_dataset=_dataset(),
        eval_dataset=_dataset(),
        processing_class=tokenizer,
        parallelism_config=ParallelismConfig(),
        moe_balancing="none",
        resume_checkpoint=None,
    )
    allocator.model = trainer.model
    return trainer


def _train(trainer):
    budget = trainer._selective_checkpoint
    if budget is not None:
        # The tiny model's depth and width stand in for Glimmer's in the memory arithmetic only.
        budget.num_layers, budget.retained_per_token = GLIMMER_LAYERS, GLIMMER_RETAINED_PER_TOKEN
    probe = _StepProbe(trainer.model, budget)
    trainer.add_callback(probe)
    trainer.train()
    return probe


def test_the_real_run_takes_the_policies_the_recorded_run_calls_for(tmp_path, monkeypatch, caplog):
    widest = RECORDED_WIDEST_RANK[:STEPS]
    trainer = _real_trainer(tmp_path, monkeypatch, _RunAllocator(), widest)
    budget = trainer._selective_checkpoint
    assert isinstance(budget, SelectiveCheckpointBudget), (
        "the constructor builds the gate for a run the unpadded step serves"
    )
    assert budget in trainer.callback_handler.callbacks, "and hands it to the train loop as a callback"
    assert budget.num_layers == len(plan_layers(trainer.model)) and budget.retained_per_token > 0
    monkeypatch.setattr(budget_module, "rank_max", lambda values: list(values))

    with caplog.at_level("INFO", logger=budget_module.logger.name):
        probe = _train(trainer)

    expected = _expected_policies(widest)
    assert [chosen for chosen, _ in budget.history] == expected
    assert budget.history[0] == (False, "no stock reading yet"), "step 1 has no reading, and says so"
    assert sum(expected[1:]) >= 8, "from step 2 the gate runs most steps selectively"
    assert all(kind != "no stock reading yet" for _, kind in budget.history[1:]), "the reading is taken at step 1"
    assert budget.stock is not None
    assert probe.layers_selective == expected, (
        "the layers replay through the selective function exactly on those steps"
    )
    layers = len(plan_layers(trainer.model))
    assert probe.saved_mm == [8 * layers if chosen else 0 for chosen in expected], "eight matmuls a layer are saved"
    text = caplog.text
    assert text.count("Checkpoint step") >= STEPS and "Selective checkpoint summary" in text
    assert f"{sum(expected)} of {STEPS} steps ran selectively" in text


def test_a_selective_step_that_peaks_over_its_prediction_makes_the_later_steps_more_careful(
    tmp_path, monkeypatch, caplog
):
    """The feedback margin through the real loop: the first selective step reads about 16 GiB over its prediction (50 GiB over the stock peak), the margin
    takes its cap off the budget, and the steps that fitted by less than that go to the stock checkpoint."""
    widest = RECORDED_WIDEST_RANK[:STEPS]
    monkeypatch.setattr(budget_module, "rank_max", lambda values: list(values))
    trainer = _real_trainer(tmp_path, monkeypatch, _RunAllocator(selective_overshoot=50 * GIB), widest)
    budget = trainer._selective_checkpoint
    with caplog.at_level("INFO", logger=budget_module.logger.name):
        _train(trainer)
    assert budget.margin == MARGIN_CAP
    chosen = [selective for selective, _ in budget.history]
    expected_without_margin = _expected_policies(widest)
    assert sum(chosen) < sum(expected_without_margin), "the margin refused steps the first gate would have run"
    assert chosen[:3] == expected_without_margin[:3], "up to the first selective step's reading, the same choices"
    assert any(kind == "over the memory budget" for _, kind in budget.history[3:])
    assert "error +" in caplog.text and f"margin {MARGIN_CAP / GIB:.2f} GiB" in caplog.text


def test_loss_gradients_equal_the_stock_run_step_for_step(tmp_path, monkeypatch):
    widest = RECORDED_WIDEST_RANK[:STEPS]
    monkeypatch.setattr(budget_module, "rank_max", lambda values: list(values))
    selective = _train(_real_trainer(tmp_path / "selective", monkeypatch, _RunAllocator(), widest))
    monkeypatch.setenv(SELECTIVE_ENV, "0")
    stock_trainer = _real_trainer(tmp_path / "stock", monkeypatch, _RunAllocator(), widest)
    assert stock_trainer._selective_checkpoint is None, "the A/B switch builds no gate"
    stock = _train(stock_trainer)
    assert any(selective.layers_selective) and not any(stock.layers_selective)
    assert len(selective.gradients) == len(stock.gradients) == STEPS
    for step, (a, b) in enumerate(zip(selective.gradients, stock.gradients, strict=True), start=1):
        assert a.keys() == b.keys()
        for name in a:
            assert torch.equal(a[name], b[name]), f"step {step}, {name}"


def _rank_agreement_worker(rank: int) -> None:
    """Two real processes through the real all-reduce: rank 1 has a 100 GiB card and cannot hold the retained set."""
    budget = _planner_budget()
    budget.total_device_bytes = CARD if rank == 0 else int(100 * GIB)
    budget.stock = StockStep(4934, HELD_AT_BEGIN, HELD_AT_BEGIN + GRADIENTS, STOCK_PEAK, NON_TORCH)
    assert budget.fits(4500)[0] == (rank == 0)
    assert budget.choose(4500) is False, f"rank {rank}: one rank does not fit, so neither takes the selective one"
    budget.total_device_bytes = CARD
    assert budget.choose(4500) is True, f"rank {rank}: both fit, both selective"
    if rank == 1:
        budget.stock = None
    with pytest.raises(RuntimeError, match="no stock step has been read by step 3"):
        budget.choose(4500)


def test_two_ranks_take_one_policy_and_a_rank_without_a_reading_stops_both():
    run_gloo_ranks(_rank_agreement_worker, 2, pg_timeout=GLOO_TIMEOUT)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
