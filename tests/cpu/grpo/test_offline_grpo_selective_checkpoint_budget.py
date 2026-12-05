#!/usr/bin/env python
"""Offline GRPO's selective checkpoint runs on a step whose retained set the allocator can hold, the stock layer
checkpoint on every other, and every rank takes the same one. The prediction is the last stock step's peak (its
activation part scaled by tokens) plus ``retained_bytes_per_token`` for every layer and token; a micro-batch that runs padded, a reentrant checkpoint
and a run the unpadded step does not serve keep the stock function."""

import contextlib
import logging
from types import SimpleNamespace

import pytest
import torch

from halo.callbacks.gradient_checkpointing_plan import MemoryReader
from halo.models.gradient_checkpointing_plan import plan_layers
from halo.models.selective_checkpoint import is_selective
from halo.trainers.grpo.offline import selective_checkpoint_budget as budget_module
from halo.trainers.grpo.offline.selective_checkpoint_budget import (
    BUDGET_FRACTION,
    CARD_SHARE_ENV,
    GIB,
    MARGIN_CAP,
    MAX_TOKENS_ENV,
    SELECTIVE_ENV,
    SelectiveCheckpointBudget,
    StockStep,
    selective_checkpoint_budget,
)
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

# Glimmer 30B's retained set at bf16: 132,224 B a token a layer over 52 layers, on a 139.81 GiB H200.
LAYERS = 52
PER_TOKEN = 132_224
DEVICE = int(139.81 * GIB)
# The unit arithmetic below is worked at 0.93 of the card, whatever the default (``BUDGET_FRACTION``, 0.88) is.
UNIT_CARD_SHARE = 0.93
# The head's stock step at 4096x8: 88.8 GiB peak over 40 GiB of weights and optimizer state, 15 GiB of them gradients.
STOCK = StockStep(tokens=5000, persistent=40 * GIB, floor=55 * GIB, peak=int(88.8 * GIB), non_torch=GIB)


class _Allocator:
    """The readings of a step, settable."""

    def __init__(self, allocated=40 * GIB, peak=0, reserved_peak=0, non_torch=GIB):
        self.values = {"allocated": allocated, "peak": peak, "reserved_peak": reserved_peak, "non_torch": non_torch}
        self.resets = 0

    def reader(self) -> MemoryReader:
        return MemoryReader(
            allocated=lambda: self.values["allocated"],
            peak=lambda: self.values["peak"],
            reserved_peak=lambda: self.values["reserved_peak"],
            reset_peak=lambda: setattr(self, "resets", self.resets + 1),
            non_torch=lambda: self.values["non_torch"],
        )


def _budget(*, stock: StockStep | None = STOCK, total: int | None = DEVICE, max_tokens=None, allocator=None):
    allocator = allocator or _Allocator()
    budget = SelectiveCheckpointBudget(
        num_layers=LAYERS,
        retained_per_token=PER_TOKEN,
        total_device_bytes=total,
        max_tokens=max_tokens,
        reader=allocator.reader(),
        card_share=UNIT_CARD_SHARE,
    )
    budget.stock = stock
    return budget


def _model(*, use_reentrant=False):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"])
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})
    return model.train()


def _args(**overrides):
    values = {"gradient_checkpointing": True, "gradient_checkpointing_kwargs": {"use_reentrant": False}, "bf16": True}
    return SimpleNamespace(**{**values, **overrides})


def _no_collective(monkeypatch, peers_unfit=0, peers_tokens=0, peers_margin=0):
    """``rank_max`` as a world of this rank and a peer whose verdict and token count are given."""
    seen = []

    def rank_max(values):
        seen.append(list(values))
        return [max(values[0], peers_unfit), max(values[1], peers_tokens), values[2], max(values[3], peers_margin)]

    monkeypatch.setattr(budget_module, "rank_max", rank_max)
    return seen


def test_a_step_fits_when_the_scaled_stock_peak_and_the_retained_set_are_inside_the_budget():
    budget = _budget()
    for tokens in (1000, 2584):
        fit, reason = budget.fits(tokens)
        assert fit, reason
    predicted, limit = budget.predicted_peak(5000)
    # The step's own 88.8 GiB with the 32.0 GiB its 52 layers keep (132,224 B a token a layer, 5,000 tokens).
    assert predicted == pytest.approx(STOCK.peak + LAYERS * PER_TOKEN * 5000, rel=1e-6)
    assert limit == int(DEVICE * UNIT_CARD_SHARE) - STOCK.non_torch, "no reserved-to-allocated scaling"
    assert not budget.fits(8000)[0], "51 GiB of retained set on top of the stock peak is past the card"


def test_the_stock_activation_peak_scales_with_the_tokens_up_but_never_down():
    budget = _budget()
    gradients, activations = STOCK.floor - STOCK.persistent, STOCK.peak - STOCK.floor
    held = budget.reader.allocated() + gradients
    bigger, _ = budget.predicted_peak(6000)
    assert bigger == held + int(activations * 1.2) + LAYERS * PER_TOKEN * 6000
    smaller, _ = budget.predicted_peak(2000)
    assert smaller == held + activations + LAYERS * PER_TOKEN * 2000


def test_a_forced_low_budget_falls_back_to_the_stock_checkpoint(monkeypatch):
    seen = _no_collective(monkeypatch)
    roomy = _budget()
    assert roomy.choose(2584) and roomy.selective
    tight = _budget(total=int(100 * GIB))
    assert not tight.choose(2584) and not tight.selective
    assert seen == [[0, 2584, 0, 0], [1, 2584, 0, 0]], "one all-reduce a step: verdict, tokens, fault flag, margin"


def test_the_first_step_runs_stock_and_a_measured_bound_lets_it_run_selectively(monkeypatch):
    _no_collective(monkeypatch)
    assert not _budget(stock=None).choose(2584), "no stock step to read yet"
    bounded = _budget(stock=None, total=None, max_tokens=4000)
    assert bounded.choose(4000) and not bounded.choose(4001)


def test_a_missing_stock_reading_cannot_hold_the_gate_on_stock_past_the_second_step(monkeypatch):
    """Step 1 has no reading by construction and step 2 reads step 1's. A rank that still has none at step 3 raises on every
    rank, through the one all-reduce, as the whole run would otherwise stay stock with one line in the log."""
    seen = _no_collective(monkeypatch)
    budget = _budget(stock=None)
    assert not budget.choose(2584) and not budget.choose(2584)
    assert [values[2] for values in seen] == [0, 0]
    monkeypatch.setattr(budget_module, "rank_max", lambda values: list(values))
    with pytest.raises(RuntimeError, match="no stock step has been read by step 3"):
        budget.choose(2584)
    bounded = _budget(stock=None, total=None, max_tokens=4000)
    for _ in range(4):
        assert bounded.choose(4000), "a hand-set bound needs no reading"


def test_a_step_with_no_count_takes_the_stock_checkpoint_without_a_collective(monkeypatch):
    monkeypatch.setattr(budget_module, "rank_max", lambda values: pytest.fail("no count, no collective"))
    assert not _budget().choose(None)


def test_every_rank_takes_the_choice_of_the_one_that_does_not_fit(monkeypatch):
    """Rank 0 fits 2,584 tokens and rank 1, with 100 GiB, does not: the verdicts go through one MAX all-reduce, and both
    ranks end on the stock checkpoint."""
    ranks = [_budget(), _budget(total=int(100 * GIB))]
    verdicts = [int(not rank.fits(2584)[0]) for rank in ranks]
    assert verdicts == [0, 1]
    chosen = []
    for rank, verdict in zip(ranks, verdicts, strict=True):
        monkeypatch.setattr(budget_module, "rank_max", lambda values: [max(verdicts), max(values[1], 2900), 0, 0])
        chosen.append(rank.choose(2584))
    assert chosen == [False, False]
    assert ranks[0].selective == ranks[1].selective


def test_the_choice_is_logged_on_the_main_process_when_it_changes(monkeypatch, caplog):
    _no_collective(monkeypatch)
    budget = _budget()
    with caplog.at_level(logging.INFO, logger=budget_module.logger.name):
        budget.choose(2584)
        budget.choose(2500)
        budget.choose(8000)
    lines = [r.getMessage() for r in caplog.records if "Gradient checkpointing" in r.getMessage()]
    assert len(lines) == 2, "the first step and the change, not every step"
    assert "operator-level selective checkpoint" in lines[0] and "stock layer checkpoint" in lines[1]
    assert "GiB retained if selective" in lines[0]


def test_binding_installs_the_selective_function_and_only_when_the_choice_changes(monkeypatch):
    _no_collective(monkeypatch)
    model = _model()
    layers = plan_layers(model)
    budget = _budget()
    installs = []
    original = budget_module.apply_selective_checkpoint
    monkeypatch.setattr(
        budget_module, "apply_selective_checkpoint", lambda m, policy: installs.append(policy) or original(m, policy)
    )
    budget.choose(2584)
    budget.bind(model, unpadded=True)
    budget.bind(model, unpadded=True)
    assert all(is_selective(layer) for layer in layers) and installs == [budget.policy]
    budget.choose(8000)
    budget.bind(model, unpadded=True)
    assert not any(is_selective(layer) for layer in layers) and installs == [budget.policy, None]


def test_a_micro_batch_that_runs_padded_takes_the_stock_checkpoint(monkeypatch, caplog):
    _no_collective(monkeypatch)
    model = _model()
    budget = _budget()
    budget.choose(2584)
    with caplog.at_level(logging.WARNING, logger=budget_module.logger.name):
        budget.bind(model, unpadded=False)
    assert not any(is_selective(layer) for layer in plan_layers(model)) and not budget.selective
    assert "runs padded" in caplog.text


def test_a_reentrant_checkpoint_keeps_the_stock_function_and_the_run_says_so(monkeypatch, caplog):
    seen = _no_collective(monkeypatch)
    model = _model(use_reentrant=True)
    budget = _budget()
    budget.choose(2584)
    with caplog.at_level(logging.WARNING, logger=budget_module.logger.name):
        budget.bind(model, unpadded=True)
    assert "use_reentrant: false" in caplog.text
    assert not any(is_selective(layer) for layer in plan_layers(model))
    seen.clear()
    assert not budget.choose(2584) and seen == [], "refused for the run: no more collectives"


def test_the_callback_reads_the_allocator_around_a_step_and_keeps_the_last_stock_step(monkeypatch):
    _no_collective(monkeypatch)
    allocator = _Allocator(allocated=40 * GIB, peak=70 * GIB, non_torch=2 * GIB)
    budget = _budget(stock=None, allocator=allocator)
    budget.on_step_begin(None, None, None)
    assert allocator.resets == 1
    budget.choose(3000)  # no stock step read yet: this step runs stock
    allocator.values["allocated"] = 55 * GIB  # the gradients are held when the backward ends
    budget.on_pre_optimizer_step(None, None, None)
    budget.on_step_end(None, None, None)
    assert budget.stock == StockStep(3000, 40 * GIB, 55 * GIB, 70 * GIB, 2 * GIB)

    allocator.values.update(allocated=44 * GIB, peak=90 * GIB)
    budget.on_step_begin(None, None, None)
    assert budget.choose(3000), (
        "the 15 GiB activation peak read, 44 GiB held now, 15 GiB of gradients and 19 GiB retained fit a 139.81 GiB card"
    )
    allocator.values["peak"] = 95 * GIB
    budget.on_pre_optimizer_step(None, None, None)
    budget.on_step_end(None, None, None)
    assert budget.stock == StockStep(3000, 40 * GIB, 55 * GIB, 70 * GIB, 2 * GIB), "a selective step is no reference"
    assert budget.history == [(False, "no stock reading yet"), (True, "fits")]
    assert "1 of 2 steps ran selectively (50%)" in budget.summary()


def test_a_step_whose_pre_optimizer_event_never_came_is_read_at_its_end_and_says_so(caplog):
    allocator = _Allocator(allocated=40 * GIB, peak=80 * GIB, non_torch=2 * GIB)
    budget = _budget(stock=None, allocator=allocator)
    budget.on_step_begin(None, None, None)
    budget._local_tokens = 3000
    with caplog.at_level(logging.WARNING, logger=budget_module.logger.name):
        budget.on_step_end(None, None, None)
    assert budget.stock == StockStep(3000, 40 * GIB, 40 * GIB, 80 * GIB, 2 * GIB)
    assert "missed the pre-optimizer event" in caplog.text


def test_the_step_counts_the_tokens_the_backbone_gets_and_is_chosen_before_the_first_micro_batch(monkeypatch):
    def batch(prompt, completion):
        return {
            "prompt_attention_mask": torch.tensor(prompt),
            "completion_attention_mask": torch.tensor(completion),
        }

    sparse = batch([[0, 0, 1, 1], [1, 1, 1, 1]], [[1, 1, 0, 0], [1, 0, 0, 0]])  # 9 of 16: 44% pads
    dense = batch([[1, 1, 1, 1]], [[1, 1, 1, 1]])
    assert OfflineGRPOTrainer._backbone_tokens(sparse) == 9, "the unpadded step runs the real tokens"
    assert OfflineGRPOTrainer._backbone_tokens(dense) == 8
    nearly_dense = batch([[1, 1, 1, 1]] * 4, [[1, 1, 1, 1]] * 3 + [[1, 1, 1, 0]])  # 31 of 32: 3% pads
    assert OfflineGRPOTrainer._backbone_tokens(nearly_dense) == 32, "below the pad share the padded rows run"
    monkeypatch.setenv("HALO_UNPADDED_GRPO", "0")
    assert OfflineGRPOTrainer._backbone_tokens(sparse) == 16

    trainer = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
    seen = []
    trainer._selective_checkpoint = SimpleNamespace(choose=lambda tokens: seen.append(tokens))
    monkeypatch.delenv("HALO_UNPADDED_GRPO")
    trainer._choose_checkpoint_policy([sparse, dense, nearly_dense])
    assert seen == [32], "the largest micro-batch of the step"
    trainer._selective_checkpoint = None
    trainer._choose_checkpoint_policy([sparse])
    assert seen == [32]


def _trainer(budget, model):
    trainer = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
    trainer.model = model
    trainer.accelerator = SimpleNamespace(unwrap_model=lambda model: model)
    trainer._selective_checkpoint = budget
    trainer._use_chunked_grpo_logprobs = True
    trainer._pp_runner = None
    trainer._unpadded_reason = None
    trainer._scoring_unpadded = lambda spans: contextlib.nullcontext()
    trainer._get_per_token_logps = lambda *args: "logps"
    return trainer


def test_the_unpadded_forward_binds_the_selective_function_and_a_row_with_a_hole_the_stock_one(monkeypatch):
    _no_collective(monkeypatch)
    model = _model()
    budget = _budget()
    budget.choose(2584)
    trainer = _trainer(budget, model)
    ids = torch.zeros(2, 8, dtype=torch.long)
    packable = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1, 1, 1]])
    assert trainer._policy_token_logps(model, ids, packable, 4) == "logps"
    assert all(is_selective(layer) for layer in plan_layers(model))

    with_hole = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1], [1, 1, 0, 1, 1, 1, 0, 0]])
    trainer._policy_token_logps(model, ids, with_hole, 4)
    assert not any(is_selective(layer) for layer in plan_layers(model)), "the padded path takes the stock checkpoint"

    trainer._selective_checkpoint = None
    assert trainer._policy_token_logps(model, ids, with_hole, 4) == "logps", "a run with no budget binds nothing"


def test_the_budget_exists_only_for_a_run_the_unpadded_step_serves(monkeypatch):
    monkeypatch.setenv(MAX_TOKENS_ENV, "4096")
    monkeypatch.delenv(SELECTIVE_ENV, raising=False)
    model, cp_off = _model(), SimpleNamespace(is_cp_mode=False)
    built = selective_checkpoint_budget(_args(), cp_off, model, unpadded=True)
    assert built is not None and built.max_tokens == 4096 and built.num_layers == len(plan_layers(model))
    assert built.retained_per_token == 2576, "bf16 compute: the tiny layer's 2,576 B a token"

    assert selective_checkpoint_budget(_args(), cp_off, model, unpadded=False) is None
    assert selective_checkpoint_budget(_args(gradient_checkpointing=False), cp_off, model, unpadded=True) is None
    strided = _args(gradient_checkpointing_kwargs={"use_reentrant": False, "every_n_layers": 2})
    assert selective_checkpoint_budget(strided, cp_off, model, unpadded=True) is None
    offloaded = _args(gradient_checkpointing_kwargs={"use_reentrant": False, "offload": True})
    assert selective_checkpoint_budget(offloaded, cp_off, model, unpadded=True) is None
    assert selective_checkpoint_budget(_args(), SimpleNamespace(is_cp_mode=True), model, unpadded=True) is None
    assert selective_checkpoint_budget(_args(), cp_off, torch.nn.Linear(2, 2), unpadded=True) is None
    monkeypatch.setenv(SELECTIVE_ENV, "0")
    assert selective_checkpoint_budget(_args(), cp_off, model, unpadded=True) is None, "the A/B switch"


def test_a_cpu_run_with_no_bound_and_a_bound_that_is_no_count_stay_off_and_are_refused(monkeypatch):
    monkeypatch.delenv(MAX_TOKENS_ENV, raising=False)
    cp_off = SimpleNamespace(is_cp_mode=False)
    assert selective_checkpoint_budget(_args(), cp_off, _model(), unpadded=True) is None, "no CUDA device, no bound"
    monkeypatch.setenv(MAX_TOKENS_ENV, "0")
    with pytest.raises(ValueError, match=MAX_TOKENS_ENV):
        selective_checkpoint_budget(_args(), cp_off, _model(), unpadded=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_the_card_share_is_an_env_knob_with_the_default_kept_and_bad_values_refused(monkeypatch):
    monkeypatch.setenv(MAX_TOKENS_ENV, "4096")
    cp_off = SimpleNamespace(is_cp_mode=False)
    monkeypatch.delenv(CARD_SHARE_ENV, raising=False)
    assert selective_checkpoint_budget(_args(), cp_off, _model(), unpadded=True).card_share == BUDGET_FRACTION == 0.88
    monkeypatch.setenv(CARD_SHARE_ENV, "0.93")
    assert selective_checkpoint_budget(_args(), cp_off, _model(), unpadded=True).card_share == 0.93
    for bad in ("0.2", "1.0", "2"):
        monkeypatch.setenv(CARD_SHARE_ENV, bad)
        with pytest.raises(ValueError, match=CARD_SHARE_ENV):
            selective_checkpoint_budget(_args(), cp_off, _model(), unpadded=True)
    low, high = _budget(), _budget()
    low.card_share = 0.88
    assert low.predicted_peak(5000)[1] < high.predicted_peak(5000)[1]
    assert high.predicted_peak(5000)[1] - low.predicted_peak(5000)[1] == int(DEVICE * 0.93) - int(DEVICE * 0.88)


def test_each_step_logs_its_measured_peak_next_to_the_predicted_one(monkeypatch, caplog):
    _no_collective(monkeypatch)
    allocator = _Allocator(allocated=40 * GIB, peak=80 * GIB, non_torch=GIB)
    budget = _budget(stock=None, allocator=allocator)
    with caplog.at_level(logging.INFO, logger=budget_module.logger.name):
        budget.on_step_begin(None, None, None)
        budget.choose(3000)
        allocator.values["allocated"] = 55 * GIB
        budget.on_pre_optimizer_step(None, None, None)
        budget.on_step_end(None, None, None)
        allocator.values.update(allocated=40 * GIB, peak=70 * GIB)
        budget.on_step_begin(None, None, None)
        budget.choose(3000)
        budget.on_pre_optimizer_step(None, None, None)
        budget.on_step_end(None, None, None)
    first, second = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Checkpoint step")]
    assert "stock, 3000 tokens, measured peak 80.00 GiB" in first and "no prediction yet" in first
    # 40 held + 15 gradients + 25 activations + 19.2 retained (3,000 tokens x 52 layers x 132,224 B), against 70 measured.
    assert "selective, 3000 tokens, measured peak 70.00 GiB" in second and "predicted 99." in second
    assert "error -29." in second and "margin 0.00 GiB" in second
    assert budget.error < 0 and budget.margin == 0, "a peak under its prediction takes nothing off the budget"


def test_a_measured_peak_over_its_prediction_raises_the_margin_for_the_next_steps_up_to_a_cap(monkeypatch):
    """The feedback: step k's excess over its own prediction comes off the budget of step k+1, the largest excess is
    kept, a peer rank's margin is taken through the step's all-reduce, and no excess takes more than the cap."""
    _no_collective(monkeypatch)
    allocator = _Allocator(allocated=40 * GIB, peak=int(125 * GIB), non_torch=GIB)
    budget = _budget(allocator=allocator)
    budget.on_step_begin(None, None, None)
    assert budget.choose(5000)
    predicted, limit_before = budget.predicted_peak(5000)
    allocator.values["allocated"] = 55 * GIB
    budget.on_pre_optimizer_step(None, None, None)
    excess = int(125 * GIB) - predicted
    assert budget.error == excess and 0 < excess < MARGIN_CAP
    assert budget.margin == excess
    allocator.values["allocated"] = 40 * GIB
    assert budget.predicted_peak(5000)[1] == limit_before - excess, "the next step's budget gives the excess up"

    allocator.values["peak"] = int(125 * GIB) + 50 * GIB
    budget.on_step_end(None, None, None)
    budget.on_step_begin(None, None, None)
    budget.choose(5000)
    budget.on_pre_optimizer_step(None, None, None)
    assert budget.margin == MARGIN_CAP, "a 50 GiB miss takes the cap and no more"

    peer = _budget()
    _no_collective(monkeypatch, peers_margin=3 * GIB)
    peer.choose(2584)
    assert peer.margin == 3 * GIB, "a peer rank's margin is the world's"
    peer.choose(2584)
    assert peer.predicted_peak(2584)[1] == int(DEVICE * UNIT_CARD_SHARE) - STOCK.non_torch - 3 * GIB


def test_the_margin_turns_a_step_that_fitted_into_a_stock_step(monkeypatch):
    _no_collective(monkeypatch)
    budget = _budget()
    assert budget.choose(5500), "5,500 tokens fit with no margin"
    budget.margin = 6 * GIB
    assert not budget.choose(5500), "and not with 6 GiB given up"
    assert budget.history == [] and "memory budget" in budget._kind


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
