"""Offline GRPO passes ``gradient_checkpointing_plan: auto`` a token bound read from its tokenized rows, so the planner
prices the largest micro-batch and keeps layers unchecked, and falls back to full recompute where no bound is known."""

import ast
import dataclasses
import math
import random
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import pytest
from datasets import Dataset

from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
from halo.models.gradient_checkpointing_plan import (
    DENSE_BUDGET_FRACTION,
    EP_BUDGET_FRACTION,
    PlanContext,
    StepMemory,
    plan_budget_bytes,
    predict_peak,
    price_at_token_bound,
    refusal_reasons,
    resolve_kept_layers,
)
from halo.trainers.grpo.offline import checkpointing_plan as offline_plan
from halo.trainers.grpo.offline.checkpointing_plan import (
    LongestRows,
    add_checkpointing_plan,
    largest_real_row_lengths,
    longest_rows,
    offline_row_token_bound,
    padded_batch_bound,
    real_batch_bound,
    row_token_bound_refusal,
)
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.grpo.offline.unpadded_rows import unpadded_batch

GIB, MIB = 2**30, 2**20
LAYERS = 52  # Nemotron 3.5 Lightning: 23 Mamba, 23 MoE and 6 attention layers (agent-docs/models/nemotron-h.md)
# The kit row: batch 8, prompts cut at 512 tokens, completions at most 1,110 tokens (rows.yaml notes).
ROW_BATCH, ROW_LONGEST = 8, LongestRows(prompt=512, completion=1110)
ROW_BOUND = 8 * (512 + 1110)
CONFIG_CAPS_BOUND = 8 * (512 + 6144)
PLAIN = SimpleNamespace(is_cp_mode=False, is_pp_mode=False)


def _step(tokens: int, *, per_layer_mib_per_1k_tokens: float = 140.0) -> StepMemory:
    """A fully checkpointed step measured at ``tokens``: static bytes fixed, every token dependent byte linear in tokens."""
    recompute = int(per_layer_mib_per_1k_tokens * MIB * tokens / 1000)
    static = 24 * GIB
    layer_input = tokens * 4096 * 2
    peak = static + 18 * GIB * tokens // 9700
    return StepMemory(
        peak=peak,
        head_phase_peak=peak,
        layer_backward_peaks=(peak,) * LAYERS,
        optimizer_peak=static + 6 * GIB,
        layer_recompute_bytes=(recompute,) * LAYERS,
        layer_recompute_us=(1000,) * LAYERS,
        layer_input_bytes=layer_input,
        reserved_peak=peak + 2 * GIB,
        non_torch_bytes=2 * GIB,
        static_bytes=static,
        tokens=tokens,
        most_tokens=tokens,
    )


def _kept(measured_tokens: int, bound: int, *, device_gib: int = 141) -> tuple[int, int, int]:
    step = price_at_token_bound(_step(measured_tokens), measured_tokens, bound)
    budget = plan_budget_bytes(step, device_gib * GIB, 8, expandable_segments=False)
    kept, predicted = resolve_kept_layers(step, budget, LAYERS)
    return len(kept), predicted, budget


def _tokenized(prompts: list[int], completions: list[int]) -> Dataset:
    return Dataset.from_dict(
        {
            "prompt_input_ids": [[7] * n for n in prompts],
            "completion_input_ids": [[8] * n for n in completions],
        }
    )


def test_the_bound_is_the_widest_prompt_plus_the_widest_completion_of_every_row_of_a_batch():
    dataset = _tokenized([3, 512, 40], [900, 0, 1110])
    assert longest_rows(dataset) == LongestRows(prompt=512, completion=1110)
    assert padded_batch_bound(ROW_BATCH, longest_rows(dataset)) == ROW_BOUND == 12_976
    # An empty completion trains as one pad token, so a split of empty completions still bounds a row at one.
    assert longest_rows(_tokenized([4, 2], [0, 0])) == LongestRows(prompt=4, completion=1)


def test_the_bound_covers_the_padded_batch_the_collator_builds_and_the_unpadded_one():
    """The collator pads a batch to its widest prompt and completion; the unpadded step feeds the rows' real tokens."""
    prompts, completions = [3, 7, 1, 6, 5, 2, 7, 4], [9, 2, 5, 12, 12, 1, 3, 8]
    dataset = _tokenized(prompts, completions)
    bound = padded_batch_bound(len(prompts), longest_rows(dataset))
    rows = [dataset[i] | {"group_id": 0, "group_size": 1, "advantage": 0.0} for i in range(len(prompts))]
    batch = OfflineGRPODataCollatorWithPadding(pad_token_id=0)(rows)
    assert batch["prompt_input_ids"].numel() + batch["completion_input_ids"].numel() <= bound
    assert sum(prompts) + sum(completions) <= bound


@pytest.mark.parametrize(
    ("parallelism", "longest"),
    [
        (SimpleNamespace(is_cp_mode=True, is_pp_mode=False), ROW_LONGEST),
        (SimpleNamespace(is_cp_mode=False, is_pp_mode=True), ROW_LONGEST),
        (PLAIN, None),
    ],
)
def test_an_unknown_bound_keeps_full_recompute(parallelism, longest, monkeypatch):
    args = SimpleNamespace(per_device_train_batch_size=ROW_BATCH)
    assert row_token_bound_refusal(args, parallelism, longest)
    monkeypatch.setattr(offline_plan, "longest_rows", lambda dataset: longest)
    assert offline_row_token_bound(args, parallelism, object()) is None


def test_a_known_bound_reads_the_tokenized_rows(monkeypatch):
    args = SimpleNamespace(per_device_train_batch_size=ROW_BATCH)
    assert offline_row_token_bound(args, PLAIN, _tokenized([512, 9], [1110, 3])) == ROW_BOUND
    assert offline_row_token_bound(args, PLAIN, None) is None
    assert offline_row_token_bound(args, PLAIN, _tokenized([], [])) is None


def _context(bound: int | None) -> PlanContext:
    return PlanContext(
        num_layers=LAYERS,
        gradient_checkpointing=True,
        every_n_layers_configured=False,
        offload=False,
        pp_size=1,
        torch_compile=False,
        trains_on_generated_rollouts=False,
        auto_find_batch_size=False,
        row_token_bound=bound,
        multimodal_rows=False,
        ep_group_size=8,
        looped_layers=False,
        cuda=True,
    )


def test_the_planner_refuses_the_offline_trainer_without_a_bound_and_accepts_it_with_one():
    assert any("set no bound" in reason for reason in refusal_reasons(_context(None)))
    assert refusal_reasons(_context(ROW_BOUND)) == []


@pytest.mark.parametrize("measured_tokens", [4_500, 6_000, 8_192, 9_700])
def test_the_planner_keeps_layers_at_the_offline_step_sizes(measured_tokens):
    """Synthetic bytes (linear in tokens, 42 GiB peak at 9,700 tokens), the planner's own pricing: a bound from the rows
    keeps layers unchecked within the budget; the bound of the config's caps (batch times 512 + 6,144) prices a micro-batch
    that no longer fits the card even fully checkpointed, so it keeps none."""
    kept, predicted, budget = _kept(measured_tokens, ROW_BOUND)
    kept_by_caps, predicted_by_caps, _ = _kept(measured_tokens, CONFIG_CAPS_BOUND)
    assert 0 < kept <= LAYERS and predicted <= budget
    assert kept_by_caps == 0 and predicted_by_caps > budget
    assert budget < 141 * GIB * EP_BUDGET_FRACTION < 141 * GIB * DENSE_BUDGET_FRACTION


def test_a_larger_bound_never_keeps_more_layers():
    counts = [_kept(4_500, bound)[0] for bound in (4_500, ROW_BOUND, 2 * ROW_BOUND, CONFIG_CAPS_BOUND)]
    assert counts == sorted(counts, reverse=True)


def test_the_kept_layers_hold_at_the_bound_not_at_the_measured_step():
    step = price_at_token_bound(_step(4_500), 4_500, ROW_BOUND)
    budget = plan_budget_bytes(step, 141 * GIB, 8, expandable_segments=False)
    kept, predicted = resolve_kept_layers(step, budget, LAYERS)
    assert predict_peak(step, kept) == predicted
    unpriced = predict_peak(_step(4_500), kept)
    assert unpriced < predicted, "pricing at the measured tokens would under-predict the largest micro-batch"


def _trainer():
    added = []
    trainer = SimpleNamespace(
        train_dataset=_tokenized([512, 9], [1110, 3]), add_callback=added.append, unpadded_step_share=lambda: None
    )
    return trainer, added


@pytest.mark.parametrize("mode", ["auto", "off"])
def test_the_plan_is_added_after_the_trainer_with_the_rows_bound(mode, monkeypatch):
    seen = {}

    def build(config, model, parallelism, trainer_cls, *, row_token_bound, multimodal_rows):
        seen.update(bound=row_token_bound, multimodal=multimodal_rows, checkpointing=config.gradient_checkpointing)
        return "plan"

    monkeypatch.setattr(offline_plan, "build_gradient_checkpointing_plan_callback", build)
    trainer, added = _trainer()
    context = SimpleNamespace(parallelism_config=PLAIN, trainer_cls=object)
    config = SimpleNamespace(per_device_train_batch_size=ROW_BATCH, gradient_checkpointing=False)
    add_checkpointing_plan(
        trainer,
        SimpleNamespace(gradient_checkpointing_plan=mode),
        config,
        object(),
        context,
        gradient_checkpointing=True,
    )
    if mode == "auto":
        assert seen == {"bound": ROW_BOUND, "multimodal": False, "checkpointing": True} and added == ["plan"]
    else:
        assert seen == {} and added == []


def test_the_offline_script_builds_its_roster_with_the_plan_off_and_adds_it_after_the_trainer():
    source = (Path(__file__).resolve().parents[3] / "scripts/training/grpo/offline.py").read_text()
    assert 'plan_later.gradient_checkpointing_plan = "off"' in source
    nodes = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
    calls = sorted((n.lineno, n.func.id) for n in nodes)
    order = [name for _, name in calls if name in {"OfflineGRPOTrainer", "add_checkpointing_plan", "run_trainer"}]
    assert order == ["OfflineGRPOTrainer", "add_checkpointing_plan", "run_trainer"]


# --- the real token bound of the unpadded step ---------------------------------------------------------------------


def _tokens_fed(dataset: Dataset, rows: tuple[int, ...], share: float | None) -> int:
    """The tokens one micro-batch of ``rows`` feeds layer 0: the collated batch's real tokens as one packed row when
    ``unpadded_batch`` takes it at ``share``, else its padded ``rows * width`` (the trainer's own two paths)."""
    features = [dataset[i] | {"group_id": 0, "group_size": 1, "advantage": 0.0} for i in rows]
    batch = OfflineGRPODataCollatorWithPadding(pad_token_id=0)(features)
    _, mask, completion_width = OfflineGRPOTrainer._joined_rows(batch)
    taken = None if share is None else unpadded_batch(mask, completion_width, share)
    return mask.numel() if taken is None else sum(hi - lo for lo, hi in taken.spans[0])


def _bound(dataset: Dataset, rows_per_batch: int, share: float | None) -> int:
    args = SimpleNamespace(per_device_train_batch_size=rows_per_batch)
    return offline_row_token_bound(args, PLAIN, dataset, unpadded_share=share)


# Lengths with an empty completion, one token prompts (a one token span widens to two) and a long tail.
EDGE_PROMPTS, EDGE_COMPLETIONS = [1, 5, 2, 9, 1, 4, 12], [0, 3, 8, 1, 0, 6, 2]


@pytest.mark.parametrize("share", [None, 0.0, 0.1, 0.5, 0.9, 1.0])
def test_the_real_bound_covers_every_batch_of_a_split_the_collator_and_the_gate_feed(share):
    dataset = _tokenized(EDGE_PROMPTS, EDGE_COMPLETIONS)
    bound = _bound(dataset, 3, share)
    fed = [_tokens_fed(dataset, rows, share) for rows in combinations(range(len(EDGE_PROMPTS)), 3)]
    assert max(fed) <= bound <= padded_batch_bound(3, longest_rows(dataset))


def test_with_every_batch_unpadded_the_real_bound_is_met_by_the_batch_of_the_largest_rows():
    dataset = _tokenized(EDGE_PROMPTS, EDGE_COMPLETIONS)
    fed = max(_tokens_fed(dataset, rows, 0.0) for rows in combinations(range(len(EDGE_PROMPTS)), 3))
    assert fed == _bound(dataset, 3, 0.0) == sum(largest_real_row_lengths(dataset, 3))
    assert fed < padded_batch_bound(3, longest_rows(dataset))


@pytest.mark.parametrize("seed", range(40))
def test_the_real_bound_is_never_below_a_random_batch_of_a_random_split(seed):
    rng = random.Random(seed)
    rows = rng.randint(1, 60)
    prompts = [rng.choice([1, 1, rng.randint(1, 30), rng.randint(1, 512)]) for _ in range(rows)]
    completions = [rng.choice([0, rng.randint(1, 40), rng.randint(1, 1100)]) for _ in range(rows)]
    dataset = _tokenized(prompts, completions)
    rows_per_batch = rng.randint(1, min(rows, 9))
    share = rng.choice([None, 0.0, 0.05, 0.1, 0.3, 0.6, 0.95, 1.0])
    bound = _bound(dataset, rows_per_batch, share)
    for _ in range(40):
        picked = tuple(rng.sample(range(rows), rows_per_batch))
        assert _tokens_fed(dataset, picked, share) <= bound
    longest_first = tuple(sorted(range(rows), key=lambda i: -(prompts[i] + max(completions[i], 1))))[:rows_per_batch]
    assert (
        _tokens_fed(dataset, longest_first, share)
        <= bound
        <= padded_batch_bound(rows_per_batch, longest_rows(dataset))
    )


def test_the_real_bound_formula():
    lengths = [30, 20, 10, 5]
    assert real_batch_bound(2, lengths, 0.0) == 50
    assert real_batch_bound(2, lengths, 0.1) == math.ceil(50 / 0.9) == 56
    assert real_batch_bound(9, lengths, 0.0) == 65, "a batch cannot hold more rows than the split"
    assert real_batch_bound(2, lengths, -0.5) == 50, "a negative share takes every batch unpadded"
    assert real_batch_bound(2, lengths, 1.0) is None and real_batch_bound(2, [], 0.1) is None


def test_the_largest_real_lengths_count_an_empty_completion_as_one_token_over_chunks(monkeypatch):
    monkeypatch.setattr(offline_plan, "SCAN_BATCH", 3)
    dataset = _tokenized(EDGE_PROMPTS, EDGE_COMPLETIONS)
    expected = sorted((p + max(c, 1) for p, c in zip(EDGE_PROMPTS, EDGE_COMPLETIONS, strict=True)), reverse=True)
    assert largest_real_row_lengths(dataset, 4) == expected[:4]


def test_a_run_without_the_unpadded_step_keeps_the_padded_bound():
    dataset = _tokenized([512, 9, 40], [1110, 3, 7])
    assert _bound(dataset, ROW_BATCH, None) == padded_batch_bound(ROW_BATCH, longest_rows(dataset))
    assert _bound(dataset, ROW_BATCH, 1.0) == padded_batch_bound(ROW_BATCH, longest_rows(dataset))
    assert _bound(dataset, 2, 0.1) < padded_batch_bound(2, longest_rows(dataset))
    assert (
        offline_row_token_bound(SimpleNamespace(per_device_train_batch_size=2), PLAIN, None, unpadded_share=0.1)
        is None
    )


def test_the_world_takes_the_largest_rank_bound_so_one_padded_rank_keeps_the_padded_bound(monkeypatch):
    dataset = _tokenized([512, 9, 40], [1110, 3, 7])
    padded = padded_batch_bound(2, longest_rows(dataset))
    seen = []
    monkeypatch.setattr(offline_plan, "rank_max", lambda values: seen.append(values) or [max(values[0], padded)])
    assert _bound(dataset, 2, 0.1) == padded
    assert seen[0][0] < padded, "this rank alone priced its real tokens"


def _real_bound_trainer(share):
    return SimpleNamespace(
        _use_chunked_grpo_logprobs=True, _pp_runner=None, _unpadded_refusal=lambda: None, _share=share
    )


def test_the_trainer_reports_the_share_of_the_gate_it_scores_by(monkeypatch):
    gate = OfflineGRPOTrainer.unpadded_step_share
    trainer = _real_bound_trainer(None)
    monkeypatch.delenv("HALO_UNPADDED_GRPO", raising=False)
    monkeypatch.delenv("HALO_UNPADDED_MIN_SHARE", raising=False)
    assert gate(trainer) == 0.10
    monkeypatch.setenv("HALO_UNPADDED_MIN_SHARE", "0.25")
    assert gate(trainer) == 0.25
    monkeypatch.setenv("HALO_UNPADDED_GRPO", "0")
    assert gate(trainer) is None
    monkeypatch.setenv("HALO_UNPADDED_GRPO", "1")
    for change in (
        {"_use_chunked_grpo_logprobs": False},
        {"_pp_runner": object()},
        {"_unpadded_refusal": lambda: "no"},
    ):
        refused = _real_bound_trainer(None)
        refused.__dict__.update(change)
        assert gate(refused) is None


def test_the_plan_is_built_at_the_bound_of_the_gate_the_trainer_reports(monkeypatch):
    seen = {}

    def build(config, model, parallelism, trainer_cls, *, row_token_bound, multimodal_rows):
        seen["bound"] = row_token_bound
        return "plan"

    monkeypatch.setattr(offline_plan, "build_gradient_checkpointing_plan_callback", build)
    trainer, added = _trainer()
    trainer.unpadded_step_share = lambda: 0.0
    context = SimpleNamespace(parallelism_config=PLAIN, trainer_cls=object)
    config = SimpleNamespace(per_device_train_batch_size=ROW_BATCH, gradient_checkpointing=False)
    args = SimpleNamespace(gradient_checkpointing_plan="auto")
    add_checkpointing_plan(trainer, args, config, object(), context, gradient_checkpointing=True)
    real = sum(largest_real_row_lengths(trainer.train_dataset, ROW_BATCH))
    assert seen["bound"] == real == 512 + 1110 + 9 + 3 < ROW_BOUND and added == ["plan"]


@pytest.mark.parametrize("measured_tokens", [3_000, 4_100, 6_000])
def test_a_plan_priced_at_the_real_bound_keeps_at_least_the_layers_of_the_padded_bound(measured_tokens):
    """Synthetic bytes, the planner's own pricing: the bound the real tokens allow (the 3 largest rows of a split whose
    widest prompt and widest completion sit in other rows) is below the padded one, so it keeps more layers and its
    prediction fits the same budget. The kit row's own numbers are in the report."""
    padded, real = ROW_BOUND, 9_000
    kept_real, predicted_real, budget = _kept(measured_tokens, real)
    kept_padded, predicted_padded, _ = _kept(measured_tokens, padded)
    assert kept_real > kept_padded and predicted_real <= budget and predicted_padded <= budget
    assert kept_real <= LAYERS


def test_a_peak_read_at_a_larger_micro_batch_is_priced_from_the_fewest_tokens_and_never_scaled_down():
    """Every reading is priced from the micro-batch with the fewest tokens, so a peak taken at a larger one is scaled up
    by the bound over the fewest, never down. A step above the bound keeps every layer checkpointed instead (see
    ``test_a_measured_step_past_the_rows_bound_keeps_every_layer_checkpointed``)."""
    small = _step(4_000)
    large_peak = _step(6_000)
    mixed = dataclasses.replace(
        small, peak=large_peak.peak, head_phase_peak=large_peak.head_phase_peak, most_tokens=6_000
    )
    bound = 9_000
    from_small = price_at_token_bound(small, 4_000, bound)
    from_mixed = price_at_token_bound(mixed, 4_000, bound)
    assert from_mixed.head_phase_peak >= from_small.head_phase_peak
    assert abs(from_small.head_phase_peak - _step(bound).head_phase_peak) <= 8, "linear pricing reproduces the bound"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
