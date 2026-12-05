"""Offline GRPO passes ``gradient_checkpointing_plan: auto`` a token bound read from its tokenized rows, so the planner
prices the largest micro-batch and keeps layers unchecked, and falls back to full recompute where no bound is known."""

import ast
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
    longest_rows,
    offline_row_token_bound,
    padded_batch_bound,
    row_token_bound_refusal,
)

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
    return SimpleNamespace(train_dataset=_tokenized([512, 9], [1110, 3]), add_callback=added.append), added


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
