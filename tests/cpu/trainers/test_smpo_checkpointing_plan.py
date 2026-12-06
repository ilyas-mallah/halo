#!/usr/bin/env python
"""``gradient_checkpointing_plan: auto`` on SMPO's padding-free forward: the setting's resolution, the token bound the plan
is priced at, the plan callback the trainer is handed, and a tiny Nemotron-H whose losses and gradients do not move when
the plan keeps layers unchecked."""

import ast
import gc
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset

from halo.callbacks.gradient_checkpointing_plan import GradientCheckpointingPlanCallback
from halo.configs.parser import HaloArgumentParser
from halo.configs.preference import SMPOConfig, SMPOScriptArguments
from halo.data.collators.smpo import DataCollatorForSMPO, concatenate_pairs
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.gradient_checkpointing_plan import (
    PlanContext,
    StepMemory,
    plan_layers,
    price_at_token_bound,
    resolve_kept_layers,
)
from halo.models.segment_markers import segment_markers_for
from halo.trainers.preference import checkpointing_plan as smpo_plan
from halo.trainers.preference.checkpointing_plan import (
    CHECKPOINT_PLAN_ENV,
    add_smpo_checkpointing_plan,
    flat_token_bound,
    largest_pairs_tokens,
    smpo_plan_enabled,
    smpo_row_token_bound,
)
from halo.trainers.preference.smpo import SMPOTrainer
from tests.common.smpo_trainer import smpo_trainer
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model
from tests.cpu.callbacks.test_gradient_checkpointing_plan import _LiveBytes, _reader

PAD, STEPS = 0, 3
# Pairs of at most 4 prompt and 5 completion tokens, so a sequence fits max_length.
BATCH, MAX_LENGTH = 4, 10
BOUND = 2 * BATCH * MAX_LENGTH


@pytest.fixture(scope="module", autouse=True)
def _patched():
    apply_nemotron_h_patches()


@pytest.mark.parametrize(
    ("configured", "env", "enabled"),
    [
        (None, None, False),
        (None, "1", True),
        (None, "0", False),
        ("auto", None, True),
        ("auto", "0", True),
        ("off", None, False),
        ("off", "1", False),
    ],
)
def test_the_plan_resolves_from_the_explicit_setting_then_the_env_flag(monkeypatch, configured, env, enabled):
    monkeypatch.delenv(CHECKPOINT_PLAN_ENV, raising=False)
    if env is not None:
        monkeypatch.setenv(CHECKPOINT_PLAN_ENV, env)
    assert smpo_plan_enabled(configured) is enabled


def test_the_script_arguments_tell_an_unset_setting_from_an_explicit_one():
    parser = HaloArgumentParser((SMPOScriptArguments, SMPOConfig))
    base = {"dataset": "x", "output_dir": "out", "use_cpu": True, "bf16": False}
    parsed = {
        value: parser.parse_dict({**base, **({} if value is None else {"gradient_checkpointing_plan": value})})[0]
        for value in (None, "auto", "off")
    }
    assert {value: args.gradient_checkpointing_plan for value, args in parsed.items()} == {
        None: None,
        "auto": "auto",
        "off": "off",
    }


def _pairs(*lengths: tuple[int, int, int]) -> Dataset:
    """Tokenized pairs of the given (prompt, chosen, rejected) lengths."""
    return Dataset.from_dict(
        {
            "prompt_input_ids": [[1] * p for p, _, _ in lengths],
            "chosen_input_ids": [[2] * c for _, c, _ in lengths],
            "rejected_input_ids": [[3] * r for _, _, r in lengths],
        }
    )


# Flat tokens 2 * prompt + chosen + rejected: 13, 15, 15, 13 and 20.
PAIR_LENGTHS = ((3, 4, 3), (5, 2, 3), (2, 6, 5), (4, 3, 2), (9, 1, 1))


def _trainer(*, padding_free: bool = True, dataset=None):
    added = []
    trainer = smpo_trainer(padding_free=padding_free, per_device_train_batch_size=BATCH, max_length=MAX_LENGTH)
    trainer.add_callback = added.append
    trainer.train_dataset = dataset
    return trainer, added


def test_the_worst_case_is_two_sequences_a_pair_at_the_row_batch_and_length():
    args = SimpleNamespace(per_device_train_batch_size=4, max_length=4096)
    assert flat_token_bound(smpo_trainer(**vars(args))) == 32_768


@pytest.mark.parametrize(("pairs", "tokens"), [(1, 20), (2, 35), (4, 63), (5, 76), (9, 76)])
def test_the_data_bound_is_the_flat_tokens_of_the_largest_pairs(pairs, tokens):
    assert largest_pairs_tokens(_pairs(*PAIR_LENGTHS), pairs) == tokens


def test_the_data_bound_scans_a_split_in_several_chunks(monkeypatch):
    monkeypatch.setattr(smpo_plan, "SCAN_BATCH", 2)
    assert largest_pairs_tokens(_pairs(*PAIR_LENGTHS), 3) == 50


@pytest.mark.parametrize(
    "dataset",
    [
        None,
        _pairs(),
        _pairs(*PAIR_LENGTHS).remove_columns("rejected_input_ids"),
        _pairs(*PAIR_LENGTHS).to_iterable_dataset(),
        {"train": _pairs(*PAIR_LENGTHS)},
    ],
    ids=["none", "empty", "untokenized", "iterable", "split-dict"],
)
def test_a_split_without_readable_lengths_has_no_data_bound_and_prices_the_worst_case(dataset):
    assert largest_pairs_tokens(dataset, BATCH) is None
    trainer, _ = _trainer(dataset=dataset)
    assert smpo_row_token_bound(trainer) == BOUND


def test_the_row_bound_is_the_data_bound_and_never_exceeds_the_worst_case():
    trainer, _ = _trainer(dataset=_pairs(*PAIR_LENGTHS))
    assert smpo_row_token_bound(trainer) == 63 < BOUND
    long_rows = _pairs(*[(MAX_LENGTH, MAX_LENGTH, MAX_LENGTH)] * BATCH)
    assert largest_pairs_tokens(long_rows, BATCH) == 4 * 40 > BOUND
    trainer, _ = _trainer(dataset=long_rows)
    assert smpo_row_token_bound(trainer) == BOUND


def test_the_row_bound_is_the_largest_over_ranks_and_falls_back_when_any_rank_cannot_read(monkeypatch):
    trainer, _ = _trainer(dataset=_pairs(*PAIR_LENGTHS))
    monkeypatch.setattr(smpo_plan, "rank_max", lambda values: [max(values[0], 70)])
    assert smpo_row_token_bound(trainer) == 70
    monkeypatch.setattr(smpo_plan, "rank_max", lambda values: [max(values[0], 10**6)])
    assert smpo_row_token_bound(trainer) == BOUND
    monkeypatch.setattr(smpo_plan, "rank_min", lambda values: [0])
    assert smpo_row_token_bound(trainer) == BOUND


def _measured_step() -> StepMemory:
    """A step measured at 1000 tokens: 90 static, 8 layers whose kept activations grow 1.5 a token."""
    layers = 8
    return StepMemory(
        peak=100,
        head_phase_peak=95,
        layer_backward_peaks=(100,) * layers,
        optimizer_peak=90,
        layer_recompute_bytes=(1501,) * layers,
        layer_recompute_us=(5,) * layers,
        layer_input_bytes=1,
        reserved_peak=100,
        non_torch_bytes=0,
        static_bytes=90,
        tokens=1000,
    )


def test_the_plan_keeps_layers_at_the_data_bound_where_the_worst_case_bound_kept_none():
    step, budget = _measured_step(), 40_000
    worst, data = BOUND * 400, 3_200
    at_worst, _ = resolve_kept_layers(price_at_token_bound(step, step.tokens, worst), budget, 8)
    at_data, predicted = resolve_kept_layers(price_at_token_bound(step, step.tokens, data), budget, 8)
    assert (len(at_worst), len(at_data)) == (0, 8) and predicted <= budget


@pytest.mark.parametrize(
    ("setting", "padding_free", "built"),
    [("auto", True, True), ("off", True, False), ("auto", False, False), (None, True, False)],
)
def test_the_plan_is_added_with_the_data_bound_for_a_padding_free_run_that_asks_for_it(
    monkeypatch, caplog, setting, padding_free, built
):
    monkeypatch.delenv(CHECKPOINT_PLAN_ENV, raising=False)
    seen = {}

    def build(config, model, parallelism, trainer_cls, *, row_token_bound, multimodal_rows):
        seen.update(bound=row_token_bound, multimodal=multimodal_rows, checkpointing=config.gradient_checkpointing)
        return "plan"

    monkeypatch.setattr(smpo_plan, "build_gradient_checkpointing_plan_callback", build)
    trainer, added = _trainer(padding_free=padding_free, dataset=_pairs(*PAIR_LENGTHS))
    context = SimpleNamespace(parallelism_config=SimpleNamespace(), trainer_cls=SMPOTrainer)
    config = SimpleNamespace(gradient_checkpointing=False)
    with caplog.at_level(logging.INFO, logger=smpo_plan.__name__):
        add_smpo_checkpointing_plan(
            trainer,
            SimpleNamespace(gradient_checkpointing_plan=setting),
            config,
            object(),
            context,
            gradient_checkpointing=True,
        )
    assert (seen, added) == (
        ({"bound": 63, "multimodal": False, "checkpointing": True}, ["plan"]) if built else ({}, [])
    )
    assert ("padded forward" in caplog.text) is (setting == "auto" and not padding_free)
    assert config.gradient_checkpointing is False, "the trainer's own config stays as its constructor set it"


def test_the_script_builds_its_roster_with_the_plan_off_and_adds_it_after_the_trainer():
    source = (Path(__file__).resolve().parents[3] / "scripts/training/preference/smpo.py").read_text()
    assert 'plan_later.gradient_checkpointing_plan = "off"' in source
    nodes = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
    order = [n.func.id for n in sorted(nodes, key=lambda n: n.lineno)]
    wanted = {"SMPOTrainer", "add_smpo_checkpointing_plan", "run_trainer"}
    assert [name for name in order if name in wanted] == ["SMPOTrainer", "add_smpo_checkpointing_plan", "run_trainer"]


# ---- a tiny Nemotron-H through the real flat forward ----

OVERRIDES = {"hidden_dropout": 0.0, "attention_dropout": 0.0, "use_cache": False}


def _model():
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["nemotron_h"], overrides=OVERRIDES).train()
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    model.enable_input_require_grads()
    return model


def _rows(vocab_size: int, step: int, pairs: int = BATCH) -> list[dict[str, list[int]]]:
    """The step's pairs of unequal lengths."""
    generator = torch.Generator().manual_seed(step)

    def ids(low, high):
        return torch.randint(
            3, vocab_size, (int(torch.randint(low, high, (1,), generator=generator)),), generator=generator
        )

    return [
        {
            "prompt_input_ids": ids(2, 5).tolist(),
            "chosen_input_ids": ids(1, 6).tolist(),
            "rejected_input_ids": ids(1, 6).tolist(),
        }
        for _ in range(pairs)
    ]


def _flat_inputs(vocab_size: int, step: int, pairs: int = BATCH):
    """The collator's pairs, concatenated and ready for the flat forward."""
    rows = _rows(vocab_size, step, pairs)
    concat = concatenate_pairs(DataCollatorForSMPO(pad_token_id=PAD).torch_call(rows), PAD, 1)
    return concat["input_ids"], concat["attention_mask"], concat["labels"], concat["num_chosen"]


def _loss_and_logps(trainer, model, step: int):
    out = trainer._forward_padding_free(model, *_flat_inputs(model.config.vocab_size, step))
    logps = torch.cat([out["chosen_logps"], out["rejected_logps"]])
    return out["chosen_sft_loss"] + logps.mean(), logps


def _flat_trainer(model):
    trainer, _ = _trainer()
    trainer._segment_markers = segment_markers_for(model.config)
    return trainer


class _Args:
    def __init__(self, output_dir):
        self.output_dir = str(output_dir)


def _train(tmp_path, *, callback=None, steps: int = STEPS):
    """Weights, per-step losses and log-probs after ``steps`` steps in the Trainer's hook order."""
    gc.collect()
    model, tracker = _model(), _LiveBytes()
    trainer, optimizer = _flat_trainer(model), torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=True)
    args, state, trace = _Args(tmp_path), SimpleNamespace(global_step=0), []
    if callback is not None:
        callback.reader = _reader(tracker)
    for step in range(steps):
        if callback is not None:
            callback.on_step_begin(args, state, None, model=model)
        with tracker:
            loss, logps = _loss_and_logps(trainer, model, step)
            loss.backward()
            if callback is not None:
                callback.on_pre_optimizer_step(args, state, None)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        trace.append((loss.detach(), logps.detach()))
        state.global_step += 1
        if callback is not None:
            callback.on_step_end(args, state, None, model=model)
    return model, trainer, trace


def _callback(num_layers: int, total_device_bytes: int, bound: int = BOUND) -> GradientCheckpointingPlanCallback:
    context = PlanContext(
        num_layers=num_layers,
        gradient_checkpointing=True,
        every_n_layers_configured=False,
        offload=False,
        pp_size=1,
        torch_compile=False,
        trains_on_generated_rollouts=False,
        auto_find_batch_size=False,
        row_token_bound=bound,
        multimodal_rows=False,
        ep_group_size=1,
        looped_layers=False,
        cuda=True,
    )
    return GradientCheckpointingPlanCallback(context, total_device_bytes=total_device_bytes)


def test_a_plan_that_keeps_layers_leaves_every_loss_logp_and_weight_where_full_checkpointing_has_them(tmp_path):
    reference_model, _, reference = _train(tmp_path / "full")
    layers = len(plan_layers(reference_model))
    callback = _callback(layers, 2**40)
    planned_model, _, planned = _train(tmp_path / "plan", callback=callback)
    assert 0 < len(callback.plan.kept_layers) <= layers, "a roomy device keeps layers unchecked"
    for (loss, logps), (ref_loss, ref_logps) in zip(planned, reference, strict=True):
        torch.testing.assert_close(loss, ref_loss, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(logps, ref_logps, atol=1e-5, rtol=1e-5)
    for (name, weight), reference_weight in zip(
        planned_model.named_parameters(), reference_model.parameters(), strict=True
    ):
        torch.testing.assert_close(weight, reference_weight, atol=1e-5, rtol=1e-5, msg=name)


def test_a_plan_at_the_data_bound_keeps_layers_and_leaves_losses_logps_and_weights_where_full_checkpointing_has_them(
    tmp_path,
):
    reference_model, _, reference = _train(tmp_path / "full")
    vocab = reference_model.config.vocab_size
    rows = [row for step in range(STEPS) for row in _rows(vocab, step)]
    trainer, _ = _trainer(dataset=Dataset.from_list(rows))
    bound = smpo_row_token_bound(trainer)
    step_tokens = [int(_flat_inputs(vocab, step)[1].sum()) for step in range(STEPS)]
    assert max(step_tokens) <= bound < BOUND, "the data bound holds every micro-batch, under the worst case"
    callback = _callback(len(plan_layers(reference_model)), 2**40, bound)
    planned_model, _, planned = _train(tmp_path / "plan", callback=callback)
    assert callback.plan.kept_layers
    for (loss, logps), (ref_loss, ref_logps) in zip(planned, reference, strict=True):
        torch.testing.assert_close(loss, ref_loss, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(logps, ref_logps, atol=1e-5, rtol=1e-5)
    for (name, weight), reference_weight in zip(
        planned_model.named_parameters(), reference_model.parameters(), strict=True
    ):
        torch.testing.assert_close(weight, reference_weight, atol=1e-5, rtol=1e-5, msg=name)
    callback.on_train_end(_Args(tmp_path / "plan"), SimpleNamespace(), None)


def test_the_guard_raises_on_a_flat_micro_batch_past_the_bound_while_a_layer_is_kept(tmp_path):
    callback = _callback(len(plan_layers(_model())), 2**40)
    model, trainer, _ = _train(tmp_path / "plan", callback=callback)
    assert callback.plan.kept_layers
    inputs = _flat_inputs(model.config.vocab_size, 99, pairs=2 * BATCH)
    assert int(inputs[1].sum()) > BOUND
    with pytest.raises(RuntimeError, match=rf"past the {BOUND} the checkpointing plan priced"):
        trainer._forward_padding_free(model, *inputs)
    callback.on_train_end(_Args(tmp_path / "plan"), SimpleNamespace(), None)
    with torch.no_grad():
        trainer._forward_padding_free(model, *inputs)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
