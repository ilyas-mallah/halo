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
from torch.utils.data import RandomSampler, SequentialSampler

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
    replayed_batch_tokens,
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
        (None, None, True),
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


def _trainer(*, padding_free: bool = True, dataset=None, order: type = SequentialSampler, size: int = BATCH, **args):
    """A trainer as a one-rank run builds it: batches of ``size`` pairs drawn by ``order`` from ``dataset``."""
    added = []
    args = {"gradient_accumulation_steps": 1, "dataloader_num_workers": 0, "dataloader_in_order": True, **args}
    trainer = smpo_trainer(padding_free=padding_free, per_device_train_batch_size=size, max_length=MAX_LENGTH, **args)
    trainer.add_callback = added.append
    trainer.train_dataset = dataset
    trainer._train_batch_size = size
    trainer._dataset_presharded = False
    trainer._get_train_sampler = lambda: order(dataset)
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
    assert smpo_row_token_bound(trainer, resumed=False) == BOUND


def test_the_row_bound_is_the_data_bound_and_never_exceeds_the_worst_case():
    trainer, _ = _trainer(dataset=_pairs(*PAIR_LENGTHS), order=RandomSampler)
    assert smpo_row_token_bound(trainer, resumed=False) == 63 < BOUND
    long_rows = _pairs(*[(MAX_LENGTH, MAX_LENGTH, MAX_LENGTH)] * BATCH)
    assert largest_pairs_tokens(long_rows, BATCH) == 4 * 40 > BOUND
    for order in (RandomSampler, SequentialSampler):
        trainer, _ = _trainer(dataset=long_rows, order=order)
        assert smpo_row_token_bound(trainer, resumed=False) == BOUND


def test_the_row_bound_is_the_largest_over_ranks_and_falls_back_when_any_rank_cannot_read(monkeypatch):
    trainer, _ = _trainer(dataset=_pairs(*PAIR_LENGTHS), order=RandomSampler)
    monkeypatch.setattr(smpo_plan, "rank_max", lambda values: [max(values[0], 70)])
    assert smpo_row_token_bound(trainer, resumed=False) == 70
    monkeypatch.setattr(smpo_plan, "rank_max", lambda values: [max(values[0], 10**6)])
    assert smpo_row_token_bound(trainer, resumed=False) == BOUND
    monkeypatch.setattr(smpo_plan, "rank_min", lambda values: [0])
    assert smpo_row_token_bound(trainer, resumed=False) == BOUND


@pytest.mark.parametrize(
    ("size", "replayed", "largest"), [(1, 20, 20), (2, 28, 35), (3, 43, 50), (4, 56, 63), (5, 76, 76)]
)
def test_the_exact_bound_is_the_largest_batch_of_the_sequential_order_and_under_the_largest_pairs_bound(
    size, replayed, largest
):
    """Batches of 13 15 | 15 13 | 20 at size 2 sum to 28, 28 and 20; the largest pairs (20, 15) sum to 35."""
    trainer, _ = _trainer(dataset=_pairs(*PAIR_LENGTHS), size=size)
    assert replayed_batch_tokens(trainer, resumed=False) == replayed
    assert largest_pairs_tokens(trainer.train_dataset, size) == largest
    assert smpo_row_token_bound(trainer, resumed=False) == min(replayed, largest, 2 * size * MAX_LENGTH)


def test_the_exact_bound_follows_the_hidden_points_batch_sizes_over_the_same_pairs():
    pairs = _pairs(*PAIR_LENGTHS)
    bounds = {size: smpo_row_token_bound(_trainer(dataset=pairs, size=size)[0], resumed=False) for size in (1, 2, 3)}
    assert bounds == {1: 20, 2: 28, 3: 43}


def test_the_exact_bound_is_agreed_as_the_largest_over_ranks_and_is_never_above_the_largest_pairs_bound(monkeypatch):
    trainer, _ = _trainer(dataset=_pairs(*PAIR_LENGTHS))
    monkeypatch.setattr(smpo_plan, "rank_max", lambda values: [max(values[0], 60)])
    assert smpo_row_token_bound(trainer, resumed=False) == 60
    monkeypatch.setattr(smpo_plan, "rank_max", lambda values: [max(values[0], 10**6)])
    assert smpo_row_token_bound(trainer, resumed=False) == BOUND


def _sampled_by(order):
    return lambda trainer: setattr(trainer, "_get_train_sampler", lambda: order(trainer.train_dataset))


def _set(**attributes):
    return lambda trainer: [setattr(trainer.args, name, value) for name, value in attributes.items()]


def _dealt_across_ranks(trainer):
    trainer.parallelism_config = SimpleNamespace(data_parallel_size=2)


@pytest.mark.parametrize(
    ("change", "why"),
    [
        (_sampled_by(RandomSampler), "RandomSampler"),
        (_sampled_by(type("Reordered", (SequentialSampler,), {})), "Reordered"),
        (lambda trainer: setattr(trainer, "_get_train_sampler", lambda: 1 / 0), "division by zero"),
        (_set(gradient_accumulation_steps=2), "gradient_accumulation_steps"),
        (_set(dataloader_num_workers=2, dataloader_in_order=False), "workers"),
        (lambda trainer: setattr(trainer, "_train_batch_size", 3), "per_device_train_batch_size"),
        (_dealt_across_ranks, "unsharded"),
    ],
    ids=["shuffled", "subclass", "sampler-raises", "accumulation", "workers", "batch-size", "dealt-across-ranks"],
)
def test_a_run_whose_batches_are_not_known_exactly_keeps_the_largest_pairs_bound_and_says_why(caplog, change, why):
    trainer, _ = _trainer(dataset=_pairs(*PAIR_LENGTHS))
    change(trainer)
    with caplog.at_level(logging.INFO, logger=smpo_plan.__name__):
        assert smpo_row_token_bound(trainer, resumed=False) == 63
    assert why in caplog.text and caplog.text.count("prices 63") == 1


def test_a_resumed_run_keeps_the_largest_pairs_bound(caplog):
    trainer, _ = _trainer(dataset=_pairs(*PAIR_LENGTHS))
    with caplog.at_level(logging.INFO, logger=smpo_plan.__name__):
        assert smpo_row_token_bound(trainer, resumed=True) == 63
    assert "resumes from a checkpoint" in caplog.text


def test_presharded_ranks_replay_their_own_shard_and_an_untokenized_split_replays_nothing():
    trainer, _ = _trainer(dataset=_pairs(*PAIR_LENGTHS))
    trainer.parallelism_config, trainer._dataset_presharded = SimpleNamespace(data_parallel_size=8), True
    assert smpo_row_token_bound(trainer, resumed=False) == 56
    trainer.train_dataset = _pairs(*PAIR_LENGTHS).remove_columns("rejected_input_ids")
    with pytest.raises(ValueError, match="no readable pair lengths"):
        replayed_batch_tokens(trainer, resumed=False)


def test_a_rank_that_cannot_replay_makes_every_rank_keep_the_largest_pairs_bound(monkeypatch):
    trainer, _ = _trainer(dataset=_pairs(*PAIR_LENGTHS))
    calls = []

    def one_rank_cannot_replay(values):
        calls.append(values)
        return [0] if len(calls) == 2 else values

    monkeypatch.setattr(smpo_plan, "rank_min", one_rank_cannot_replay)
    assert smpo_row_token_bound(trainer, resumed=False) == 63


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


def test_the_plan_keeps_a_layer_at_the_exact_bound_where_the_largest_pairs_bound_kept_none():
    """The same measured step and budget, priced at a hundred times each bound (56 exact, 63 largest pairs)."""
    step, budget, pairs = _measured_step(), 9_000, _pairs(*PAIR_LENGTHS)
    exact = smpo_row_token_bound(_trainer(dataset=pairs)[0], resumed=False)
    largest = smpo_row_token_bound(_trainer(dataset=pairs, order=RandomSampler)[0], resumed=False)
    kept = [
        len(resolve_kept_layers(price_at_token_bound(step, step.tokens, 100 * bound), budget, 8)[0])
        for bound in (largest, exact)
    ]
    assert (largest, exact, kept) == (63, 56, [0, 1])


@pytest.mark.parametrize(
    ("setting", "padding_free", "env", "built"),
    [
        ("auto", True, None, True),
        ("off", True, None, False),
        ("auto", False, None, False),
        (None, True, None, True),
        (None, True, "0", False),
        (None, False, None, False),
    ],
)
def test_the_plan_is_added_with_the_data_bound_for_a_padding_free_run_unless_it_is_turned_off(
    monkeypatch, caplog, setting, padding_free, env, built
):
    monkeypatch.delenv(CHECKPOINT_PLAN_ENV, raising=False)
    if env is not None:
        monkeypatch.setenv(CHECKPOINT_PLAN_ENV, env)
    seen = {}

    def build(config, model, parallelism, trainer_cls, *, row_token_bound, multimodal_rows):
        seen.update(bound=row_token_bound, multimodal=multimodal_rows, checkpointing=config.gradient_checkpointing)
        return "plan"

    monkeypatch.setattr(smpo_plan, "build_gradient_checkpointing_plan_callback", build)
    trainer, added = _trainer(padding_free=padding_free, dataset=_pairs(*PAIR_LENGTHS))
    context = SimpleNamespace(parallelism_config=SimpleNamespace(), trainer_cls=SMPOTrainer, resume_checkpoint=None)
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
        ({"bound": 56, "multimodal": False, "checkpointing": True}, ["plan"]) if built else ({}, [])
    )
    assert ("padded forward" in caplog.text) is (setting != "off" and env is None and not padding_free)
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
    bound = smpo_row_token_bound(trainer, resumed=False)
    step_tokens = [int(_flat_inputs(vocab, step)[1].sum()) for step in range(STEPS)]
    assert max(step_tokens) == bound < BOUND, "the exact bound is the largest real micro-batch, under the worst case"
    assert bound < largest_pairs_tokens(trainer.train_dataset, BATCH)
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


def test_the_guard_degrades_a_flat_micro_batch_past_the_bound_to_full_checkpointing_while_a_layer_is_kept(
    tmp_path, caplog
):
    callback = _callback(len(plan_layers(_model())), 2**40)
    model, trainer, _ = _train(tmp_path / "plan", callback=callback)
    kept = set(callback.plan.kept_layers)
    assert kept
    layers = plan_layers(model)
    inputs = _flat_inputs(model.config.vocab_size, 99, pairs=2 * BATCH)
    assert int(inputs[1].sum()) > BOUND
    with caplog.at_level(logging.WARNING):
        trainer._forward_padding_free(model, *inputs)
    assert all(layer.gradient_checkpointing for layer in layers)
    assert f"past the {BOUND} the checkpointing plan priced" in caplog.text
    trainer._forward_padding_free(model, *_flat_inputs(model.config.vocab_size, 0))
    assert {i for i, layer in enumerate(layers) if not layer.gradient_checkpointing} == kept
    callback.on_train_end(_Args(tmp_path / "plan"), SimpleNamespace(), None)
    with torch.no_grad():
        trainer._forward_padding_free(model, *inputs)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
