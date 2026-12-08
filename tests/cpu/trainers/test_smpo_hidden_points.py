#!/usr/bin/env python
"""The SMPO levers the final head turns on, at the per-rank batches a hidden point can run: 4096 x 1 to x 3 (the kit CLI's
selectable shapes below the fixed 4096 x 4) and 5 (one beyond). Each lever runs its CPU path at batch 1, 2, 3 and 5: rank
balance (gloo ranks), the checkpointing plan's exact bound and guard, the prompt skip with short and empty prompts, the W26
sweep, the padding-free varlen set of a lone pair, and the DeepEP arena headroom at tiny needs."""

import logging
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from datasets import Dataset
from transformers import modeling_flash_attention_utils as flash_utils

from halo.callbacks.gradient_checkpointing_plan import install_token_bound_guard
from halo.data.collators.smpo import DataCollatorForSMPO
from halo.distributed.expert_parallel.deepep import capacity as capacity_mod
from halo.distributed.expert_parallel.deepep.capacity import (
    ARENA_HEADROOM,
    EP_CAPACITY_ALIGN,
    aligned_dispatch_ceiling,
    arena_capacity,
    set_arena_headroom_default,
)
from halo.models import segment_markers
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.gradient_checkpointing_plan import (
    StepMemory,
    apply_checkpointing_policy,
    extrapolation_margin,
    plan_budget_bytes,
    plan_layers,
    price_at_token_bound,
    resolve_kept_layers,
)
from halo.models.segment_markers import SegmentMarkers, segment_markers_for
from halo.trainers.preference import checkpointing_plan as smpo_plan
from halo.trainers.preference import smpo_rank_balance as rank_balance
from halo.trainers.preference.checkpointing_plan import replayed_batch_tokens, smpo_row_token_bound
from halo.trainers.preference.smpo import PADDING_FREE_ARENA_HEADROOM
from halo.trainers.preference.smpo_rank_balance import rank_balance_applies, regroup_pairs
from tests.common.gloo import run_gloo_ranks
from tests.common.packed_flash_varlen import install_reference_flash
from tests.common.parallelism import make_parallelism_config
from tests.common.segment_isolation import PAD_ID, PAIRS, lone_document_logps, preference_batch, tiny_model
from tests.common.smpo_trainer import smpo_trainer
from tests.cpu.callbacks.test_gradient_checkpointing_plan import _LiveBytes, _reader
from tests.cpu.parallelism.test_ep_defer_dp_params import WORLD as SWEEP_WORLD
from tests.cpu.parallelism.test_ep_defer_dp_params import _ep_config, _sweep_path
from tests.cpu.parallelism.test_ep_defer_dp_params import _model as _sweep_model
from tests.cpu.trainers.test_smpo_checkpointing_plan import (
    MAX_LENGTH,
    _Args,
    _callback,
    _flat_inputs,
    _flat_trainer,
    _pairs,
)
from tests.cpu.trainers.test_smpo_checkpointing_plan import (
    _model as _plan_model,
)
from tests.cpu.trainers.test_smpo_checkpointing_plan import (
    _rows as _plan_rows,
)
from tests.cpu.trainers.test_smpo_checkpointing_plan import (
    _trainer as _plan_trainer,
)
from tests.cpu.trainers.test_smpo_prompt_skip_nemotron_h import CLIPPED as SKIP_CLIPPED
from tests.cpu.trainers.test_smpo_prompt_skip_nemotron_h import _model as _skip_model
from tests.cpu.trainers.test_smpo_prompt_skip_nemotron_h import _run as _skip_run
from tests.cpu.trainers.test_smpo_rank_balance import CLIPPED, PAD, TOLERANCE, WORLD, _collate, _model, _step

# The hidden points' per-rank batches (4096 x 1 to x 3) and one beyond; the kit's own 4096 x 4 has its own tests.
BATCHES = (1, 2, 3, 5)
FA2 = "flash_attention_2"
_FLASH_STATE = (
    "_loaded_implementation",
    "_flash_fn",
    "_flash_varlen_fn",
    "_flash_with_kvcache_fn",
    "_process_flash_kwargs_fn",
    "_is_packed_sequence",
    "_prepare_from_posids",
    "_upad_input",
)


@pytest.fixture(scope="module", autouse=True)
def _patched():
    apply_nemotron_h_patches()


@pytest.fixture
def _flash_state(monkeypatch):
    for name in _FLASH_STATE:
        monkeypatch.setattr(flash_utils, name, getattr(flash_utils, name))
    monkeypatch.setattr(segment_markers, "GDN_SEGMENT_AWARE_BACKENDS", (("fla", lambda: True),))


# ---- rank balance ----


def _lengths(pairs: int, long_rank: int) -> list[tuple[int, int, int]]:
    """``WORLD * pairs`` (prompt, chosen, rejected) lengths: ``long_rank`` holds pairs three times the size of every
    other rank's, which are all shorter, so the sampler's split is imbalanced and the deal has something to move."""
    return [
        (2 + scale * (4 + i), 1 + scale * (2 + i % 3), 2 + scale * (2 + i % 2))
        for rank in range(WORLD)
        for i in range(pairs)
        for scale in [3 if rank == long_rank else 1]
    ]


def _balance_worker(rank: int, pairs: int, long_rank: int) -> None:
    apply_nemotron_h_patches()
    model = _model()
    generator = torch.Generator().manual_seed(7)
    rows = [
        {
            key: torch.randint(3, model.config.vocab_size, (length,), generator=generator).tolist()
            for key, length in zip(
                ("prompt_input_ids", "chosen_input_ids", "rejected_input_ids"), lengths, strict=True
            )
        }
        for lengths in _lengths(pairs, long_rank)
    ]
    local = _collate(rows[rank * pairs : (rank + 1) * pairs])
    trainer = smpo_trainer(pad_token_id=PAD, padding_free=True, **CLIPPED)
    trainer._segment_markers = segment_markers_for(model.config)
    with patch.object(rank_balance, "all_gather_cat", wraps=rank_balance.all_gather_cat) as gathers:
        regrouped, shares = regroup_pairs(local, PAD, ranks=WORLD, rank=rank)
    if pairs == 1:
        # One pair a rank deals every pair back to a rank of the same load: the batch is kept after one gather.
        assert regrouped is local and shares is None and gathers.call_count == 1
        return
    assert shares is not None and gathers.call_count == 2
    base_grads, base = _step(trainer, model, local, None)
    grads, balanced = _step(trainer, model, regrouped, shares)
    for key in base:
        assert balanced[key] == pytest.approx(base[key], abs=TOLERANCE, rel=TOLERANCE), key
    torch.testing.assert_close(grads, base_grads, atol=TOLERANCE, rtol=TOLERANCE)


@pytest.mark.parametrize(
    ("pairs", "long_rank"),
    [(1, 0), (2, 0), (2, WORLD - 1), (3, 0), (3, WORLD - 1), (5, 0), (5, WORLD - 1)],
    ids=lambda value: str(value),
)
def test_rank_balance_is_off_or_exact_and_never_hangs_at_each_hidden_batch(pairs, long_rank):
    """Batch 1: no-op after one gather. Batches 2, 3 and 5: two equal-shaped gathers and the sampler's loss, gradients
    and signals, with the busy rank first or last and every other rank's pairs all shorter."""
    run_gloo_ranks(_balance_worker, WORLD, pairs, long_rank)


@pytest.mark.parametrize(("pairs", "applies"), [(1, False), (2, True), (3, True), (5, True)])
def test_the_regroup_is_built_only_from_two_pairs_a_rank(pairs, applies):
    args = SimpleNamespace(padding_free=True, per_device_train_batch_size=pairs)
    assert rank_balance_applies(args, make_parallelism_config(world_size=8, ep_size=8), ranks=8) is applies


# ---- the checkpointing plan ----


def _logged_step(tokens: int = 2734) -> StepMemory:
    """A step measured at ``tokens`` (2,734 in the kit's logged one) in the shape of the kit's logged step
    (a control run: 24.41 GiB static, 36.85 GiB fully checkpointed peak at 2,734 tokens, 52 layers whose recompute
    holds 1 to 3 GiB at 10,849 tokens), its activations scaled to ``tokens``."""
    gib = 2**30
    recompute = [int((1.9 + 0.02 * (i % 7)) * gib * tokens / 10_849) for i in range(52)]
    peak = int((24.41 + (36.85 - 24.41) * tokens / 2734) * gib)
    return StepMemory(
        peak=peak,
        head_phase_peak=int((24.41 + (36.0 - 24.41) * tokens / 2734) * gib),
        layer_backward_peaks=(peak,) * 52,
        optimizer_peak=int(26 * gib),
        layer_recompute_bytes=tuple(recompute),
        layer_recompute_us=tuple(1000 + 10 * (i % 5) for i in range(52)),
        layer_input_bytes=2 * 2688 * tokens,
        reserved_peak=int(peak * 1.118),
        non_torch_bytes=0,
        static_bytes=int(24.41 * gib),
        tokens=tokens,
    )


@pytest.mark.parametrize("size", [*BATCHES, 4])
def test_the_exact_bound_prices_between_zero_and_all_layers_and_never_raises(size, capsys):
    """The bound is a positive token count at every batch (never above the worst case), pricing at it neither divides by
    zero nor keeps a negative count, and a bound the budget cannot hold keeps no layer without raising."""
    lengths = [(3 + i % 5, 2 + i % 4, 3 + i % 3) for i in range(12)]
    trainer, _ = _plan_trainer(dataset=_pairs(*lengths), size=size)
    bound = smpo_row_token_bound(trainer, resumed=False)
    assert 0 < bound <= 2 * size * MAX_LENGTH
    step, budget = _logged_step(), int(113.68 * 2**30)
    for tokens in (bound, 1, 10 * bound, 100 * bound):
        kept, predicted = resolve_kept_layers(price_at_token_bound(step, step.tokens, tokens), budget, 52)
        assert 0 <= len(kept) <= 52
        assert len(kept) == 0 or predicted <= budget
    kept, _ = resolve_kept_layers(price_at_token_bound(step, step.tokens, bound), -1, 52)
    assert kept == frozenset(), "no budget: full checkpointing, not an error"
    print(
        f"batch {size}: bound {bound}, kept {len(resolve_kept_layers(price_at_token_bound(step, step.tokens, bound), budget, 52)[0])}"
    )
    assert capsys.readouterr().out.startswith("batch")


GATE_GIB, RESERVED_OVER_ALLOCATED = 131, 1.118


def _kept_with_margin(measured: int, bound: int) -> tuple[int, int, float]:
    """Layers kept and predicted allocated GiB at ``bound`` tokens priced from a step of ``measured`` tokens, with the
    plan's margin, against the kit's 113.68 GiB budget; and the margin."""
    step, gib = _logged_step(measured), 2**30
    margin = extrapolation_margin(bound, measured)
    kept, predicted = resolve_kept_layers(
        price_at_token_bound(step, measured, bound), int(113.68 * gib) - int(int(113.68 * gib) * margin), 52
    )
    return len(kept), predicted / gib, margin


def test_the_margin_is_nothing_up_to_four_times_the_measured_tokens_then_ramps_to_a_tenth():
    assert [extrapolation_margin(tokens, 100) for tokens in (1, 100, 399, 400)] == [0.0, 0.0, 0.0, 0.0]
    assert extrapolation_margin(500, 100) == pytest.approx(0.04)
    assert extrapolation_margin(650, 100) == extrapolation_margin(2300, 100) == pytest.approx(0.10)
    assert extrapolation_margin(10, 0) == 0.10, "no measured tokens is not a division by zero"
    step, budget = _logged_step(), 2**40
    assert plan_budget_bytes(step, budget, 8, expandable_segments=True) == plan_budget_bytes(
        step, budget, 8, expandable_segments=True, margin=0.0
    )
    full = plan_budget_bytes(step, budget, 8, expandable_segments=True)
    assert plan_budget_bytes(step, budget, 8, expandable_segments=True, margin=0.1) == full - int(full * 0.1)


def test_the_margin_leaves_the_kit_row_priced_at_four_times_alone_and_cuts_a_23x_extrapolation_under_the_gate(capsys):
    """4096 x 4 prices 10,849 tokens from 2,734 (3.97x): the margin is 0 and the kept layers are those of the plain
    budget. 4096 x 1 prices 6,772 from 297 (22.8x): a tenth of the budget goes, fewer layers are kept, and the predicted
    reserved peak is under 90 percent of the 131 GiB gate (118 GiB)."""
    kept, _, margin = _kept_with_margin(2734, 10_849)
    plain, _ = resolve_kept_layers(price_at_token_bound(_logged_step(), 2734, 10_849), int(113.68 * 2**30), 52)
    assert margin == 0 and kept == len(plain) > 0
    kept_exact, _, margin = _kept_with_margin(2734, 4 * 2734)
    assert margin == 0 and kept_exact > 0

    kept_one, predicted_one, margin_one = _kept_with_margin(297, 6_772)
    plain_one, plain_predicted = resolve_kept_layers(
        price_at_token_bound(_logged_step(297), 297, 6_772), int(113.68 * 2**30), 52
    )
    assert margin_one == pytest.approx(0.10)
    assert kept_one < len(plain_one)
    assert (
        predicted_one * RESERVED_OVER_ALLOCATED <= 0.9 * GATE_GIB < plain_predicted / 2**30 * RESERVED_OVER_ALLOCATED
    )
    print(f"4x: kept {kept}; 22.8x: kept {len(plain_one)} -> {kept_one}, reserved {predicted_one * 1.118:.1f} GiB")
    assert capsys.readouterr().out.startswith("4x:")


def _train_pairs(tmp_path, pairs: int, *, callback=None, steps: int = 3):
    """Weights and per-step losses of ``steps`` steps of ``pairs`` pairs, in the Trainer's hook order."""
    model, tracker = _plan_model(), _LiveBytes()
    trainer, optimizer = _flat_trainer(model), torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=True)
    args, state, losses = _Args(tmp_path), SimpleNamespace(global_step=0), []
    if callback is not None:
        callback.reader = _reader(tracker)
    for step in range(steps):
        if callback is not None:
            callback.on_step_begin(args, state, None, model=model)
        with tracker:
            out = trainer._forward_padding_free(model, *_flat_inputs(model.config.vocab_size, step, pairs))
            loss = out["chosen_sft_loss"] + torch.cat([out["chosen_logps"], out["rejected_logps"]]).mean()
            loss.backward()
            if callback is not None:
                callback.on_pre_optimizer_step(args, state, None)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        losses.append(loss.detach())
        state.global_step += 1
        if callback is not None:
            callback.on_step_end(args, state, None, model=model)
    return model, trainer, losses


@pytest.mark.parametrize("pairs", BATCHES)
def test_the_plan_at_the_exact_bound_keeps_the_numbers_and_the_guard_degrades_past_it(tmp_path, pairs, capsys, caplog):
    """A plan priced at the exact bound of ``pairs`` pairs keeps layers and leaves the losses where full checkpointing has
    them; a micro-batch above the bound runs every layer checkpointed and never raises, and the next one has the kept
    layers again; a bound the first measured step already exceeds keeps every layer checkpointed and warns."""
    _, _, reference = _train_pairs(tmp_path / "full", pairs)
    vocab = _plan_model().config.vocab_size
    rows = [row for step in range(3) for row in _plan_rows(vocab, step, pairs)]
    trainer, _ = _plan_trainer(dataset=Dataset.from_list(rows), size=pairs)
    bound = smpo_row_token_bound(trainer, resumed=False)
    assert bound == max(int(_flat_inputs(vocab, step, pairs)[1].sum()) for step in range(3)) > 0

    callback = _callback(len(plan_layers(_plan_model())), 2**40, bound)
    model, flat, planned = _train_pairs(tmp_path / "plan", pairs, callback=callback)
    assert callback.plan.kept_layers
    for loss, ref in zip(planned, reference, strict=True):
        torch.testing.assert_close(loss, ref, atol=1e-5, rtol=1e-5)

    over = _flat_inputs(vocab, 99, pairs=pairs + 1 + pairs)
    assert int(over[1].sum()) > bound
    layers, kept = plan_layers(model), set(callback.plan.kept_layers)

    def kept_now():
        return {index for index, layer in enumerate(layers) if not layer.gradient_checkpointing}

    assert kept_now() == kept
    with caplog.at_level(logging.WARNING):
        flat._forward_padding_free(model, *over)
    assert kept_now() == set(), "past the bound every layer is checkpointed, and nothing raises"
    assert f"past the {bound} the checkpointing plan priced" in caplog.text
    flat._forward_padding_free(model, *_flat_inputs(vocab, 0, pairs))
    assert kept_now() == kept, "the next micro-batch within the bound has the plan's layers again"
    print(f"batch {pairs}: bound {bound}, past it every layer checkpointed, then {len(kept)} kept again")
    callback.on_train_end(_Args(tmp_path / "plan"), SimpleNamespace(), None)

    tight = _callback(len(plan_layers(_plan_model())), 2**40, 1)
    with caplog.at_level(logging.WARNING):
        _, _, _ = _train_pairs(tmp_path / "tight", pairs, callback=tight)
    assert tight.plan.kept_layers == () and "keeps every layer checkpointed" in caplog.text
    assert capsys.readouterr().out.startswith(f"batch {pairs}:")


def test_the_guard_is_a_forward_pre_hook_that_a_removed_handle_ends():
    model = _plan_model()
    layers = plan_layers(model)
    apply_checkpointing_policy(model, {0})
    handle = install_token_bound_guard(model, 1, {0})
    flat = _flat_trainer(model)
    flat._forward_padding_free(model, *_flat_inputs(model.config.vocab_size, 0, 1))
    assert all(layer.gradient_checkpointing for layer in layers)
    handle.remove()
    apply_checkpointing_policy(model, {0})
    flat._forward_padding_free(model, *_flat_inputs(model.config.vocab_size, 0, 1))
    assert not layers[0].gradient_checkpointing


def test_the_replay_at_one_pair_a_batch_is_the_largest_single_pair():
    trainer, _ = _plan_trainer(dataset=_pairs((3, 4, 3), (5, 2, 3), (9, 1, 1)), size=1)
    assert (
        replayed_batch_tokens(trainer, resumed=False) == smpo_plan.largest_pairs_tokens(trainer.train_dataset, 1) == 20
    )


# ---- the prompt skip ----


def _one_pair(prompt: list[int], chosen: list[int], rejected: list[int]) -> dict[str, torch.Tensor]:
    row = {"prompt_input_ids": prompt, "chosen_input_ids": chosen, "rejected_input_ids": rejected}
    return DataCollatorForSMPO(pad_token_id=PAD).torch_call([row])


@pytest.mark.parametrize(
    ("prompt", "chosen", "rejected"),
    [([5], [6], [7]), ([5], [6, 7, 8, 9], [7]), ([5, 6, 7, 8, 9, 10, 11], [6], [7, 8]), ([5, 6], [7, 8], [9, 10, 11])],
    ids=["one token each", "one token prompt", "short completions", "two token prompt"],
)
def test_the_prompt_skip_scores_one_short_pair_as_the_all_position_forward_does(monkeypatch, prompt, chosen, rejected):
    """Batch 1 with the shortest pairs a document can be: the kept positions are the completions' tokens, exactly."""
    model = _skip_model(False)
    batch = _one_pair(prompt, chosen, rejected)
    full = _skip_run(monkeypatch, model, batch, skip=False, **SKIP_CLIPPED)
    kept = _skip_run(monkeypatch, model, batch, skip=True, **SKIP_CLIPPED)
    assert kept.logits_rows == len(chosen) + len(rejected) <= full.logits_rows
    for key in full.stats:
        torch.testing.assert_close(kept.stats[key], full.stats[key], atol=TOLERANCE, rtol=TOLERANCE, msg=key)
    torch.testing.assert_close(kept.grad, full.grad, atol=TOLERANCE, rtol=TOLERANCE)


def test_the_prompt_skip_on_an_empty_prompt_drops_each_documents_first_token_and_does_not_raise(monkeypatch):
    """An empty prompt (the kit's data has none): the first completion token has position 0, which is never scored, so
    both forwards count one token fewer a document and still agree."""
    model = _skip_model(False)
    batch = _one_pair([5], [6, 7, 8], [9, 10])
    batch["prompt_input_ids"] = batch["prompt_input_ids"][:, :0]
    batch["prompt_attention_mask"] = batch["prompt_attention_mask"][:, :0]
    full = _skip_run(monkeypatch, model, batch, skip=False, **SKIP_CLIPPED)
    kept = _skip_run(monkeypatch, model, batch, skip=True, **SKIP_CLIPPED)
    assert kept.logits_rows == (3 - 1) + (2 - 1)
    for key in full.stats:
        torch.testing.assert_close(kept.stats[key], full.stats[key], atol=TOLERANCE, rtol=TOLERANCE, msg=key)


# ---- W26 ----


def _sweep_worker(rank: int) -> None:
    """Batch 1: a rank whose single pair reached none of the layers' parameters has no grad at all, and another's are
    zero. The sweep agrees presence and zero-fills, so every rank reduces the same buckets."""
    shapes = ((128, 16), (24, 16), (16, 24))
    model = _sweep_model(3, shapes)
    for layer in model:
        for param in layer.dp_averaged_trainable_params():
            param.grad = None if rank == SWEEP_WORLD - 1 else torch.full(param.shape, float(rank), dtype=param.dtype)
    _sweep_path(model, _ep_config(world=SWEEP_WORLD))
    expected = sum(range(SWEEP_WORLD - 1)) / SWEEP_WORLD
    for layer in model:
        for param in layer.dp_averaged_trainable_params():
            assert param.grad is not None and torch.equal(param.grad, torch.full_like(param.grad, expected))


def test_the_w26_sweep_reduces_when_one_pair_a_rank_leaves_ranks_without_grads():
    run_gloo_ranks(_sweep_worker, SWEEP_WORLD)


# ---- padding-free varlen ----


def _lone_pair_logps(model, trainer, batch):
    kwargs: list[dict] = []
    handle = model.register_forward_pre_hook(lambda _m, _a, kw: kwargs.append(dict(kw)), with_kwargs=True)
    try:
        with torch.no_grad():
            out = trainer.concatenated_forward(model, batch)
    finally:
        handle.remove()
    return torch.cat([out["chosen_logps"], out["rejected_logps"]]), kwargs[0]


@pytest.mark.usefixtures("_flash_state")
def test_a_lone_pair_hands_the_varlen_set_of_its_two_documents_and_scores_as_in_a_larger_batch():
    """Batch 1: cu_seq_lens of one pair are [0, prompt + chosen, 2 prompt + chosen + rejected], and the pair's log-probs equal
    the same pair run alone and inside the three-pair batch."""
    model = tiny_model("qwen3", FA2)
    install_reference_flash(attn_implementation=FA2)
    trainer = smpo_trainer(pad_token_id=PAD_ID, padding_free=True)
    trainer._segment_markers = SegmentMarkers(cu_seq_lens=True)
    prompt, chosen, rejected = PAIRS[0]
    logps, kwargs = _lone_pair_logps(model, trainer, _one_pair(prompt, chosen, rejected))
    cu = [0, len(prompt) + len(chosen), 2 * len(prompt) + len(chosen) + len(rejected)]
    assert kwargs["cu_seq_lens_q"].tolist() == kwargs["cu_seq_lens_k"].tolist() == cu
    assert kwargs["cu_seq_lens_q"].dtype == torch.int32
    assert kwargs["max_length_q"] == max(cu[1], cu[2] - cu[1])
    lone = lone_document_logps(model)
    torch.testing.assert_close(logps, lone[[0, 3]], atol=1e-5, rtol=1e-5)
    three, _ = _lone_pair_logps(model, trainer, preference_batch())
    torch.testing.assert_close(logps, three[[0, 3]], atol=1e-5, rtol=1e-5)


# ---- the DeepEP arena headroom ----


@pytest.mark.parametrize("needed", [256, 512, 1024, 2816, 5888, 7168, 12288])
def test_the_smpo_arena_floor_stays_aligned_and_inside_the_ceiling_at_tiny_batches(monkeypatch, needed):
    """Headroom 3.0 builds at least 3 x the first need rounded up to the 256 token alignment, never below the need, and
    where a ceiling exists never above it unless the need alone is."""
    monkeypatch.delenv("HALO_DEEPEP_ARENA_HEADROOM", raising=False)
    monkeypatch.setattr(capacity_mod, "_default_arena_headroom", ARENA_HEADROOM)
    set_arena_headroom_default(PADDING_FREE_ARENA_HEADROOM)
    built = arena_capacity(needed, spans_domains=False)
    assert built % EP_CAPACITY_ALIGN == 0 and built >= 3 * needed
    ceiling = aligned_dispatch_ceiling(spans_domains=True)
    across = arena_capacity(needed, spans_domains=True)
    assert across % EP_CAPACITY_ALIGN == 0 and across >= needed and across <= max(ceiling, needed)


@pytest.mark.parametrize(("first", "largest"), [(2816, 5888), (4864, 7680), (5888, 11520), (8960, 12288)])
def test_the_arena_built_for_the_first_forward_holds_the_runs_largest_one(monkeypatch, first, largest):
    """The first dispatch's build covers a later need up to three times it: the hidden batches' needs (replayed from the
    kit data) build once."""
    monkeypatch.delenv("HALO_DEEPEP_ARENA_HEADROOM", raising=False)
    monkeypatch.setattr(capacity_mod, "_default_arena_headroom", ARENA_HEADROOM)
    set_arena_headroom_default(PADDING_FREE_ARENA_HEADROOM)
    assert arena_capacity(first, spans_domains=False) >= largest


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
