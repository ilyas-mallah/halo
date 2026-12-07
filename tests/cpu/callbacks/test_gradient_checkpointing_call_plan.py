"""The looped decoder's call plan: each layer call of a forward priced and checkpointed on its own, the last ones left
to plain autograd. Exact live bytes come from the ledger the layer plan's tests use."""

import dataclasses
import json
from unittest import mock

import pytest
import torch
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.callbacks.gradient_checkpointing_plan import (
    GradientCheckpointingPlanCallback,
    StepMemoryProbe,
    restore_recompute_floor,
)
from halo.checkpoint.format import RUN_PLAN_FILE
from halo.models import gradient_checkpointing_plan
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing, in_backward_pass
from halo.models.gradient_checkpointing_plan import (
    DENSE_BUDGET_FRACTION,
    GradientCheckpointingPlan,
    PlanContext,
    StepMemory,
    apply_call_policy,
    call_floor_index,
    candidate_call_policies,
    plan_budget_bytes,
    plan_layers,
    predict_call_peak,
    resolve_call_policy,
)
from halo.models.introspection.loops import layer_passes
from tests.common.inkling2 import excite_messages
from tests.common.live_bytes import LiveBytes, memory_reader
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

SEQ = 128
VOCAB = 512
CALLS = 16  # two layers, four looped three times, two more
FINGERPRINT = {"model": "tiny-loop", "num_calls": CALLS}
LOOPED = PlanContext(
    num_layers=8,
    gradient_checkpointing=True,
    every_n_layers_configured=False,
    offload=False,
    pp_size=1,
    torch_compile=False,
    trains_on_generated_rollouts=False,
    auto_find_batch_size=False,
    packed_rows=False,
    multimodal_rows=False,
    ep_group_size=1,
    num_calls=CALLS,
    max_step_tokens=SEQ,
    fingerprint=FINGERPRINT,
)


def _looped_model():
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    excite_messages(model)
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    model.enable_input_require_grads()
    return model


class _Args:
    def __init__(self, output_dir):
        self.output_dir = output_dir


class _State:
    global_step = 0


def _optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=1e-4, foreach=True)


def _train_step(model, optimizer, tracker: LiveBytes, before_optimizer=None, *, seed: int = 1, seq: int = SEQ) -> int:
    """One optimizer step in the Trainer's order (``before_optimizer`` where ``on_pre_optimizer_step`` fires)."""
    tracker.reset_peak()
    with tracker:
        ids = torch.randint(0, VOCAB, (1, seq), generator=torch.Generator().manual_seed(seed))
        model(input_ids=ids, labels=ids).loss.backward()
        if before_optimizer is not None:
            before_optimizer()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return tracker.peak


def _layer_order(model, unchecked: int, planned_calls: int = CALLS) -> tuple[list[int], list[int]]:
    """Which layer each call of one forward and backward ran, the forward's and the recompute's, in order. Hooks run
    outside the checkpoint, so each call is read from the function the checkpoint runs, beyond the plan's dispatcher."""
    apply_call_policy(model, unchecked, planned_calls)
    forward_order, recompute_order = [], []
    installed = [(layer, layer._gradient_checkpointing_func) for layer in plan_layers(model)]

    def traced(index: int, checkpoint):
        def run(function, *args, **kwargs):
            def read(*call_args, **call_kwargs):
                (recompute_order if in_backward_pass() else forward_order).append(index)
                return function(*call_args, **call_kwargs)

            return checkpoint(read, *args, **kwargs)

        return run

    for index, (layer, checkpoint) in enumerate(installed):
        layer._gradient_checkpointing_func = traced(index, checkpoint)
    ids = torch.randint(0, VOCAB, (1, SEQ), generator=torch.Generator().manual_seed(1))
    model(input_ids=ids, labels=ids).loss.backward()
    for layer, checkpoint in installed:
        layer._gradient_checkpointing_func = checkpoint
    return forward_order, recompute_order


def _grads(model):
    return _grads_on(model, seed=1)


def _grads_on(model, seed: int):
    model.zero_grad(set_to_none=True)
    ids = torch.randint(0, VOCAB, (1, SEQ), generator=torch.Generator().manual_seed(seed))
    loss = model(input_ids=ids, labels=ids).loss
    loss.backward()
    return loss.item(), {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}


def _measured(tracker: LiveBytes, calls: int = CALLS):
    model = _looped_model()
    optimizer = _optimizer(model)
    _train_step(model, optimizer, tracker)
    probe = StepMemoryProbe(model, memory_reader(tracker), calls)
    _train_step(model, optimizer, tracker, probe.mark_backward_end)
    return model, optimizer, probe.close()


def test_the_loop_spans_the_calls_the_plan_counts():
    model = _looped_model()
    assert sum(layer_passes(model.config)) == CALLS and len(plan_layers(model)) == 8


def test_the_call_ladder_runs_from_every_call_unchecked_to_none():
    for calls in (CALLS, 48):
        ladder = candidate_call_policies(calls)
        assert ladder[0] == calls and ladder[-1] == 0
        assert ladder == sorted(set(ladder), reverse=True) and len(ladder) > 8
    assert candidate_call_policies(48)[:3] == [48, 47, 46]
    assert candidate_call_policies(1) == [1, 0]


def _plan_arms_16384x1_step() -> StepMemory:
    """The 16384x1 measured step behind the plan-arms read (HF job 6b157f355f905d980061424a,
    `reports/2026-12-06-plan-arms-result.md`): 48 calls, 16384 tokens a micro-batch, fully checkpointed peak
    62.81 GiB, one call's activations 3.292 to 7.290 GiB, on the job's 140.4 GiB device. The tail calls cost what
    the job's own predictions pin down (92.96 GiB at 8 unchecked, 111.70 at 11, 118.16 at 12: a call 6.24 GiB, the
    12th-from-end 6.46); the 13th-from-end call sits over the 0.90-budget margin, as the job resolving 12 rather
    than 13 calls implies (its exact bytes are not printed). The non-torch bytes are not printed either: 1.24 GiB
    lands the budgets the printed plan lines show, inside the launch-to-launch reserve variation."""
    gib = 2**30
    per_call = round((111.70 - 92.96) / 3 * gib)
    inputs = round(0.50 * gib)
    deltas = [per_call] * 48
    deltas[48 - 12] = round(6.46 * gib)
    deltas[48 - 13] = round(6.90 * gib)
    recomputes = [inputs + delta for delta in deltas]
    recomputes[0], recomputes[1] = round(3.292 * gib), round(7.290 * gib)
    return StepMemory(
        peak=round(62.81 * gib),
        head_phase_peak=round(92.96 * gib) - 8 * per_call,
        backward_peak=round(45.0 * gib),
        layer_recompute_bytes=round(7.290 * gib),
        layer_input_bytes=inputs,
        reserved_peak=round(63.03 * gib),
        non_torch_bytes=round(1.24 * gib),
        call_recompute_bytes=tuple(recomputes),
        call_input_bytes=tuple([inputs] * 48),
        step_tokens=16384,
    )


def test_the_16384x1_plan_arms_numbers_keep_11_to_12_of_48_calls_unchecked():
    """The defaults the plan-arms read measured (ladder 48, budget fraction 0.90): the old defaults left 8 of the
    16384x1 point's 48 calls unchecked against a 117.68 GiB budget, the finer ladder keeps 11 under the same
    fraction, and the 0.90 fraction's 124.76 GiB budget keeps 12 (HF job 6b157f355f905d980061424a,
    `reports/2026-12-06-plan-arms-result.md`)."""
    step = _plan_arms_16384x1_step()
    total_device_bytes = round(140.4 * 2**30)
    assert gradient_checkpointing_plan.CALL_LADDER_STEPS == 48
    assert pytest.approx(0.90) == gradient_checkpointing_plan.DENSE_BUDGET_FRACTION
    assert candidate_call_policies(48) == list(range(48, -1, -1))
    assert predict_call_peak(step, 0) / 2**30 == pytest.approx(62.81, abs=0.005)
    with (
        mock.patch.object(gradient_checkpointing_plan, "CALL_LADDER_STEPS", 12),
        mock.patch.object(gradient_checkpointing_plan, "DENSE_BUDGET_FRACTION", 0.85),
    ):
        assert candidate_call_policies(48) == [48, 44, 40, 36, 32, 28, 24, 20, 16, 12, 8, 4, 0]
        budget = plan_budget_bytes(step, total_device_bytes, ep_group_size=1)
        assert budget / 2**30 == pytest.approx(117.68, abs=0.1)
        unchecked, predicted = resolve_call_policy(step, budget)
        assert (unchecked, predicted / 2**30) == pytest.approx((8, 92.96), abs=0.005)
    with mock.patch.object(gradient_checkpointing_plan, "DENSE_BUDGET_FRACTION", 0.85):
        budget = plan_budget_bytes(step, total_device_bytes, ep_group_size=1)
        assert budget / 2**30 == pytest.approx(117.68, abs=0.1)
        unchecked, predicted = resolve_call_policy(step, budget)
        assert (unchecked, predicted / 2**30) == pytest.approx((11, 111.70), abs=0.005)
    budget = plan_budget_bytes(step, total_device_bytes, ep_group_size=1)
    assert budget / 2**30 == pytest.approx(124.76, abs=0.1)
    unchecked, predicted = resolve_call_policy(step, budget)
    assert (unchecked, predicted / 2**30) == pytest.approx((12, 118.16), abs=0.005)


def test_a_measured_step_prices_every_call_and_the_prediction_holds_at_each_rung():
    tracker = LiveBytes()
    model, optimizer, reading = _measured(tracker)
    assert len(reading.call_recompute_bytes) == len(reading.call_input_bytes) == CALLS
    assert reading.step_tokens == SEQ
    # A call's recompute holds its saved set and output beyond the input it was handed, whatever its pass.
    assert all(
        recompute > inputs
        for recompute, inputs in zip(reading.call_recompute_bytes, reading.call_input_bytes, strict=False)
    )
    assert _train_step(model, optimizer, tracker) == reading.peak
    for unchecked in candidate_call_policies(CALLS):
        apply_call_policy(model, unchecked, CALLS)
        measured = _train_step(model, optimizer, tracker)
        predicted = predict_call_peak(reading, unchecked)
        assert measured <= predicted <= 1.15 * measured, (unchecked, predicted, measured)
    apply_call_policy(model, 0, CALLS)
    assert _train_step(model, optimizer, tracker) == reading.peak


def test_the_backward_reruns_only_the_checkpointed_calls_last_to_first():
    model = _looped_model()
    for unchecked in (0, 5, CALLS):
        forward_order, recompute_order = _layer_order(model, unchecked)
        # Every layer runs once per pass: the looped four three times, in the order of the loop.
        assert forward_order == [0, 1, *([2, 3, 4, 5] * 3), 6, 7]
        assert recompute_order == forward_order[: CALLS - unchecked][::-1], unchecked


def _worst_relative_gap(grads: dict, reference: dict) -> float:
    return max(
        ((grads[name] - reference[name]).abs().max() / reference[name].abs().max().clamp_min(1e-30)).item()
        for name in reference
    )


def test_every_rung_gives_the_loss_of_full_checkpointing_exactly_and_its_gradients_to_summation_order():
    """A looped layer's parameters and every block state sum their gradients over several uses, and plain autograd adds
    them in another association than three separate checkpoint backwards do, which moves an fp32 gradient by a few
    ulps. The loss and the untouched rung hold bit for bit."""
    model = _looped_model()
    loss_full, grads_full = _grads(model)
    assert grads_full
    # A different batch moves the same gradients by orders of magnitude more than the tolerance below.
    other = _grads_on(model, seed=2)[1]
    assert _worst_relative_gap(other, grads_full) > 1e-2
    for unchecked in candidate_call_policies(CALLS):
        apply_call_policy(model, unchecked, CALLS)
        loss, grads = _grads(model)
        assert loss == loss_full, unchecked
        assert grads.keys() == grads_full.keys()
        assert _worst_relative_gap(grads, grads_full) < 1e-5, unchecked
        if unchecked == 0:
            assert all(torch.equal(grads[name], grads_full[name]) for name in grads_full)


def _training_losses(unchecked: int, steps: int, lr: float = 1e-3) -> list[float]:
    """The losses of ``steps`` optimizer steps over the row's trainable slice (attention projections), one batch each."""
    model = _looped_model()
    for name, param in model.named_parameters():
        param.requires_grad_("self_attn" in name and "proj" in name)
    apply_call_policy(model, unchecked, CALLS)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, foreach=True)
    losses = []
    for seed in range(steps):
        ids = torch.randint(0, VOCAB, (1, SEQ), generator=torch.Generator().manual_seed(seed))
        loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
        losses.append(loss.item())
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return losses


def test_a_call_plan_trains_the_loss_series_of_full_checkpointing_over_optimizer_steps():
    """Skipping a recompute changes no value, so the series follows full checkpointing to the gradients' summation
    order, a few fp32 ulps a step; a plan that cut one call's gradient or reordered the loop would leave it."""
    steps = 6
    full = _training_losses(0, steps)
    assert full[-1] != full[0]
    assert max(abs(a - b) / b for a, b in zip(_training_losses(0, steps, lr=1.5e-3), full, strict=True)) > 1e-3
    for unchecked in (4, 9, CALLS):
        series = _training_losses(unchecked, steps)
        assert max(abs(a - b) / b for a, b in zip(series, full, strict=True)) < 1e-5, unchecked


def test_the_loop_draws_nothing_from_the_generator_so_a_replay_needs_no_stash():
    """The checkpoint's generator stash only replays a draw the forward made. A training forward through the whole
    looped tower leaves the generator where it found it and holds no dropout or stochastic depth."""
    model = _looped_model()
    model.train()
    assert not any(
        "Dropout" in type(module).__name__ or "DropPath" in type(module).__name__ for module in model.modules()
    )
    ids = torch.randint(0, VOCAB, (1, SEQ), generator=torch.Generator().manual_seed(1))
    before = torch.get_rng_state()
    model(input_ids=ids, labels=ids).loss.backward()
    assert torch.equal(before, torch.get_rng_state())
    assert all(value == 0 for key, value in model.config.get_text_config().to_dict().items() if "dropout" in key)


def test_a_replacement_policy_and_zero_restore_the_checkpoint_functions_the_enable_installed():
    model = _looped_model()
    layers = plan_layers(model)
    installed = [layer._gradient_checkpointing_func for layer in layers]
    apply_call_policy(model, 6, CALLS)
    first = [layer._gradient_checkpointing_func for layer in layers]
    assert all(now is not before for now, before in zip(first, installed, strict=False))
    apply_call_policy(model, 3, CALLS)
    # One dispatcher over the installed function, never one over another.
    assert all(
        layer._gradient_checkpointing_func.__wrapped__ is before
        for layer, before in zip(layers, installed, strict=False)
    )
    apply_call_policy(model, 0, CALLS)
    assert [layer._gradient_checkpointing_func for layer in layers] == installed
    assert all(layer.gradient_checkpointing for layer in layers if isinstance(layer, GradientCheckpointingLayer))


def test_a_forward_making_more_calls_than_planned_checkpoints_the_extra_ones():
    # A plan priced for six calls, its tail calls 2 to 5, over a forward of sixteen: calls 6 on take the checkpoint.
    forward_order, recompute_order = _layer_order(_looped_model(), 4, planned_calls=6)
    expected = [layer for call, layer in enumerate(forward_order) if call not in (2, 3, 4, 5)]
    assert len(forward_order) == CALLS and recompute_order == expected[::-1]


def _memory(**fields) -> StepMemory:
    base = {
        "peak": 100,
        "head_phase_peak": 90,
        "backward_peak": 100,
        "layer_recompute_bytes": 11,
        "layer_input_bytes": 1,
        "reserved_peak": 100,
        "non_torch_bytes": 0,
        "call_recompute_bytes": (11, 11, 11, 11),
        "call_input_bytes": (1, 1, 1, 1),
        "step_tokens": 8,
    }
    return StepMemory(**{**base, **fields})


def test_the_resolver_takes_the_most_unchecked_calls_that_fit_and_full_checkpointing_when_none_do():
    step = _memory()
    # Each unchecked call holds ten more bytes through the forward's end: head phase 90 + 10u, and the backward 100 + 10u
    # less the last call's 11 that its first backward no longer recomputes.
    assert predict_call_peak(step, 0) == 100 and predict_call_peak(step, 1) == 100
    assert predict_call_peak(step, 2) == 110 and predict_call_peak(step, 4) == 130
    assert resolve_call_policy(step, 10**9) == (4, 130)
    assert resolve_call_policy(step, 120) == (3, 120)
    assert resolve_call_policy(step, 119) == (2, 110)
    assert resolve_call_policy(step, 50) == (0, 100)
    with pytest.raises(ValueError, match="outside"):
        predict_call_peak(step, 5)


def test_a_dearer_call_costs_its_own_bytes_and_only_the_tail_is_charged():
    step = _memory(call_recompute_bytes=(11, 11, 11, 31), call_input_bytes=(1, 1, 1, 1))
    assert predict_call_peak(step, 1) == 90 + 30
    assert predict_call_peak(step, 2) == 90 + 30 + 10


def test_an_unfinished_call_plan_floors_the_next_launch_one_rung_tighter():
    ladder = candidate_call_policies(CALLS)
    record = GradientCheckpointingPlan(1, FINGERPRINT, unchecked_calls=ladder[0])
    assert call_floor_index(record, FINGERPRINT, CALLS) == 1
    assert call_floor_index(dataclasses.replace(record, finished=True), FINGERPRINT, CALLS) == 0
    assert call_floor_index(None, FINGERPRINT, CALLS) == 0
    assert call_floor_index(record, {**FINGERPRINT, "model": "other"}, CALLS) == 0
    last = dataclasses.replace(record, unchecked_calls=0)
    assert call_floor_index(last, FINGERPRINT, CALLS) == len(ladder) - 1
    with pytest.raises(ValueError, match="not one of the policies"):
        call_floor_index(dataclasses.replace(record, unchecked_calls=CALLS + 1), FINGERPRINT, CALLS)


def _drive_calls(callback, tracker, output_dir: str, steps: int, *, seq: int = SEQ, finish: bool = True):
    """One launch through the callback's hooks in the Trainer's order over a looped model."""
    model = _looped_model()
    optimizer = _optimizer(model)
    args, state = _Args(output_dir), _State()
    callback.on_train_begin(args, state, None, model=model)
    peaks = []
    for _ in range(steps):
        callback.on_step_begin(args, state, None, model=model)
        before = lambda: callback.on_pre_optimizer_step(args, state, None)  # noqa: E731
        peaks.append(_train_step(model, optimizer, tracker, before, seed=state.global_step, seq=seq))
        state.global_step += 1
        callback.on_step_end(args, state, None, model=model)
    if finish:
        callback.on_train_end(args, state, None)
    return model, peaks


def _callback(tracker, output_dir: str, *, total_device_bytes: int, context: PlanContext = LOOPED):
    return GradientCheckpointingPlanCallback(
        context,
        total_device_bytes=total_device_bytes,
        floor_index=restore_recompute_floor(output_dir, context.fingerprint, context.num_layers, context.num_calls),
        reader=memory_reader(tracker),
    )


def test_the_callback_measures_step_two_then_leaves_every_call_unchecked_where_the_budget_holds(tmp_path):
    tracker = LiveBytes()
    callback = _callback(tracker, str(tmp_path), total_device_bytes=2**40)
    model, peaks = _drive_calls(callback, tracker, str(tmp_path), steps=4)
    assert callback.plan is not None and callback.plan.unchecked_calls == CALLS and callback.plan.every_n_layers == 1
    # Steps 1 and 2 run fully checkpointed, the planned steps hold the activations the plan priced.
    assert peaks[0] == peaks[1] < peaks[2] == peaks[3]
    record = json.loads((tmp_path / RUN_PLAN_FILE).read_text())
    assert record["unchecked_calls"] == CALLS and record["finished"] and record["version"] == 2
    assert all(layer.gradient_checkpointing for layer in plan_layers(model))


def test_a_tight_budget_leaves_the_calls_the_prediction_fits_and_the_measured_peak_stays_inside_it(tmp_path):
    tracker = LiveBytes()
    _, _, reading = _measured(LiveBytes())
    half = (predict_call_peak(reading, 0) + predict_call_peak(reading, CALLS)) // 2
    callback = _callback(tracker, str(tmp_path), total_device_bytes=int(half / DENSE_BUDGET_FRACTION))
    _, peaks = _drive_calls(callback, tracker, str(tmp_path), steps=4)
    chosen = callback.plan.unchecked_calls
    assert 0 < chosen < CALLS
    assert peaks[2] == peaks[3] <= predict_call_peak(reading, chosen) <= half
    assert (
        predict_call_peak(reading, candidate_call_policies(CALLS)[candidate_call_policies(CALLS).index(chosen) - 1])
        > half
    )


def test_a_micro_batch_short_of_the_largest_the_run_can_hold_keeps_every_call_checkpointed(tmp_path):
    tracker = LiveBytes()
    longer = dataclasses.replace(LOOPED, max_step_tokens=2 * SEQ)
    callback = _callback(tracker, str(tmp_path), total_device_bytes=2**40, context=longer)
    _drive_calls(callback, tracker, str(tmp_path), steps=3)
    assert callback.plan is not None and callback.plan.unchecked_calls == 0


def test_a_relaunch_after_an_unfinished_run_leaves_fewer_calls_unchecked(tmp_path):
    tracker, plans = LiveBytes(), []
    for _ in range(3):
        callback = _callback(tracker, str(tmp_path), total_device_bytes=2**40)
        _drive_calls(callback, tracker, str(tmp_path), steps=3, finish=False)
        plans.append(callback.plan.unchecked_calls)
    ladder = candidate_call_policies(CALLS)
    assert plans == ladder[:3]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
