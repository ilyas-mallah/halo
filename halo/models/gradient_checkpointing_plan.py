"""The gradient-checkpointing plan: which text decoder layers a run checkpoints, chosen from one fully checkpointed
step; for a looped decoder, which of a forward's layer calls. Policies replay the same forward, so losses and
gradients match full checkpointing on deterministic kernels."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from typing import Any

import torch
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model

RUN_PLAN_VERSION = 2
CHECKPOINTING_OFF = 0
# Device share a prediction may fill. Dropless EP routing moves the hot rank's receive count from step to
# step, so an EP group plans with more headroom than its measured step showed.
DENSE_BUDGET_FRACTION = 0.90
EP_BUDGET_FRACTION = 0.75
# Steps of a looped decoder's call ladder: the policies leave ``ceil(calls * (steps - j) / steps)`` calls unchecked.
CALL_LADDER_STEPS = 48
PLAN_OFF_REMEDY = (
    "Set gradient_checkpointing_plan: off (with gradient_checkpointing_kwargs.every_n_layers for a fixed policy)"
)


@dataclass(frozen=True)
class StepMemory:
    """Bytes. ``head_phase_peak`` is the peak before the first backward recompute, ``backward_peak`` before the
    optimizer step; ``layer_recompute_bytes`` is what one layer's recompute leaves allocated (its uncheckpointed saved
    set) and ``non_torch_bytes`` the memory outside the allocator (CUDA context, DeepEP and NCCL buffers). A looped
    decoder also carries each call's own recompute and input bytes in forward order, and the tokens of the measured
    micro-batch."""

    peak: int
    head_phase_peak: int
    backward_peak: int
    layer_recompute_bytes: int
    layer_input_bytes: int
    reserved_peak: int
    non_torch_bytes: int
    call_recompute_bytes: tuple[int, ...] = ()
    call_input_bytes: tuple[int, ...] = ()
    step_tokens: int = 0


@dataclass(frozen=True)
class PlanContext:
    """The rank-uniform facts the refusal rules read, and the fingerprint a recorded plan is valid for. ``num_calls``
    is the layer calls one forward makes where the model loops layers (0 otherwise), which plans by call, and
    ``max_step_tokens`` the tokens of the run's largest micro-batch, where its collator bounds them."""

    num_layers: int
    gradient_checkpointing: bool
    every_n_layers_configured: bool
    offload: bool
    pp_size: int
    torch_compile: bool
    trains_on_generated_rollouts: bool
    auto_find_batch_size: bool
    packed_rows: bool
    multimodal_rows: bool
    ep_group_size: int
    num_calls: int = 0
    world_size: int = 1
    max_step_tokens: int | None = None
    fingerprint: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GradientCheckpointingPlan:
    """``unchecked_calls`` counts the layer calls of a looped decoder's forward that run unchecked, under every layer
    checkpointed (``every_n_layers`` 1); :func:`unchecked_call_set` says which."""

    every_n_layers: int
    fingerprint: dict[str, Any]
    finished: bool = False
    version: int = RUN_PLAN_VERSION
    unchecked_calls: int = 0


def refusal_reasons(ctx: PlanContext) -> list[str]:
    reasons = []
    if not ctx.gradient_checkpointing:
        reasons.append("gradient_checkpointing is off: there is no recompute to relax")
    if ctx.num_layers == 0:
        reasons.append(
            "the text decoder layers are not GradientCheckpointingLayer (the model checkpoints at the model level), "
            "so no per-layer policy applies"
        )
    if ctx.every_n_layers_configured:
        reasons.append("gradient_checkpointing_kwargs sets every_n_layers: an explicit policy is never overridden")
    if ctx.offload:
        reasons.append("activation offload holds the checkpoints on the host, so device readings do not price them")
    if ctx.pp_size > 1:
        reasons.append(
            "pipeline parallelism: a stage holds one activation set per in-flight microbatch, so one step's "
            "reading prices no schedule position, and the stage builder owns its checkpointing"
        )
    if ctx.torch_compile:
        reasons.append("torch_compile: flipping a layer's checkpointing retraces its graph on every rank")
    if ctx.trains_on_generated_rollouts:
        reasons.append(
            "the trainer re-enables checkpointing around each generation (TRL), which resets every layer's flag"
        )
    if ctx.auto_find_batch_size:
        reasons.append(
            "auto_find_batch_size answers an OOM by halving the batch mid-run, under a plan measured for the full one"
        )
    if not ctx.packed_rows and not ctx.num_calls:
        reasons.append(
            "the collator does not pack the rows, so micro-batches vary in token count and the measured step need "
            "not be the largest (SFT packs them under packing: true or from a corpus pre-processed packed)"
        )
    if ctx.multimodal_rows:
        reasons.append("multimodal rows: vision activations do not scale with the measured text shape")
    if ctx.num_calls and ctx.world_size > 1:
        reasons.append(
            "a looped decoder plans its layer calls on one device: a call plan flips checkpointing inside the passes "
            "of one FSDP2 shard group, and the plan prices no sharded group"
        )
    if ctx.num_calls and ctx.max_step_tokens is None:
        reasons.append("a looped decoder's call plan needs max_length to bound the tokens of a micro-batch")
    return reasons


def reject_unplannable_run(ctx: PlanContext) -> None:
    reasons = refusal_reasons(ctx)
    if reasons:
        raise ValueError(
            f"gradient_checkpointing_plan: auto is refused for this run: {'; '.join(reasons)}. {PLAN_OFF_REMEDY}, "
            "or change what a reason names."
        )


def checkpointed_layer_count(num_layers: int, every_n_layers: int) -> int:
    """Under transformers' ``index % k == 0`` rule; 0 for off."""
    if every_n_layers == CHECKPOINTING_OFF:
        return 0
    return -(-num_layers // every_n_layers)


def predict_peak(step: StepMemory, num_layers: int, every_n_layers: int) -> int:
    """A layer that stops being checkpointed holds ``layer_recompute_bytes - layer_input_bytes`` more through the
    forward and the backward, and with no layer checkpointed the backward loses its recompute; the optimizer phase,
    after the activations are freed, is the same under every policy."""
    checkpointed = checkpointed_layer_count(num_layers, every_n_layers)
    extra = (num_layers - checkpointed) * (step.layer_recompute_bytes - step.layer_input_bytes)
    head_phase = step.head_phase_peak + extra
    backward = step.backward_peak + extra - (step.layer_recompute_bytes if checkpointed == 0 else 0)
    return max(head_phase, backward, step.peak)


def candidate_policies(num_layers: int) -> list[int]:
    """From least to most recompute. Every step checkpoints more layers than the last, so a restart whose floor rises
    one step (:func:`recompute_floor_index`) always moves activations into recompute."""
    policies, checkpointed = [CHECKPOINTING_OFF], 0
    for k in (8, 4, 3, 2):
        count = checkpointed_layer_count(num_layers, k)
        if k <= num_layers and count > checkpointed:
            policies.append(k)
            checkpointed = count
    return [*policies, 1]


def plan_budget_bytes(step: StepMemory, total_device_bytes: int, ep_group_size: int) -> int:
    """The budget fraction net of the memory outside the allocator, scaled by the measured allocated-to-reserved ratio,
    since the device holds what the allocator reserves, fragmentation included."""
    fraction = EP_BUDGET_FRACTION if ep_group_size > 1 else DENSE_BUDGET_FRACTION
    device_share = int(total_device_bytes * fraction) - step.non_torch_bytes
    return device_share * step.peak // max(step.reserved_peak, step.peak)


def resolve_policy(step: StepMemory, num_layers: int, budget_bytes: int, floor_index: int = 0) -> tuple[int, int]:
    """The least-recompute policy from ``floor_index`` on whose predicted peak fits, with that prediction."""
    for k in candidate_policies(num_layers)[floor_index:]:
        predicted = predict_peak(step, num_layers, k)
        if predicted <= budget_bytes or k == 1:
            return k, predicted
    raise AssertionError("unreachable: full checkpointing is always a candidate")


def candidate_call_policies(num_calls: int) -> list[int]:
    """Unchecked-call counts from least to most recompute, on a ladder of :data:`CALL_LADDER_STEPS` rungs from every
    call unchecked down to none, so a restart's floor (:func:`call_floor_index`) always moves calls into recompute."""
    rungs = {
        math.ceil(num_calls * (CALL_LADDER_STEPS - step) / CALL_LADDER_STEPS) for step in range(CALL_LADDER_STEPS + 1)
    }
    return sorted(rungs, reverse=True)


def _held_bytes(step: StepMemory) -> list[int]:
    """What each call holds through the forward when unchecked, beyond its checkpoint input."""
    return [
        recompute - inputs for recompute, inputs in zip(step.call_recompute_bytes, step.call_input_bytes, strict=True)
    ]


def unchecked_call_set(step: StepMemory, unchecked_calls: int) -> frozenset[int]:
    """The calls the plan leaves unchecked: those holding the fewest bytes (:func:`_held_bytes`), as a recompute costs
    about the same whatever its bytes, so the budget buys the most skipped recomputes. Equal bytes keep the later call,
    so a step of equal calls gets the last ``unchecked_calls``; each count's set holds the smaller counts' sets."""
    held = _held_bytes(step)
    return frozenset(sorted(range(len(held)), key=lambda call: (held[call], -call))[:unchecked_calls])


def predict_call_peak(step: StepMemory, unchecked_calls: int) -> int:
    """:func:`predict_peak` by call, for the calls :func:`unchecked_call_set` picks. Each holds its held bytes through
    the forward, which the prediction charges at the forward's end. The backward visits the calls last to first and at
    each holds every unchecked set up to it, on what the fully checkpointed backward peak holds besides its last call's
    recompute; a checkpointed call adds its own recompute (at most that last one's, the measured peak bounding it), an
    unchecked one's is already held. The last of a tail is where that peaks, as before."""
    calls = len(step.call_recompute_bytes)
    if not 0 <= unchecked_calls <= calls:
        raise ValueError(f"unchecked_calls={unchecked_calls} is outside the {calls} calls the measured step made.")
    held, kept = _held_bytes(step), unchecked_call_set(step, unchecked_calls)
    last = step.call_recompute_bytes[-1] if calls else 0
    backward = live = 0
    for call, recompute in enumerate(step.call_recompute_bytes):
        live += held[call] if call in kept else 0
        backward = max(backward, step.backward_peak - last + live + (0 if call in kept else min(recompute, last)))
    return max(step.head_phase_peak + sum(held[call] for call in kept), backward, step.peak)


def resolve_call_policy(step: StepMemory, budget_bytes: int, floor_index: int = 0) -> tuple[int, int]:
    """The most unchecked calls from ``floor_index`` on whose predicted peak fits, with that prediction."""
    for unchecked in candidate_call_policies(len(step.call_recompute_bytes))[floor_index:]:
        predicted = predict_call_peak(step, unchecked)
        if predicted <= budget_bytes or unchecked == 0:
            return unchecked, predicted
    raise AssertionError("unreachable: full checkpointing is always a candidate")


def fingerprint_mismatches(saved: dict[str, Any], live: dict[str, Any]) -> list[str]:
    return [
        f"{key}: saved={saved.get(key, '<absent>')!r} live={live.get(key, '<absent>')!r}"
        for key in sorted(set(saved) | set(live))
        if saved.get(key) != live.get(key)
    ]


def recompute_floor_index(
    record: GradientCheckpointingPlan | None, fingerprint: dict[str, Any], num_layers: int
) -> int:
    """One step more recompute than a plan the previous run ended before finishing on (an OOM, a crash or a
    preemption), so a plan never replays into the same OOM. 0 without a record for these inputs or a finished run."""
    if record is None or record.finished or fingerprint_mismatches(record.fingerprint, fingerprint):
        return 0
    policies = candidate_policies(num_layers)
    if record.every_n_layers not in policies:
        raise ValueError(
            f"The checkpointing plan record names every_n_layers={record.every_n_layers}, not one of the policies "
            f"{policies} the plan chooses from for {num_layers} layers."
        )
    return min(policies.index(record.every_n_layers) + 1, len(policies) - 1)


def call_floor_index(record: GradientCheckpointingPlan | None, fingerprint: dict[str, Any], num_calls: int) -> int:
    """:func:`recompute_floor_index` for a call plan: one rung more recompute than an unfinished plan's."""
    if record is None or record.finished or fingerprint_mismatches(record.fingerprint, fingerprint):
        return 0
    policies = candidate_call_policies(num_calls)
    if record.unchecked_calls not in policies:
        raise ValueError(
            f"The checkpointing plan record names unchecked_calls={record.unchecked_calls}, not one of the policies "
            f"{policies} the plan chooses from for {num_calls} layer calls."
        )
    return min(policies.index(record.unchecked_calls) + 1, len(policies) - 1)


def plan_layers(model: torch.nn.Module) -> list[GradientCheckpointingLayer]:
    """The text decoder list, or none when its layers are not all ``GradientCheckpointingLayer``. A multimodal
    checkpoint's vision blocks keep their flags, as a text run never calls them."""
    backbone = backbone_with_layers(base_transformers_model(model))
    layers = list(decoder_layers(backbone)) if backbone is not None else []
    return layers if all(isinstance(layer, GradientCheckpointingLayer) for layer in layers) else []


def apply_checkpointing_policy(model: torch.nn.Module, every_n_layers: int) -> int:
    """Only the flags move, as ``gradient_checkpointing_disable``/``enable`` would replace the installed scoped
    checkpoint function. Returns the count checkpointed."""
    layers = plan_layers(model)
    if not layers:
        raise RuntimeError(
            f"{type(model).__name__} has no text decoder GradientCheckpointingLayer to set a policy on."
        )
    for index, layer in enumerate(layers):
        layer.gradient_checkpointing = every_n_layers != CHECKPOINTING_OFF and index % every_n_layers == 0
    return sum(layer.gradient_checkpointing for layer in layers)


class _CallTail:
    """Counts a forward's checkpointed layer calls and says which are among the ``unchecked`` ones of ``total``; a call
    past ``total`` is checkpointed, so a forward making more calls than planned never leaves one more unchecked."""

    __slots__ = ("index", "total", "unchecked")

    def __init__(self, total: int, unchecked: Collection[int]):
        self.total, self.unchecked, self.index = total, unchecked, 0

    def reset(self, *_) -> None:
        self.index = 0

    def take(self) -> bool:
        index = self.index
        self.index += 1
        return index < self.total and index in self.unchecked


def _tail_dispatching(inner: Callable, tail: _CallTail) -> Callable:
    """``functools.wraps`` keeps the scoped marker and the ``__wrapped__`` chain to the installed ``partial``."""

    @functools.wraps(inner)
    def dispatch(function: Callable, *args, **kwargs):
        if tail.take():
            return function(*args, **kwargs)
        return inner(function, *args, **kwargs)

    dispatch._call_tail_inner = inner  # type: ignore[attr-defined]
    return dispatch


def apply_call_policy(
    model: torch.nn.Module, unchecked_calls: int, num_calls: int, calls: Collection[int] | None = None
) -> int:
    """Run ``unchecked_calls`` of a forward's ``num_calls`` layer calls as plain autograd, the ``calls`` given (the
    last ones by default), and every other call under its layer's installed checkpoint function, which each call reaches in forward order from the
    backbone's loop. Only the checkpoint functions move, behind a counter the backbone's forward resets, so the
    layers' flags and the scoped function stay as the enable left them; ``0`` restores them. Replaces an earlier
    call policy. Returns ``unchecked_calls``."""
    layers = plan_layers(model)
    backbone = backbone_with_layers(base_transformers_model(model))
    if not layers or backbone is None:
        raise RuntimeError(
            f"{type(model).__name__} has no text decoder GradientCheckpointingLayer to set a policy on."
        )
    previous_hook = getattr(backbone, "_call_tail_hook", None)
    if previous_hook is not None:
        previous_hook.remove()
        backbone._call_tail_hook = None
    tail = _CallTail(num_calls, range(num_calls - unchecked_calls, num_calls) if calls is None else calls)
    for layer in layers:
        installed = layer._gradient_checkpointing_func
        inner = getattr(installed, "_call_tail_inner", installed)
        layer._gradient_checkpointing_func = _tail_dispatching(inner, tail) if unchecked_calls else inner
    backbone._call_tail = tail if unchecked_calls else None
    if unchecked_calls:
        backbone._call_tail_hook = backbone.register_forward_pre_hook(tail.reset)
    return unchecked_calls
