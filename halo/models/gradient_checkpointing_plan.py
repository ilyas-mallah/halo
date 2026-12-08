"""The gradient-checkpointing plan: which text decoder layers a run keeps unchecked, chosen per layer from one fully
checkpointed step priced at the largest micro-batch the rows allow. Policies replay the same forward, so losses and
gradients match full checkpointing on deterministic kernels."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Any

import torch
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model

RUN_PLAN_VERSION = 2
# Device share a prediction may fill. Dropless EP routing moves the hot rank's receive count from step to
# step, so an EP group plans with more headroom than its measured step showed, unless expandable segments hold
# its reserved-to-allocated ratio flat after the probe.
DENSE_BUDGET_FRACTION = 0.93
EP_BUDGET_FRACTION = 0.75
# A reading is scaled linearly from the world's fewest tokens to the priced bound, so the larger the scale the more a
# nonlinear term (a fixed buffer, an arena, an allocator's rounding) can hide in the reading. Up to FREE_EXTRAPOLATION times
# the measured tokens the plan trusts the scale; beyond it the budget shrinks by MARGIN_PER_EXTRAPOLATION of itself for
# each further unit of ratio, at most MAX_EXTRAPOLATION_MARGIN. At the kit's 4096 x 4 a plan prices 3.97x.
FREE_EXTRAPOLATION = 4
MARGIN_PER_EXTRAPOLATION = 0.04
MAX_EXTRAPOLATION_MARGIN = 0.10
PLAN_OFF_REMEDY = (
    "Set gradient_checkpointing_plan: off (with gradient_checkpointing_kwargs.every_n_layers for a fixed policy)"
)


@dataclass(frozen=True)
class StepMemory:
    """Bytes and microseconds of one step. ``layer_backward_peaks[i]`` is the peak from layer ``i``'s recompute to the
    next one's (layer 0's to the backward's end), ``tokens`` and ``most_tokens`` the fewest and most a micro-batch fed."""

    peak: int
    head_phase_peak: int
    layer_backward_peaks: tuple[int, ...]
    optimizer_peak: int
    layer_recompute_bytes: tuple[int, ...]
    layer_recompute_us: tuple[int, ...]
    layer_input_bytes: int
    reserved_peak: int
    non_torch_bytes: int
    static_bytes: int
    tokens: int
    most_tokens: int = 0


@dataclass(frozen=True)
class PlanContext:
    """The rank-uniform facts the refusal rules read, and the fingerprint a recorded plan is valid for.
    ``row_token_bound`` is the most tokens one micro-batch can feed the decoder, ``None`` when the rows set none."""

    num_layers: int
    gradient_checkpointing: bool
    every_n_layers_configured: bool
    offload: bool
    pp_size: int
    torch_compile: bool
    trains_on_generated_rollouts: bool
    auto_find_batch_size: bool
    row_token_bound: int | None
    multimodal_rows: bool
    ep_group_size: int
    looped_layers: bool
    cuda: bool
    fingerprint: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GradientCheckpointingPlan:
    kept_layers: tuple[int, ...]
    fingerprint: dict[str, Any]
    finished: bool = False
    version: int = RUN_PLAN_VERSION


def refusal_reasons(ctx: PlanContext) -> list[str]:
    reasons = []
    if not ctx.cuda:
        reasons.append("no GPU: the plan reads CUDA allocator statistics")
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
    if ctx.row_token_bound is None:
        reasons.append(
            "the trainer's rows set no bound on a micro-batch's tokens, so no measured step prices the largest one "
            "(SFT text rows do: per_device_train_batch_size times max_length)"
        )
    if ctx.multimodal_rows:
        reasons.append("multimodal rows: vision activations do not scale with the measured text shape")
    if ctx.looped_layers:
        reasons.append(
            "the model loops some of its layers (Inkling-2-Mini): an unchecked looped layer keeps one activation set "
            "per pass, where the plan prices one per layer"
        )
    return reasons


def price_at_token_bound(step: StepMemory, world_min_tokens: int, token_bound: int) -> StepMemory:
    """``step`` with every token-dependent reading scaled by ``token_bound / world_min_tokens``, rounded against the
    plan. Activations grow at most linearly in a rank's tokens, and an EP rank's expert activations in the world's,
    which the world's fewest tokens bound; the static bytes and the optimizer step do not grow."""

    def up(value: int) -> int:
        return -(-value * token_bound // world_min_tokens)

    def above_static(peak: int) -> int:
        return step.static_bytes + up(peak - step.static_bytes)

    return replace(
        step,
        head_phase_peak=above_static(step.head_phase_peak),
        layer_backward_peaks=tuple(above_static(peak) for peak in step.layer_backward_peaks),
        layer_recompute_bytes=tuple(up(value) for value in step.layer_recompute_bytes),
        layer_input_bytes=step.layer_input_bytes * token_bound // world_min_tokens,
        tokens=token_bound,
    )


def kept_layer_bytes(step: StepMemory, index: int) -> int:
    """What keeping layer ``index`` adds over checkpointing it, which holds its input either way."""
    return max(step.layer_recompute_bytes[index] - step.layer_input_bytes, 0)


def predict_peak(step: StepMemory, kept_layers: frozenset[int] | set[int]) -> int:
    """Every kept layer holds its extra bytes from its forward to its backward: all of them at the head, and in layer
    ``i``'s backward window those below ``i``, which the backward has not reached. The optimizer step is the same under
    every policy."""
    extra = [kept_layer_bytes(step, i) if i in kept_layers else 0 for i in range(len(step.layer_recompute_bytes))]
    backward, below = 0, 0
    for window_peak, layer_extra in zip(step.layer_backward_peaks, extra, strict=True):
        backward = max(backward, window_peak + below)
        below += layer_extra
    return max(step.head_phase_peak + below, backward, step.optimizer_peak)


def plan_budget_fraction(ep_group_size: int, *, expandable_segments: bool) -> float:
    """The device share a plan may fill: less under EP, whose fixed size segments fragment, unless they expand."""
    return EP_BUDGET_FRACTION if ep_group_size > 1 and not expandable_segments else DENSE_BUDGET_FRACTION


def extrapolation_margin(token_bound: int, measured_tokens: int) -> float:
    """The share of the budget held back for pricing ``token_bound`` tokens from a step that fed ``measured_tokens``:
    nothing up to :data:`FREE_EXTRAPOLATION` times the measured tokens, then :data:`MARGIN_PER_EXTRAPOLATION` for each
    further unit of the ratio, capped at :data:`MAX_EXTRAPOLATION_MARGIN`."""
    ratio = token_bound / max(measured_tokens, 1)
    return min(MAX_EXTRAPOLATION_MARGIN, max(0.0, MARGIN_PER_EXTRAPOLATION * (ratio - FREE_EXTRAPOLATION)))


def plan_budget_bytes(
    step: StepMemory,
    total_device_bytes: int,
    ep_group_size: int,
    *,
    expandable_segments: bool,
    margin: float = 0.0,
) -> int:
    """The budget fraction net of the memory outside the allocator, scaled by the measured allocated-to-reserved ratio,
    since the device holds what the allocator reserves, fragmentation included, less ``margin`` of itself (see
    :func:`extrapolation_margin`)."""
    fraction = plan_budget_fraction(ep_group_size, expandable_segments=expandable_segments)
    device_share = int(total_device_bytes * fraction) - step.non_torch_bytes
    budget = device_share * step.peak // max(step.reserved_peak, step.peak)
    return budget - int(budget * margin)


def keep_order(step: StepMemory) -> list[int]:
    """Layers by recompute time saved per byte kept, most first; a layer that keeps nothing extra leads, and ties go
    to the lower index so every rank orders alike."""

    def rank(index: int) -> tuple[bool, Fraction, int]:
        kept = kept_layer_bytes(step, index)
        return kept > 0, -Fraction(step.layer_recompute_us[index], max(kept, 1)), index

    return sorted(range(len(step.layer_recompute_bytes)), key=rank)


def resolve_kept_layers(step: StepMemory, budget_bytes: int, max_kept: int) -> tuple[frozenset[int], int]:
    """Greedy in :func:`keep_order`: each layer joins while the predicted peak still fits, at most ``max_kept``. Returns
    the kept set and its prediction; the empty set is full checkpointing."""
    kept: frozenset[int] = frozenset()
    for index in keep_order(step):
        if len(kept) == max_kept:
            break
        candidate = kept | {index}
        if predict_peak(step, candidate) <= budget_bytes:
            kept = candidate
    return kept, predict_peak(step, kept)


def fingerprint_mismatches(saved: dict[str, Any], live: dict[str, Any]) -> list[str]:
    return [
        f"{key}: saved={saved.get(key, '<absent>')!r} live={live.get(key, '<absent>')!r}"
        for key in sorted(set(saved) | set(live))
        if saved.get(key) != live.get(key)
    ]


def resolve_kept_cap(record: GradientCheckpointingPlan | None, fingerprint: dict[str, Any], num_layers: int) -> int:
    """Half the layers a plan kept when the previous run ended before finishing on it (an OOM, a crash or a
    preemption), so a plan never replays into the same OOM; every layer without a record for these inputs or after a
    finished run."""
    if record is None or record.finished or fingerprint_mismatches(record.fingerprint, fingerprint):
        return num_layers
    if any(not 0 <= index < num_layers for index in record.kept_layers):
        raise ValueError(
            f"The checkpointing plan record keeps layers {list(record.kept_layers)}, not all of them among the "
            f"{num_layers} layers this run plans."
        )
    return len(record.kept_layers) // 2


def plan_layers(model: torch.nn.Module) -> list[GradientCheckpointingLayer]:
    """The text decoder list, or none when its layers are not all ``GradientCheckpointingLayer``. A multimodal
    checkpoint's vision blocks keep their flags, as a text run never calls them."""
    backbone = backbone_with_layers(base_transformers_model(model))
    layers = list(decoder_layers(backbone)) if backbone is not None else []
    return layers if all(isinstance(layer, GradientCheckpointingLayer) for layer in layers) else []


def apply_checkpointing_policy(model: torch.nn.Module, kept_layers: frozenset[int] | set[int]) -> int:
    """Only the flags move, as ``gradient_checkpointing_disable``/``enable`` would replace the installed scoped
    checkpoint function. Returns the count checkpointed."""
    layers = plan_layers(model)
    if not layers:
        raise RuntimeError(
            f"{type(model).__name__} has no text decoder GradientCheckpointingLayer to set a policy on."
        )
    for index, layer in enumerate(layers):
        layer.gradient_checkpointing = index not in kept_layers
    return sum(layer.gradient_checkpointing for layer in layers)
