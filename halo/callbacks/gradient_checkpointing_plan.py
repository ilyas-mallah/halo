"""``gradient_checkpointing_plan: auto``: measure one fully checkpointed step, agree per layer what the world keeps
unchecked, apply it from the next step, and record it in ``output_dir``, whose unfinished plan caps the next run's."""

from __future__ import annotations

import functools
import json
import logging
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace

import torch
import torch.utils.checkpoint
import transformers
from transformers import TrainerCallback

from halo.checkpoint.atomic import staged_file
from halo.checkpoint.format import RUN_PLAN_FILE
from halo.distributed.parallelism_config import ParallelismConfig
from halo.env import expandable_segments_active
from halo.hardware import detect_gpu_model
from halo.models.gradient_checkpointing import in_backward_pass
from halo.models.gradient_checkpointing_plan import (
    PLAN_OFF_REMEDY,
    RUN_PLAN_VERSION,
    GradientCheckpointingPlan,
    PlanContext,
    StepMemory,
    apply_checkpointing_policy,
    extrapolation_margin,
    fingerprint_mismatches,
    plan_budget_bytes,
    plan_budget_fraction,
    plan_layers,
    price_at_token_bound,
    refusal_reasons,
    resolve_kept_cap,
    resolve_kept_layers,
)
from halo.models.introspection.loops import is_looped
from halo.runtime.consensus import (
    DeferredRankFailure,
    barrier_on_exit,
    rank_max,
    rank_min,
    reject_divergent_settings,
)
from halo.runtime.filesystem import is_fs_save_rank
from halo.runtime.ranks import get_global_world_size, is_global_main_process

logger = logging.getLogger(__name__)

# The process step measured: the first allocates optimizer moments lazily and runs every JIT warm-up, so the second is
# the first at the steady-state footprint (a resume counts from its own start).
MEASURE_STEP = 2
# Fixed-point scale of a rank's reserved-to-allocated ratio in the int64 world reduction.
RESERVED_RATIO_SCALE = 10**6


@dataclass(frozen=True)
class MemoryReader:
    """The probe's readings: host-side allocator stats on CUDA (no device sync), once per plan the device bytes
    outside the allocator, and a stopwatch whose ``mark`` records a point on the device and ``elapsed_us`` reads two
    marks, synchronizing once at the step's end."""

    allocated: Callable[[], int]
    peak: Callable[[], int]
    reserved_peak: Callable[[], int]
    reset_peak: Callable[[], None]
    non_torch: Callable[[], int]
    mark: Callable[[], object]
    elapsed_us: Callable[[object, object], int]


def _cuda_non_torch_bytes() -> int:
    free, total = torch.cuda.mem_get_info()
    return (total - free) - torch.cuda.memory_reserved()


def _cuda_mark() -> torch.cuda.Event:
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    return event


def _cuda_elapsed_us(start: torch.cuda.Event, end: torch.cuda.Event) -> int:
    end.synchronize()
    return round(start.elapsed_time(end) * 1000)


CUDA_MEMORY = MemoryReader(
    torch.cuda.memory_allocated,
    torch.cuda.max_memory_allocated,
    torch.cuda.max_memory_reserved,
    torch.cuda.reset_peak_memory_stats,
    _cuda_non_torch_bytes,
    _cuda_mark,
    _cuda_elapsed_us,
)


def _decoder_input(args: tuple, kwargs: dict) -> torch.Tensor | None:
    """A decoder layer's hidden states (``[..., hidden]``), positional first."""
    hidden = args[0] if args and isinstance(args[0], torch.Tensor) else kwargs.get("hidden_states")
    return hidden if isinstance(hidden, torch.Tensor) else None


class StepMemoryProbe:
    """One step's :class:`~halo.models.gradient_checkpointing_plan.StepMemory`, from a wrapper on every plan layer's
    checkpoint function, inside the recompute scope it installs: the peak at each micro-step's first backward
    recompute, the peak of each layer's backward window (the allocator's peak is read and reset at every recompute),
    each layer's recompute allocation delta and time, a checkpoint's input size and token count, and the optimizer
    step's peak. transformers checkpoints a layer's ``forward``, inside its module hooks, so only the checkpointed
    function runs again in the recompute. Early stop is off for the step, so a non-reentrant recompute runs to its
    layer's end."""

    def __init__(self, model, reader: MemoryReader):
        self._reader = reader
        layers = plan_layers(model)
        self._head_phase_peak = 0
        self._backward_peaks = [0] * len(layers)
        self._window: int | None = None
        self._step_peak = 0
        self._reserved_peak = 0
        self._recompute_bytes = [0] * len(layers)
        self._recompute_marks: list[list[tuple[object, object]]] = [[] for _ in layers]
        self._layer_input = 0
        self._tokens: int | None = None
        self._most_tokens = 0
        self._in_backward_recompute = False
        self._checkpoint_funcs = {layer: layer._gradient_checkpointing_func for layer in layers}
        for index, (layer, checkpoint) in enumerate(self._checkpoint_funcs.items()):
            layer._gradient_checkpointing_func = self._measuring(index, checkpoint)
        self._early_stop = torch.utils.checkpoint.set_checkpoint_early_stop(False)
        self._early_stop.__enter__()
        reader.reset_peak()
        self._static = reader.allocated()

    def mark_backward_end(self) -> None:
        """Close the last backward window before the optimizer step allocates its own."""
        self._close_window()

    def close(self) -> StepMemory | None:
        """Restore the checkpoint functions; the step's reading, or None when no layer recomputed (nothing
        checkpointed)."""
        for layer, checkpoint in self._checkpoint_funcs.items():
            layer._gradient_checkpointing_func = checkpoint
        self._early_stop.__exit__(None, None, None)
        self._close_window()
        optimizer_peak = self._read_and_reset_peak()
        if not any(self._recompute_marks) or not self._tokens:
            return None
        return StepMemory(
            peak=self._step_peak,
            head_phase_peak=self._head_phase_peak,
            layer_backward_peaks=tuple(self._backward_peaks),
            optimizer_peak=optimizer_peak,
            layer_recompute_bytes=tuple(self._recompute_bytes),
            layer_recompute_us=tuple(
                sum(self._reader.elapsed_us(start, end) for start, end in marks) for marks in self._recompute_marks
            ),
            layer_input_bytes=self._layer_input,
            reserved_peak=self._reserved_peak,
            non_torch_bytes=self._reader.non_torch(),
            static_bytes=self._static,
            tokens=self._tokens,
            most_tokens=self._most_tokens,
        )

    def _read_and_reset_peak(self) -> int:
        """The allocator's peak since the last reset, which this resets, keeping the step's peaks."""
        peak = self._reader.peak()
        self._step_peak = max(self._step_peak, peak)
        self._reserved_peak = max(self._reserved_peak, self._reader.reserved_peak())
        self._reader.reset_peak()
        return peak

    def _close_window(self) -> None:
        if self._window is not None:
            self._backward_peaks[self._window] = max(self._backward_peaks[self._window], self._read_and_reset_peak())
            self._window = None

    def _measuring(self, index: int, checkpoint: Callable) -> Callable:
        """``functools.wraps`` keeps the scoped marker and the ``__wrapped__`` chain to the installed ``partial``."""

        @functools.wraps(checkpoint)
        def measuring(function: Callable, *args, **kwargs):
            return checkpoint(functools.partial(self._measure, index, function), *args, **kwargs)

        return measuring

    def _measure(self, index: int, function: Callable, *args, **kwargs):
        if not in_backward_pass():
            # The next micro-step's forward ends the last one's backward.
            self._close_window()
            self._in_backward_recompute = False
            hidden = _decoder_input(args, kwargs)
            # Transformers binds keyword inputs into the checkpointed forward.
            if hidden is None and isinstance(function, functools.partial):
                hidden = _decoder_input(args, function.keywords)
            if hidden is not None:
                tokens = hidden.numel() // hidden.shape[-1]
                nbytes = hidden.untyped_storage().nbytes()
                self._layer_input = nbytes if self._tokens is None else min(self._layer_input, nbytes)
                self._tokens = tokens if self._tokens is None else min(self._tokens, tokens)
                self._most_tokens = max(self._most_tokens, tokens)
            return function(*args, **kwargs)
        if self._in_backward_recompute:
            self._close_window()
        else:
            self._head_phase_peak = max(self._head_phase_peak, self._read_and_reset_peak())
            self._in_backward_recompute = True
        self._window = index
        start, start_mark = self._reader.allocated(), self._reader.mark()
        output = function(*args, **kwargs)
        self._recompute_marks[index].append((start_mark, self._reader.mark()))
        self._recompute_bytes[index] = max(self._recompute_bytes[index], self._reader.allocated() - start)
        return output


def step_memory_across_ranks(local: StepMemory, world_min_tokens: int, token_bound: int) -> StepMemory:
    """COLLECTIVE, one all-reduce of the readings each rank priced at ``token_bound`` from ``world_min_tokens``: the
    input takes the world MIN and the rest the MAX, since the prediction shrinks with the input and grows with the
    peaks and recompute bytes, the budget shrinks with non-torch bytes and the reserved ratio, and the step waits for
    the slowest recompute. The ratio is each rank's own; the world's reserved peak is the world peak at the largest."""
    priced = price_at_token_bound(local, world_min_tokens, token_bound)
    layers = len(priced.layer_recompute_bytes)
    ratio = -(-priced.reserved_peak * RESERVED_RATIO_SCALE // max(priced.peak, 1))
    scalars = [
        priced.peak,
        priced.head_phase_peak,
        priced.optimizer_peak,
        -priced.layer_input_bytes,
        ratio,
        priced.non_torch_bytes,
        priced.static_bytes,
    ]
    reduced = rank_max(
        [*scalars, *priced.layer_backward_peaks, *priced.layer_recompute_bytes, *priced.layer_recompute_us]
    )
    peak, head, optimizer, neg_input, world_ratio, non_torch, static = reduced[: len(scalars)]
    per_layer = reduced[len(scalars) :]
    return StepMemory(
        peak=peak,
        head_phase_peak=head,
        layer_backward_peaks=tuple(per_layer[:layers]),
        optimizer_peak=optimizer,
        layer_recompute_bytes=tuple(per_layer[layers : 2 * layers]),
        layer_recompute_us=tuple(per_layer[2 * layers :]),
        layer_input_bytes=-neg_input,
        reserved_peak=-(-peak * world_ratio // RESERVED_RATIO_SCALE),
        non_torch_bytes=non_torch,
        static_bytes=static,
        tokens=token_bound,
    )


def agree_plan(plan: GradientCheckpointingPlan) -> None:
    """COLLECTIVE: raise on every rank when any rank resolved a different plan: inputs are world-reduced, so it is a
    resolver bug, and it would hang FSDP's gathers and the EP collectives, as checkpointed and plain layers run them
    at different times."""
    reject_divergent_settings(
        asdict(plan), "The resolved gradient-checkpointing plan", f"{PLAN_OFF_REMEDY} to bypass the plan."
    )


def install_token_bound_guard(
    model, token_bound: int, kept_layers: frozenset[int] | set[int]
) -> torch.utils.hooks.RemovableHandle:
    """COLLECTIVE on every training forward: when any rank feeds the decoder more tokens than the plan priced, every
    rank runs that micro-batch with all layers checkpointed, and the next micro-batch within the bound restores
    ``kept_layers``. The kept layers would outgrow the budget the plan fits them in; recomputing every layer is the
    same math, so losses and gradients do not move.

    The decision is the world's, one all-reduce (MAX) of the tokens before the first layer: a kept layer and a
    checkpointed one run FSDP's gathers and the EP collectives at different times, so a rank that kept its policy
    while another flipped would hang the world, and a rank that raised alone would leave the others in a collective
    until the NCCL timeout. The bound a trainer prices (SMPO's replayed batches) is exact only while the order it
    replayed is the order the sampler yields, so a larger batch means the order differed. The first layer's pre-hook
    runs once per forward (the recompute replays the checkpointed function inside the layer's hooks), so every rank
    reaches the reduce the same number of times."""
    kept = frozenset(kept_layers)
    degraded = False

    def guard(_module, args, kwargs):
        nonlocal degraded
        hidden = _decoder_input(args, kwargs)
        if not torch.is_grad_enabled() or hidden is None:
            return
        most = rank_max([hidden.numel() // hidden.shape[-1]])[0]
        over = most > token_bound
        if over and is_global_main_process():
            logger.warning(
                f"A micro-batch fed the decoder {most} tokens, past the {token_bound} the checkpointing plan priced "
                f"its kept layers at: this micro-batch runs every layer checkpointed on every rank."
            )
        if over != degraded:
            apply_checkpointing_policy(model, frozenset() if over else kept)
            degraded = over

    return plan_layers(model)[0].register_forward_pre_hook(guard, with_kwargs=True)


def save_gradient_checkpointing_plan(directory: str, plan: GradientCheckpointingPlan) -> None:
    """COLLECTIVE: publish ``plan`` as ``directory/RUN_PLAN_FILE`` from the FS-aware save rank(s); a write failure
    raises on every rank."""
    with barrier_on_exit(f"Writing {RUN_PLAN_FILE} to {directory}"):
        if is_fs_save_rank():
            os.makedirs(directory, exist_ok=True)
            with staged_file(directory, RUN_PLAN_FILE) as staged:
                staged.write_text(json.dumps(asdict(plan), indent=1, sort_keys=True))


def _read_gradient_checkpointing_plan(path: str) -> GradientCheckpointingPlan | None:
    """The record at ``path``, or None when there is none or another record version wrote it (no cap)."""
    if not os.path.isfile(path):
        return None
    with open(path) as handle:
        raw = json.load(handle)
    if raw.get("version") != RUN_PLAN_VERSION:
        if is_global_main_process():
            logger.warning(
                f"{path} has record version {raw.get('version')!r}, not {RUN_PLAN_VERSION}: it sets no cap here."
            )
        return None
    return GradientCheckpointingPlan(**{**raw, "kept_layers": tuple(raw["kept_layers"])})


def restore_kept_cap(output_dir: str, fingerprint: dict, num_layers: int) -> int:
    """COLLECTIVE: the most layers a previous run's record lets this run keep. Each rank reads its own node's copy and
    the world takes the lowest cap; an unreadable copy raises on every rank."""
    path = os.path.join(output_dir, RUN_PLAN_FILE)
    guard = DeferredRankFailure(f"Reading {path} (delete it on every node to plan without its cap)", ValueError)
    record = guard.run(lambda: _read_gradient_checkpointing_plan(path))
    cap = guard.run(lambda: resolve_kept_cap(record, fingerprint, num_layers))
    guard.reject()
    world_cap = rank_min([cap])[0]
    if is_global_main_process():
        mismatches = fingerprint_mismatches(record.fingerprint, fingerprint) if record is not None else []
        if world_cap < num_layers:
            logger.warning(
                f"A run that left {path} ended before it finished training on its checkpointing plan (an OOM, a "
                f"crash or a preemption), so this run keeps at most {world_cap} of {num_layers} layers unchecked, "
                f"half what it kept. Delete the file on every node to plan without that cap."
            )
        elif mismatches:
            logger.warning(f"{path} was made for other inputs ({'; '.join(mismatches)}): it sets no cap here.")
    return world_cap


def build_plan_context(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    trainer_cls: type,
    *,
    row_token_bound: int | None,
    multimodal_rows: bool,
) -> PlanContext:
    """The refusal facts of this run, ``row_token_bound`` and ``multimodal_rows`` as its collator builds them."""
    gc_kwargs = training_config.gradient_checkpointing_kwargs or {}
    return PlanContext(
        num_layers=len(plan_layers(model)),
        gradient_checkpointing=bool(training_config.gradient_checkpointing),
        every_n_layers_configured="every_n_layers" in gc_kwargs,
        offload=bool(gc_kwargs.get("offload", False)),
        pp_size=parallelism_config.pp_size,
        torch_compile=bool(training_config.torch_compile),
        trains_on_generated_rollouts=trainer_cls.SYNCS_TO_EXTERNAL_GENERATOR,
        auto_find_batch_size=bool(training_config.auto_find_batch_size),
        row_token_bound=row_token_bound,
        multimodal_rows=multimodal_rows,
        ep_group_size=parallelism_config.ep_group_size,
        looped_layers=is_looped(model.config),
        cuda=torch.cuda.is_available(),
    )


def build_plan_fingerprint(
    training_config, model, parallelism_config: ParallelismConfig, *, num_layers: int, total_device_bytes: int
) -> dict:
    """The run inputs an unfinished plan's record must match to cap this run's: model shape, row shape, parallel
    layout, device, attention backend, and the torch and transformers versions."""
    text_config = model.config.get_text_config()
    return {
        "model_type": text_config.model_type,
        "num_layers": num_layers,
        "hidden_size": text_config.hidden_size,
        "vocab_size": text_config.vocab_size,
        "attn_implementation": model.config._attn_implementation,
        "max_length": getattr(training_config, "max_length", None),
        "per_device_train_batch_size": training_config.per_device_train_batch_size,
        "gradient_accumulation_steps": training_config.gradient_accumulation_steps,
        "world_size": get_global_world_size(),
        "parallel_mode": parallelism_config.mode_string or "standard",
        "ep_size": parallelism_config.ep_size,
        "cp_size": parallelism_config.cp_size,
        "tp_size": parallelism_config.tp_size,
        "expert_tp_size": parallelism_config.expert_tp_size,
        "gpu_model": detect_gpu_model(),
        "total_device_bytes": total_device_bytes,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }


class GradientCheckpointingPlanCallback(TrainerCallback):
    """Measure this process's step :data:`MEASURE_STEP` fully checkpointed and keep unchecked, from the next step on,
    the layers whose recompute saves the most time per byte that the budget holds, at most ``max_kept``. The record is
    written unfinished and train end marks it finished, so the next run knows whether this one survived its plan."""

    def __init__(
        self,
        context: PlanContext,
        *,
        total_device_bytes: int,
        max_kept: int | None = None,
        reader: MemoryReader = CUDA_MEMORY,
    ):
        self.context = context
        self.total_device_bytes = total_device_bytes
        self.max_kept = context.num_layers if max_kept is None else max_kept
        self.reader = reader
        self.plan: GradientCheckpointingPlan | None = None
        self._steps_begun = 0
        self._probe: StepMemoryProbe | None = None
        self._guard: torch.utils.hooks.RemovableHandle | None = None

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        self._steps_begun += 1
        if self.plan is None and self._steps_begun == MEASURE_STEP:
            self._probe = StepMemoryProbe(model, self.reader)

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if self._probe is not None:
            self._probe.mark_backward_end()

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if self._probe is None:
            return
        probe, self._probe = self._probe, None
        # A failing close is joined before the reduce: a rank raising alone would strand its peers in it.
        guard = DeferredRankFailure("The checkpointing plan's measurement")
        reading = guard.run(probe.close)
        if reading is None:
            guard.reason = guard.reason or "no checkpointed layer recomputed in the measured step"
        guard.reject()
        bound = self.context.row_token_bound
        fewest, negated_most = rank_min([reading.tokens, -reading.most_tokens])
        if -negated_most > bound:
            self._settle(args, model, frozenset())
            if is_global_main_process():
                logger.warning(
                    f"A micro-batch fed the decoder {-negated_most} tokens, past the {bound} its rows allow, so the "
                    "checkpointing plan cannot price the run's largest one and keeps every layer checkpointed."
                )
            return
        # An EP rank's expert activations grow with every rank's tokens, so it prices from the world's fewest.
        world = step_memory_across_ranks(reading, fewest if self.context.ep_group_size > 1 else reading.tokens, bound)
        expandable = expandable_segments_active()
        # From the world's fewest tokens on every rank, so the margin is one number for the world.
        margin = extrapolation_margin(bound, fewest)
        budget = plan_budget_bytes(
            world, self.total_device_bytes, self.context.ep_group_size, expandable_segments=expandable, margin=margin
        )
        kept, predicted = resolve_kept_layers(world, budget, self.max_kept)
        self._settle(args, model, kept)
        if is_global_main_process():
            gib = 2**30
            cap = f", capped at {self.max_kept}" if self.max_kept < self.context.num_layers else ""
            held = f", cut by {margin:.1%} for pricing {bound / fewest:.1f}x the measured tokens" if margin else ""
            logger.info(
                f"Checkpointing plan at step {state.global_step}: {len(kept)} of {self.context.num_layers} layers kept "
                f"unchecked {list(self.plan.kept_layers)}{cap}, predicted peak {predicted / gib:.2f} GiB allocated at "
                f"{bound} tokens a micro-batch against a {budget / gib:.2f} GiB budget{held} (fully checkpointed: peak "
                f"{world.peak / gib:.2f} GiB, reserved {world.reserved_peak / gib:.2f} GiB, recompute "
                f"{sum(world.layer_recompute_us) / 1000:.1f} ms a step; budget fraction "
                f"{plan_budget_fraction(self.context.ep_group_size, expandable_segments=expandable)} with expandable "
                f"segments {'on' if expandable else 'off'})."
            )
            pairs = zip(world.layer_recompute_us, world.layer_recompute_bytes, strict=True)
            ledger = [(us, round(nbytes / 2**20, 1)) for us, nbytes in pairs]
            logger.info(f"Plan ledger (recompute us, recompute MiB) per layer at {bound} tokens: {ledger}")

    def _settle(self, args, model, kept: frozenset[int]) -> None:
        """COLLECTIVE: agree, apply and record the plan, guarding its token bound while it keeps any layer."""
        self.plan = GradientCheckpointingPlan(kept_layers=tuple(sorted(kept)), fingerprint=self.context.fingerprint)
        agree_plan(self.plan)
        apply_checkpointing_policy(model, kept)
        if kept:
            self._guard = install_token_bound_guard(model, self.context.row_token_bound, kept)
        save_gradient_checkpointing_plan(args.output_dir, self.plan)

    def on_train_end(self, args, state, control, **kwargs):
        if self._guard is not None:
            self._guard.remove()
            self._guard = None
        if self.plan is not None:
            save_gradient_checkpointing_plan(args.output_dir, replace(self.plan, finished=True))


def build_gradient_checkpointing_plan_callback(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    trainer_cls: type,
    *,
    row_token_bound: int | None,
    multimodal_rows: bool,
) -> GradientCheckpointingPlanCallback | None:
    """COLLECTIVE when the run qualifies: the callback, capped by the record in ``output_dir`` and budgeted on the
    world's smallest device. ``None`` for a run the plan cannot price, which keeps its configured checkpointing; the
    reasons are rank-uniform, so no rank reaches a collective alone. Raises on every rank when fingerprints differ."""
    context = build_plan_context(
        training_config,
        model,
        parallelism_config,
        trainer_cls,
        row_token_bound=row_token_bound,
        multimodal_rows=multimodal_rows,
    )
    reasons = refusal_reasons(context)
    if reasons:
        if is_global_main_process():
            logger.info(f"Gradient checkpointing stays as configured, with no plan: {'; '.join(reasons)}.")
        return None
    # The world MIN: one GPU model can report different totals (ECC mode, driver reservations).
    total_device_bytes = rank_min([torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory])[0]
    fingerprint = build_plan_fingerprint(
        training_config,
        model,
        parallelism_config,
        num_layers=context.num_layers,
        total_device_bytes=total_device_bytes,
    )
    context = replace(context, fingerprint=fingerprint)
    reject_divergent_settings(
        fingerprint,
        "The gradient-checkpointing plan's inputs",
        "gradient_checkpointing_plan: auto plans one policy for every rank; set it to off on a mixed cluster.",
    )
    max_kept = restore_kept_cap(training_config.output_dir, fingerprint, context.num_layers)
    return GradientCheckpointingPlanCallback(context, total_device_bytes=total_device_bytes, max_kept=max_kept)
