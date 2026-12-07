"""``gradient_checkpointing_plan``: measure one fully checkpointed step, agree a lighter policy across the world, apply
it from the next step, and record it in ``output_dir``, whose unfinished plan floors the next run's. A looped decoder
plans its layer calls, each pass priced on its own."""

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
from halo.env import micro_batch_min_row_tokens, micro_batch_split_rows
from halo.hardware import detect_gpu_model
from halo.models.gradient_checkpointing import in_backward_pass
from halo.models.gradient_checkpointing_plan import (
    PLAN_OFF_REMEDY,
    RUN_PLAN_VERSION,
    GradientCheckpointingPlan,
    PlanContext,
    StepMemory,
    apply_call_policy,
    apply_checkpointing_policy,
    call_floor_index,
    candidate_call_policies,
    candidate_policies,
    fingerprint_mismatches,
    plan_budget_bytes,
    plan_layers,
    recompute_floor_index,
    refusal_reasons,
    reject_unplannable_run,
    resolve_call_policy,
    resolve_policy,
    unchecked_call_set,
)
from halo.models.introspection.loops import is_looped, layer_passes
from halo.runtime.consensus import (
    DeferredRankFailure,
    barrier_on_exit,
    rank_max,
    rank_min,
    reject_across_ranks,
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
    """The probe's readings: host-side allocator stats on CUDA (no device sync), and once per plan the device
    bytes outside the allocator."""

    allocated: Callable[[], int]
    peak: Callable[[], int]
    reserved_peak: Callable[[], int]
    reset_peak: Callable[[], None]
    non_torch: Callable[[], int]


def _cuda_non_torch_bytes() -> int:
    free, total = torch.cuda.mem_get_info()
    return (total - free) - torch.cuda.memory_reserved()


CUDA_MEMORY = MemoryReader(
    torch.cuda.memory_allocated,
    torch.cuda.max_memory_allocated,
    torch.cuda.max_memory_reserved,
    torch.cuda.reset_peak_memory_stats,
    _cuda_non_torch_bytes,
)


class StepMemoryProbe:
    """One step's :class:`~halo.models.gradient_checkpointing_plan.StepMemory`, from a wrapper on every plan layer's
    checkpoint function, inside the recompute scope it installs: the peak at each micro-step's first backward
    recompute, each recompute's allocation delta, a checkpoint's input size and the peak before the optimizer step.
    transformers checkpoints a layer's ``forward``, inside its module hooks, so only the checkpointed function runs again
    in the recompute. Early stop is off for the step, so a non-reentrant recompute runs to its layer's end. With
    ``calls_per_forward`` it also keeps each call's recompute and input bytes in forward order, the largest over the
    step's micro-batches, and their largest token count."""

    def __init__(self, model, reader: MemoryReader, calls_per_forward: int = 0):
        self._reader = reader
        self._calls_per_forward = calls_per_forward
        self._call_inputs: list[int] = []
        self._step_tokens = 0
        self._head_phase_peak = 0
        self._backward_peak: int | None = None
        self._recompute: list[int] = []
        self._layer_input = 0
        self._in_backward_recompute = False
        self._checkpoint_funcs = {layer: layer._gradient_checkpointing_func for layer in plan_layers(model)}
        for layer, checkpoint in self._checkpoint_funcs.items():
            layer._gradient_checkpointing_func = self._measuring(checkpoint)
        self._early_stop = torch.utils.checkpoint.set_checkpoint_early_stop(False)
        self._early_stop.__enter__()
        reader.reset_peak()

    def mark_backward_end(self) -> None:
        """Take the peak of the step's forwards and backwards, before the optimizer step allocates its own."""
        self._backward_peak = self._reader.peak()

    def close(self) -> StepMemory | None:
        """Restore the checkpoint functions; the step's reading, or None when no layer recomputed (nothing
        checkpointed)."""
        for layer, checkpoint in self._checkpoint_funcs.items():
            layer._gradient_checkpointing_func = checkpoint
        self._early_stop.__exit__(None, None, None)
        if not self._recompute:
            return None
        peak = self._reader.peak()
        return StepMemory(
            peak=peak,
            head_phase_peak=self._head_phase_peak,
            backward_peak=peak if self._backward_peak is None else self._backward_peak,
            layer_recompute_bytes=max(self._recompute),
            layer_input_bytes=self._layer_input,
            reserved_peak=self._reader.reserved_peak(),
            non_torch_bytes=self._reader.non_torch(),
            call_recompute_bytes=self._per_call(self._recompute, reverse=True),
            call_input_bytes=self._per_call(self._call_inputs, reverse=False),
            step_tokens=self._step_tokens,
        )

    def _per_call(self, readings: list[int], *, reverse: bool) -> tuple[int, ...]:
        """One reading a call, forward order, the largest over micro-batches; a backward visits a micro-batch's calls
        last to first."""
        calls = self._calls_per_forward
        if not calls or len(readings) % calls:
            return ()
        micro_batches = [readings[start : start + calls] for start in range(0, len(readings), calls)]
        ordered = [chunk[::-1] if reverse else chunk for chunk in micro_batches]
        return tuple(max(column) for column in zip(*ordered, strict=True))

    def _measuring(self, checkpoint: Callable) -> Callable:
        """``functools.wraps`` keeps the scoped marker and the ``__wrapped__`` chain to the installed ``partial``."""

        @functools.wraps(checkpoint)
        def measuring(function: Callable, *args, **kwargs):
            return checkpoint(functools.partial(self._measure, function), *args, **kwargs)

        return measuring

    def _measure(self, function: Callable, *args, **kwargs):
        if not in_backward_pass():
            self._in_backward_recompute = False
            if args and isinstance(args[0], torch.Tensor):
                self._layer_input = args[0].untyped_storage().nbytes()
                self._call_inputs.append(self._layer_input)
                self._step_tokens = max(self._step_tokens, args[0].shape[:-1].numel())
            return function(*args, **kwargs)
        if not self._in_backward_recompute:
            self._head_phase_peak = max(self._head_phase_peak, self._reader.peak())
            self._in_backward_recompute = True
        start = self._reader.allocated()
        output = function(*args, **kwargs)
        self._recompute.append(self._reader.allocated() - start)
        return output


def step_memory_across_ranks(local: StepMemory) -> StepMemory:
    """COLLECTIVE, one all-reduce: the input takes the world MIN and the rest the MAX, since the prediction shrinks
    with the input and grows with the peaks and recompute bytes, and the budget shrinks with non-torch bytes and the
    reserved ratio. The ratio is each rank's own; the world's reserved peak is the world peak at the largest. The
    per-call readings of a looped decoder, planned on one device, pass through."""
    ratio = -(-local.reserved_peak * RESERVED_RATIO_SCALE // max(local.peak, 1))
    peak, head, backward, recompute, neg_input, world_ratio, non_torch = rank_max(
        [
            local.peak,
            local.head_phase_peak,
            local.backward_peak,
            local.layer_recompute_bytes,
            -local.layer_input_bytes,
            ratio,
            local.non_torch_bytes,
        ]
    )
    reserved = -(-peak * world_ratio // RESERVED_RATIO_SCALE)
    return StepMemory(
        peak,
        head,
        backward,
        recompute,
        -neg_input,
        reserved,
        non_torch,
        call_recompute_bytes=local.call_recompute_bytes,
        call_input_bytes=local.call_input_bytes,
        step_tokens=local.step_tokens,
    )


def agree_plan(plan: GradientCheckpointingPlan) -> None:
    """COLLECTIVE: raise on every rank when any rank resolved a different plan: inputs are world-reduced, so it is a
    resolver bug, and under FSDP it would hang, as checkpointed and plain layers gather at different times."""
    reject_divergent_settings(
        asdict(plan), "The resolved gradient-checkpointing plan", f"{PLAN_OFF_REMEDY} to bypass the plan."
    )


def save_gradient_checkpointing_plan(directory: str, plan: GradientCheckpointingPlan) -> None:
    """COLLECTIVE: publish ``plan`` as ``directory/RUN_PLAN_FILE`` from the FS-aware save rank(s); a write failure
    raises on every rank."""
    with barrier_on_exit(f"Writing {RUN_PLAN_FILE} to {directory}"):
        if is_fs_save_rank():
            os.makedirs(directory, exist_ok=True)
            with staged_file(directory, RUN_PLAN_FILE) as staged:
                staged.write_text(json.dumps(asdict(plan), indent=1, sort_keys=True))


def _read_gradient_checkpointing_plan(path: str) -> GradientCheckpointingPlan | None:
    """The record at ``path``, or None when there is none or another record version wrote it (no floor)."""
    if not os.path.isfile(path):
        return None
    with open(path) as handle:
        raw = json.load(handle)
    if raw.get("version") != RUN_PLAN_VERSION:
        if is_global_main_process():
            logger.warning(
                f"{path} has record version {raw.get('version')!r}, not {RUN_PLAN_VERSION}: it sets no floor here."
            )
        return None
    return GradientCheckpointingPlan(**raw)


def restore_recompute_floor(output_dir: str, fingerprint: dict, num_layers: int, num_calls: int = 0) -> int:
    """COLLECTIVE: the floor index a previous run's record sets on this run's plan, over the layer-count ladder or, with
    ``num_calls``, the call ladder. Each rank reads its own node's copy and the world takes the highest floor; an
    unreadable copy raises on every rank."""
    path = os.path.join(output_dir, RUN_PLAN_FILE)
    guard = DeferredRankFailure(f"Reading {path} (delete it on every node to plan without its floor)", ValueError)
    record = guard.run(lambda: _read_gradient_checkpointing_plan(path))
    if num_calls:
        floor = guard.run(lambda: call_floor_index(record, fingerprint, num_calls))
    else:
        floor = guard.run(lambda: recompute_floor_index(record, fingerprint, num_layers))
    guard.reject()
    world_floor = rank_max([floor])[0]
    if is_global_main_process():
        mismatches = fingerprint_mismatches(record.fingerprint, fingerprint) if record is not None else []
        if world_floor and num_calls:
            logger.warning(
                f"A run that left {path} ended before it finished training on its checkpointing plan (an OOM, a "
                f"crash or a preemption), so this run checkpoints at least one rung more: at most "
                f"{candidate_call_policies(num_calls)[world_floor]} of {num_calls} layer calls unchecked. Delete the "
                f"file on every node to plan without that floor."
            )
        elif world_floor:
            logger.warning(
                f"A run that left {path} ended before it finished training on its checkpointing plan (an OOM, a "
                f"crash or a preemption), so this run checkpoints at least one step more: every_n_layers="
                f"{candidate_policies(num_layers)[world_floor]} or tighter (0 = off, 1 = every layer). Delete the "
                f"file on every node to plan without that floor."
            )
        elif mismatches:
            logger.warning(f"{path} was made for other inputs ({'; '.join(mismatches)}): it sets no floor here.")
    return world_floor


def micro_batch_rows(batch_rows: int, row_tokens: int, split_rows: int, min_row_tokens: int) -> int:
    """Rows of one micro-batch: ``split_rows`` where the rows are at least ``min_row_tokens`` long, else the whole batch.
    A split of 0 and a batch of one row keep the batch whole."""
    if split_rows <= 0 or batch_rows <= 1 or row_tokens < min_row_tokens:
        return batch_rows
    return min(batch_rows, split_rows)


def micro_batch_refusals(training_config, parallelism_config, trainer_cls) -> list[str]:
    """Why this run cannot split its rows; empty when it can. Every reason is rank-uniform."""
    reasons = []
    if not trainer_cls.SPLITS_BATCH_ROWS:
        reasons.append(f"{trainer_cls.__name__} does not normalize its loss over the step's token count")
    if training_config.gradient_accumulation_steps != 1:
        reasons.append("gradient_accumulation_steps is not 1")
    if parallelism_config.has_custom_parallelism:
        reasons.append("a parallel axis (EP, CP, TP, ETP or PP)")
    if get_global_world_size() != 1:
        reasons.append("more than one rank")
    if not isinstance(getattr(training_config, "max_length", None), int):
        reasons.append("max_length does not bound a row")
    return reasons


def planned_micro_batch_rows(training_config, parallelism_config, trainer_cls) -> int:
    """Rows of the largest micro-batch a run's steps hold, as the budget and the refusals above decide before the
    trainer exists; the batch's own row count when nothing splits."""
    batch_rows = training_config.per_device_train_batch_size
    if micro_batch_refusals(training_config, parallelism_config, trainer_cls):
        return batch_rows
    return micro_batch_rows(
        batch_rows, training_config.max_length, micro_batch_split_rows(), micro_batch_min_row_tokens()
    )


def build_plan_context(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    trainer_cls: type,
    *,
    packed_rows: bool,
    multimodal_rows: bool,
) -> PlanContext:
    """The refusal facts of this run, ``packed_rows`` and ``multimodal_rows`` as its collator builds them."""
    gc_kwargs = training_config.gradient_checkpointing_kwargs or {}
    max_length = getattr(training_config, "max_length", None)
    return PlanContext(
        num_layers=len(plan_layers(model)),
        gradient_checkpointing=bool(training_config.gradient_checkpointing),
        every_n_layers_configured="every_n_layers" in gc_kwargs,
        offload=bool(gc_kwargs.get("offload", False)),
        pp_size=parallelism_config.pp_size,
        torch_compile=bool(training_config.torch_compile),
        trains_on_generated_rollouts=trainer_cls.SYNCS_TO_EXTERNAL_GENERATOR,
        auto_find_batch_size=bool(training_config.auto_find_batch_size),
        packed_rows=packed_rows,
        multimodal_rows=multimodal_rows,
        ep_group_size=parallelism_config.ep_group_size,
        num_calls=sum(layer_passes(model.config)) if is_looped(model.config) else 0,
        world_size=get_global_world_size(),
        max_step_tokens=(
            planned_micro_batch_rows(training_config, parallelism_config, trainer_cls) * max_length
            if isinstance(max_length, int)
            else None
        ),
    )


def build_plan_fingerprint(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    *,
    num_layers: int,
    num_calls: int = 0,
    total_device_bytes: int,
    max_step_tokens: int | None = None,
) -> dict:
    """The run inputs an unfinished plan's record must match to floor this run's: model shape and layer calls, row
    shape and the largest micro-batch, parallel layout, device, attention backend, and the torch and transformers
    versions."""
    text_config = model.config.get_text_config()
    return {
        "model_type": text_config.model_type,
        "num_layers": num_layers,
        "num_calls": num_calls,
        "hidden_size": text_config.hidden_size,
        "vocab_size": text_config.vocab_size,
        "attn_implementation": model.config._attn_implementation,
        "max_length": getattr(training_config, "max_length", None),
        "per_device_train_batch_size": training_config.per_device_train_batch_size,
        "gradient_accumulation_steps": training_config.gradient_accumulation_steps,
        "max_step_tokens": max_step_tokens,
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
    """Measure this process's step :data:`MEASURE_STEP` fully checkpointed and checkpoint only what the budget needs
    from the next step on, never below ``floor_index``. The record is written unfinished and train end marks it
    finished, so the next run knows whether this one survived its plan."""

    def __init__(
        self,
        context: PlanContext,
        *,
        total_device_bytes: int,
        floor_index: int = 0,
        reader: MemoryReader = CUDA_MEMORY,
    ):
        self.context = context
        self.total_device_bytes = total_device_bytes
        self.floor_index = floor_index
        self.reader = reader
        self.plan: GradientCheckpointingPlan | None = None
        self._steps_begun = 0
        self._probe: StepMemoryProbe | None = None

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        self._steps_begun += 1
        if self.plan is None and self._steps_begun == MEASURE_STEP:
            self._probe = StepMemoryProbe(model, self.reader, self.context.num_calls)

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if self._probe is not None:
            self._probe.mark_backward_end()

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if self._probe is None:
            return
        reading, self._probe = self._probe.close(), None
        # Joined before the reduce: a rank raising alone would strand its peers in it.
        reject_across_ranks(
            None if reading is not None else "no checkpointed layer recomputed in the measured step",
            "The checkpointing plan's measurement",
        )
        world = step_memory_across_ranks(reading)
        budget = plan_budget_bytes(world, self.total_device_bytes, self.context.ep_group_size)
        if self.context.num_calls:
            self._plan_calls(args, state, model, world, budget)
        else:
            self._plan_layers(args, state, model, world, budget)

    def _plan_layers(self, args, state, model, world: StepMemory, budget: int) -> None:
        every_n, predicted = resolve_policy(world, self.context.num_layers, budget, self.floor_index)
        self.plan = GradientCheckpointingPlan(every_n_layers=every_n, fingerprint=self.context.fingerprint)
        agree_plan(self.plan)
        apply_checkpointing_policy(model, every_n)
        save_gradient_checkpointing_plan(args.output_dir, self.plan)
        if is_global_main_process():
            gib = 2**30
            floor = (
                f", floored at every_n_layers={candidate_policies(self.context.num_layers)[self.floor_index]}"
                if self.floor_index
                else ""
            )
            logger.info(
                f"Checkpointing plan at step {state.global_step}: every_n_layers={every_n} (0 = off{floor}), "
                f"predicted peak {predicted / gib:.2f} GiB allocated against a {budget / gib:.2f} GiB budget (fully "
                f"checkpointed: peak {world.peak / gib:.2f} GiB, reserved {world.reserved_peak / gib:.2f} GiB, one "
                f"layer's activations {world.layer_recompute_bytes / gib:.3f} GiB)."
            )

    def _plan_calls(self, args, state, model, world: StepMemory, budget: int) -> None:
        """A measured micro-batch short of the run's largest prices no larger one, so it keeps every call checkpointed."""
        num_calls = self.context.num_calls
        if world.step_tokens < (self.context.max_step_tokens or 0) or len(world.call_recompute_bytes) != num_calls:
            unchecked, predicted = 0, world.peak
        else:
            unchecked, predicted = resolve_call_policy(world, budget, self.floor_index)
        self.plan = GradientCheckpointingPlan(
            every_n_layers=1, fingerprint=self.context.fingerprint, unchecked_calls=unchecked
        )
        agree_plan(self.plan)
        kept = unchecked_call_set(world, unchecked) if unchecked else frozenset()
        apply_call_policy(model, unchecked, num_calls, kept)
        save_gradient_checkpointing_plan(args.output_dir, self.plan)
        if is_global_main_process():
            gib = 2**30
            floor = f", floored at {candidate_call_policies(num_calls)[self.floor_index]}" if self.floor_index else ""
            logger.info(
                f"Checkpointing plan at step {state.global_step}: {unchecked} of {num_calls} layer calls unchecked "
                f"(calls {sorted(kept)}){floor}, predicted peak {predicted / gib:.2f} GiB allocated against a "
                f"{budget / gib:.2f} GiB budget (fully checkpointed: peak {world.peak / gib:.2f} GiB, reserved "
                f"{world.reserved_peak / gib:.2f} GiB, {world.step_tokens} tokens a micro-batch, one call's "
                f"activations {min(world.call_recompute_bytes) / gib:.3f} to {max(world.call_recompute_bytes) / gib:.3f}"
                f" GiB: {[round(size / gib, 3) for size in world.call_recompute_bytes]})."
            )

    def on_train_end(self, args, state, control, **kwargs):
        if self.plan is not None:
            save_gradient_checkpointing_plan(args.output_dir, replace(self.plan, finished=True))


def build_gradient_checkpointing_plan_callback(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    trainer_cls: type,
    *,
    packed_rows: bool,
    multimodal_rows: bool,
    strict: bool = True,
) -> GradientCheckpointingPlanCallback | None:
    """COLLECTIVE: the callback, floored by the record in ``output_dir`` and budgeted on the world's smallest device.
    Raises ``ValueError`` with every reason the run cannot take a plan, and on every rank when fingerprints differ.
    Not ``strict``, a run that cannot take one logs the reasons and gets ``None``, and stays fully checkpointed."""
    if not torch.cuda.is_available():
        if not strict:
            return None
        raise ValueError("gradient_checkpointing_plan: auto measures CUDA allocator readings and needs a GPU.")
    context = build_plan_context(
        training_config,
        model,
        parallelism_config,
        trainer_cls,
        packed_rows=packed_rows,
        multimodal_rows=multimodal_rows,
    )
    reasons = refusal_reasons(context)
    if reasons and not strict:
        if is_global_main_process():
            logger.info(f"The looped decoder stays fully checkpointed, with no plan: {'; '.join(reasons)}.")
        return None
    reject_unplannable_run(context)
    # The world MIN: one GPU model can report different totals (ECC mode, driver reservations).
    total_device_bytes = rank_min([torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory])[0]
    fingerprint = build_plan_fingerprint(
        training_config,
        model,
        parallelism_config,
        num_layers=context.num_layers,
        num_calls=context.num_calls,
        total_device_bytes=total_device_bytes,
        max_step_tokens=context.max_step_tokens,
    )
    context = replace(context, fingerprint=fingerprint)
    reject_divergent_settings(
        fingerprint,
        "The gradient-checkpointing plan's inputs",
        "gradient_checkpointing_plan: auto plans one policy for every rank; set it to off on a mixed cluster.",
    )
    floor_index = restore_recompute_floor(
        training_config.output_dir, fingerprint, context.num_layers, context.num_calls
    )
    return GradientCheckpointingPlanCallback(context, total_device_bytes=total_device_bytes, floor_index=floor_index)
