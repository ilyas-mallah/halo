"""A CUDA graph over one optimizer step, replayed at a fixed batch layout: the forward, backward and clip run with no
launch gap between them, and an optimizer that declares ``CAPTURES_STEP_GRAPH`` brings its own launches in too,
while the host keeps the eager step's bookkeeping. A trainer declares it (``SUPPORTS_STEP_GRAPH``); where the step is
not capturable it runs eager, and the main process logs why."""

import logging
import types
from typing import ClassVar

import torch
from accelerate.utils import is_peft_model
from torch import nn
from torch.nn.modules.dropout import _DropoutNd

from halo.env import env_flag
from halo.kernels.lowp.fp8_linear import set_launch_free
from halo.model_loading.liger.sync_free_cross_entropy import configure_sync_free_cross_entropy
from halo.models.segment_markers import is_single_row_varlen_batch
from halo.runtime.ranks import is_global_main_process
from halo.trainers.metrics.world_metrics import WorldMetrics

logger = logging.getLogger(__name__)

# Steps that run eager first: the first compiles every kernel, the second shows the step's peak memory.
EAGER_STEPS = 2
# The capture empties the allocator's cache first, so the graph's pool holds what the eager step held; the share keeps
# a margin for the segments the cache cannot release.
PEAK_SHARE = 0.75


def _new_graph() -> torch.cuda.CUDAGraph:
    """A fresh graph, built the way the step path always builds it. The diagnostic switch ``HALO_GRAPH_KEEP`` keeps the
    raw nodes instead, which is what lets the driver API count them; nothing in the step path reads them."""
    if env_flag("HALO_GRAPH_KEEP"):
        return torch.cuda.CUDAGraph(keep_graph=True)
    return torch.cuda.CUDAGraph()


def _captures_step_graph(optimizer) -> bool:
    """Whether the optimizer's own launches join the graph. AdamWBF16 keeps its fused launch on the host: a captured
    one reads a wild address on its first replay at 4B scale, so the graph holds the model's work and the step runs
    between two replays, as a trainer whose optimizer brings no table capture does."""
    return bool(getattr(optimizer, "CAPTURES_STEP_GRAPH", False))


def _dropout_reason(trainer) -> str | None:
    """Why live dropout keeps the step out of a graph: a captured recompute under checkpointing is not shown to draw the
    forward's masks, and a PEFT adapter's dropout is the same draw. None where the model drops nothing, or neither
    case applies. A capture that replays the eager masks (RNG state registered with the graph's generator) lifts this."""
    model = trainer.model
    dropouts = {name: m.p for name, m in model.named_modules() if isinstance(m, _DropoutNd) and m.p > 0}
    attention = getattr(getattr(model, "config", None), "attention_dropout", 0.0) or 0.0
    if attention > 0:
        dropouts["config.attention_dropout"] = attention
    if not dropouts:
        return None
    name, rate = next(iter(dropouts.items()))
    if is_peft_model(model) and any("lora_dropout" in key for key in dropouts):
        return (
            f"a PEFT model with lora_dropout above 0 ({name} p={rate}) draws masks the graph is not shown to repeat "
            f"in a recompute"
        )
    if getattr(trainer.args, "gradient_checkpointing", False) or any(
        getattr(m, "gradient_checkpointing", False) is True for m in model.modules()
    ):
        return (
            f"gradient checkpointing recomputes the forward over live dropout ({name} p={rate}), whose masks the graph "
            f"is not shown to repeat"
        )
    return None


def unreplayable_reason(trainer) -> str | None:
    """Why this trainer's step cannot run as a replayed CUDA graph; None where it can."""
    if not vars(type(trainer)).get("SUPPORTS_STEP_GRAPH", False):
        return f"{type(trainer).__name__} does not declare SUPPORTS_STEP_GRAPH itself"
    if not torch.cuda.is_available():
        return "no CUDA device"
    optimizer = getattr(trainer.optimizer, "optimizer", trainer.optimizer)
    if trainer.args.gradient_accumulation_steps != 1:
        return (
            f"one optimizer step spans {trainer.args.gradient_accumulation_steps} micro-batches, so the step "
            f"has no single batch layout to capture"
        )
    if getattr(trainer, "_pp_runner", None) is not None or trainer._ep_layers():
        return "a pipeline or expert-parallel step runs over stages and buffers a graph cannot hold"
    if trainer._device_mesh is not None or trainer._fsdp_wrapped or trainer.parallelism_config.cp_size > 1:
        return "a sharded or context-parallel step reduces across ranks inside its backward"
    if (reason := _dropout_reason(trainer)) is not None:
        return reason
    if not _captures_step_graph(optimizer):
        return None
    mixed = [p.dtype for group in optimizer.param_groups for p in group["params"] if p.dtype != torch.bfloat16]
    if mixed or not optimizer._use_triton:
        return "only a step whose every parameter takes the fused bf16 launch reads its scalars from tables"
    return None


def _unreplayable_batch_reason(inputs) -> str | None:
    """Why a step over ``inputs`` cannot run as the graph: a host tensor (the captured forward would copy it in from
    pageable memory) or padding, which the captured forward, taking no mask, would attend."""
    on_host = sorted(key for key, value in inputs.items() if isinstance(value, torch.Tensor) and not value.is_cuda)
    if on_host:
        return f"the batch holds host tensors {on_host}"
    mask = inputs.get("attention_mask")
    # The one-document varlen set certifies its row unpadded; any other mask is read back, as transformers' own
    # flash path reads it to drop an all-ones mask.
    if mask is not None and not is_single_row_varlen_batch(inputs) and not bool(mask.all()):
        return "the batch holds padding"
    return None


def _layout(inputs, num_items_in_batch) -> dict:
    """What a replay must match: each tensor's shape and dtype, every other value as it is."""
    layout = {
        key: (value.shape, value.dtype) if isinstance(value, torch.Tensor) else value for key, value in inputs.items()
    }
    num_items = num_items_in_batch
    layout[None] = (num_items.shape, num_items.dtype) if isinstance(num_items, torch.Tensor) else num_items
    return layout


class StepGraphMixin:
    """Captures the step in a CUDA graph after :data:`EAGER_STEPS` eager steps, then replays it per step. A replay
    keeps the eager step's host work: the trainer's loss and metric records, the clip norm's non-finite verdict, the
    optimizer's step counts and skip bookkeeping. A batch the graph cannot replay frees it, and the run goes on
    eager."""

    # Declared on the trainer class itself, as a subclass's own loss may read the host between forward and step.
    SUPPORTS_STEP_GRAPH: ClassVar[bool] = False

    _step_graph = None
    # Why no step of this run replays; set once the optimizer exists, or at a capture that could not be taken.
    _step_graph_off: str | None = None
    _step_graph_clip = None
    _step_graph_layout: dict | None = None
    # The captured forward's tensors, each overwritten by the replayed batch's.
    _step_graph_inputs: dict[str, torch.Tensor] = {}
    _step_graph_num_items: torch.Tensor | None = None
    _step_graph_loss: torch.Tensor | None = None
    _step_graph_norm: torch.Tensor | None = None
    # Per metric sink, the records the captured forward made, added again after each replay.
    _step_graph_records: list[tuple[WorldMetrics, dict]] = []
    # This step replayed the graph, so its gradients stay in place and its clip returns the captured norm.
    _step_graph_replayed = False
    # The highest eager step peak, read after each warm-up step's backward: a callback may reset the device's
    # peak at every step begin.
    _step_graph_peak = 0

    def _install_step_graph(self) -> None:
        """Called once the optimizer exists. A trainer that can replay takes the sync-free loss from its first step,
        so the eager steps compile what the capture records; one that cannot logs why on the main process."""
        self._step_graph_off = unreplayable_reason(self)
        if self._step_graph_off is not None:
            if is_global_main_process():
                logger.info(f"Step graph off: {self._step_graph_off}")
            return
        configure_sync_free_cross_entropy(True)
        # The FP8 cost gate stops charging a cast's CPU launches: the graph dispatches them once, at capture, and every
        # following step replays them. Declared here, before the first step, so no shape changes when the capture lands.
        set_launch_free(True)
        self._step_graph_clip = self.accelerator.clip_grad_norm_
        self.accelerator.clip_grad_norm_ = self._clip_or_replayed_norm
        for model in {id(self.model): self.model, id(self.model_wrapped): self.model_wrapped}.values():
            if model is not None:
                model.zero_grad = types.MethodType(_zero_grad_unless_replayed(self), model)

    def _step_graph_metric_sinks(self) -> tuple[WorldMetrics, ...]:
        """The metric sinks the training forward records into, whose records each replay adds again."""
        return ()

    def _clip_or_replayed_norm(self, parameters, max_norm, norm_type=2):
        """The installed clip: a replayed step's norm is the captured one and no pass over the gradients runs; any
        other step clips as the trainer installed it."""
        if self._step_graph_replayed:
            return self._step_graph_norm
        return self._step_graph_clip(parameters, max_norm, norm_type)

    def training_step(self, model, inputs, num_items_in_batch=None):
        """From step :data:`EAGER_STEPS` on, the captured step replayed over this batch; the first such step captures
        it. A batch of another layout, or one the graph cannot take, runs eager and turns the graph off for the rest of
        the run: a step whose batches differ has no single captured step to replay, and the trainer's own step, its
        token and attention accounting included, ran before this one was reached."""
        if self._step_graph_off is not None:
            return super().training_step(model, inputs, num_items_in_batch)
        if self.state.global_step < EAGER_STEPS:
            loss = super().training_step(model, inputs, num_items_in_batch)
            self._step_graph_peak = max(self._step_graph_peak, torch.cuda.max_memory_allocated())
            return loss
        if self._step_graph is None:
            self._capture_step_graph(model, inputs, num_items_in_batch)
        elif _layout(inputs, num_items_in_batch) != self._step_graph_layout:
            self._turn_step_graph_off(f"step {self.state.global_step}'s batch has another layout")
        elif (reason := _unreplayable_batch_reason(inputs)) is not None:
            self._turn_step_graph_off(f"step {self.state.global_step}: {reason}")
        if self._step_graph is None:
            return super().training_step(model, inputs, num_items_in_batch)
        return self._replay_step_graph(inputs, num_items_in_batch)

    def _replay_step_graph(self, inputs, num_items_in_batch) -> torch.Tensor:
        """Stage this batch and, where the optimizer joins the graph, this step's optimizer tables, then replay and
        record the step's metrics. The previous step's verdict settles first, so a skipped step's counts are back
        before its successor's tables are built."""
        self._settle_device_verdict()
        for key, static in self._step_graph_inputs.items():
            static.copy_(inputs[key], non_blocking=True)
        if self._step_graph_num_items is not None:
            self._step_graph_num_items.copy_(num_items_in_batch, non_blocking=True)
        optimizer = self._step_graph_optimizer()
        if _captures_step_graph(optimizer):
            optimizer.stage_graph_step()
            optimizer.replay_graph_steps()
        self._step_graph_replayed = True
        self._step_graph.replay()
        self._rearm_replayed_grad_scale()
        for sink, records in self._step_graph_records:
            sink.add_records(records)
        # The graph's loss buffer is written again by the next replay, so the step reports a copy of its own value: an
        # eager step returns a fresh tensor too, and no consumer can be handed a tensor the graph later overwrites.
        return self._step_graph_loss.clone()

    def _rearm_replayed_grad_scale(self) -> None:
        """Point the optimizer back at the deferred clip coefficient a replay just wrote.

        A clip that defers its coefficient hands the optimizer a device scalar instead of scaling every gradient, and on
        a replayed step that clip ran inside the graph: the copy into the optimizer's own buffer is captured and runs on
        every replay, but the Python that armed ``_grad_scale`` from it ran once, for the capture. The optimizer step that
        follows is host code and acts after this returns, so the coefficient is re-armed here, from the buffer the replay
        filled. Without this the second replayed step on steps its gradients unscaled, which at this row's
        ``max_grad_norm`` is a step an order of magnitude too large.
        """
        optimizer = self._step_graph_optimizer()
        rearm = getattr(optimizer, "rearm_deferred_grad_scale", None)
        if callable(rearm):
            rearm()

    def _capture_step_graph(self, model, inputs, num_items_in_batch) -> None:
        """Capture forward, backward, clip and, where the optimizer joins the graph, its launches over this batch's
        layout, executing nothing:
        the replay that follows runs the step. Turns the graph off where the eager peak leaves no room for its pool, the
        batch is not capturable, or the capture fails."""
        total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
        peak = self._step_graph_peak
        reason = _unreplayable_batch_reason(inputs)
        if reason is None and peak > PEAK_SHARE * total:
            reason = (
                f"the eager step peaks at {peak / 2**30:.0f} GiB of {total / 2**30:.0f} GiB, past {PEAK_SHARE:.0%}, "
                f"so the graph's memory pool could run out"
            )
        if reason is not None:
            self._turn_step_graph_off(reason)
            return
        self._step_graph_layout = _layout(inputs, num_items_in_batch)
        forward_inputs = dict(inputs)
        # An all-ones mask, which transformers would read back only to drop.
        forward_inputs.pop("attention_mask", None)
        self._step_graph_inputs = {
            key: value.clone() for key, value in forward_inputs.items() if isinstance(value, torch.Tensor)
        }
        forward_inputs.update(self._step_graph_inputs)
        num_items = num_items_in_batch
        if isinstance(num_items_in_batch, torch.Tensor):
            num_items = self._step_graph_num_items = num_items_in_batch.clone()
        # The captured step's counts are then exact; the eager step after each replay settles its own verdict.
        self._settle_device_verdict()
        sinks = self._step_graph_metric_sinks()
        held = [sink.take_records() for sink in sinks]
        optimizer = self._step_graph_optimizer()
        # The backward then allocates every gradient from the graph's pool, at the addresses each replay writes.
        optimizer.zero_grad(set_to_none=True)
        max_norm = self.args.max_grad_norm if self.args.max_grad_norm > 0 else float("inf")
        graph = _new_graph()
        try:
            # Thread-local: the loader's pinning thread allocates host memory while the main thread captures.
            with torch.cuda.graph(graph, capture_error_mode="thread_local"):
                loss = super().training_step(model, forward_inputs, num_items).detach()
                norm = self._step_graph_clip(model.parameters(), max_norm)
                if _captures_step_graph(optimizer):
                    optimizer.capture_graph_step(torch.isfinite(norm).logical_not_())
        except (RuntimeError, torch.AcceleratorError) as error:
            for sink, records in zip(sinks, held, strict=True):
                sink.take_records()
                sink.add_records(records)
            self._turn_step_graph_off(f"the capture failed: {type(error).__name__}: {error}", graph=graph)
            return
        self._step_graph_records = [(sink, sink.take_records()) for sink in sinks]
        for sink, records in zip(sinks, held, strict=True):
            sink.add_records(records)
        self._step_graph_loss, self._step_graph_norm = loss, norm
        self._step_graph = graph
        if is_global_main_process():
            logger.info(
                f"✓ Step graph: captured step {self.state.global_step} over "
                f"{sum(value.numel() for value in self._step_graph_inputs.values())} input elements"
            )

    def _turn_step_graph_off(self, reason: str, graph: torch.cuda.CUDAGraph | None = None) -> None:
        """Every following step runs eager: Liger's loss, the installed clip and the stock zero_grad. A captured graph
        is dropped with every tensor of its pool, the gradients included, and the pool goes back to the driver, so a
        point near the card's limit falls back to a step the base would have fit."""
        self._step_graph_off = reason
        optimizer = self._step_graph_optimizer()
        optimizer.zero_grad(set_to_none=True)
        if _captures_step_graph(optimizer):
            optimizer.release_graph_step()
        dropped, self._step_graph = graph if graph is not None else self._step_graph, None
        self._step_graph_loss = self._step_graph_norm = self._step_graph_num_items = None
        self._step_graph_inputs, self._step_graph_records = {}, []
        self._step_graph_replayed = False
        configure_sync_free_cross_entropy(False)
        # Every following step is eager again, so a cast's launches are that step's cost once more.
        set_launch_free(False)
        self.accelerator.clip_grad_norm_ = self._step_graph_clip
        for model in (self.model, self.model_wrapped):
            if model is not None and "zero_grad" in vars(model):
                del model.zero_grad
        # A capture reserves its own pool, and a capture that failed halfway still holds it: resetting the graph and
        # emptying the cache gives that memory back before the eager step allocates its own.
        if dropped is not None:
            dropped.reset()
        torch.cuda.empty_cache()
        if is_global_main_process():
            logger.warning(f"Step graph off: {reason}")

    def _step_graph_optimizer(self) -> torch.optim.Optimizer:
        """The optimizer that steps, inside accelerate's wrapper."""
        return getattr(self.optimizer, "optimizer", self.optimizer)


def _zero_grad_unless_replayed(trainer: StepGraphMixin):
    """``Module.zero_grad`` that keeps a replayed step's gradients, which the next replay overwrites in place."""

    def zero_grad(model: nn.Module, set_to_none: bool = True) -> None:
        if not trainer._step_graph_replayed:
            nn.Module.zero_grad(model, set_to_none=set_to_none)

    return zero_grad
