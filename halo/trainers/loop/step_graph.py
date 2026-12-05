"""A CUDA graph over one optimizer step, replayed at a fixed batch layout: the forward, backward and clip run with no
launch gap between them, and an optimizer that declares ``CAPTURES_STEP_GRAPH`` brings its own launches in too,
while the host keeps the eager step's bookkeeping. A trainer declares it (``SUPPORTS_STEP_GRAPH``); where the step is
not capturable it runs eager, and the main process logs why."""

import functools
import logging
import time
import types
from typing import ClassVar

import torch
import torch.nn.functional as F
from accelerate.utils import is_peft_model
from torch import nn
from torch.nn.modules.dropout import _DropoutNd
from torch.utils.checkpoint import checkpoint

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


# Torch lines on which dropout under a CUDA graph capture was measured: a checkpointed recompute draws the forward's
# masks (bitwise), each replay draws fresh ones, and twenty captured steps stay in the kit's loss band. Proof: HF job
#  on one H200 (torch 2.11.0+cu130, one tiny PEFT Qwen3 with 28 lora_dropout modules, checkpoint
# non reentrant and reentrant, the checkpoint's default RNG preservation), notes in
# optimization/hf/sft-step-time/lever-notes/sft-lora-dropout-capture-result.md. torch's checkpoint has no capture branch:
# it works through the CUDA generator's own state calls, so another torch line may differ and is declined.
VERIFIED_DROPOUT_TORCH: tuple[str, ...] = ("2.11.",)
# The checkpoint arguments the proof covered; any other (a generator, a context function) is declined.
_VERIFIED_CHECKPOINT_KEYWORDS = frozenset({"use_reentrant", "preserve_rng_state"})
# The self test's mask: the row's rate, bf16 as the row, and a size at which the rate's standard deviation is 8.5e-4, so
# the tolerance is about six of them.
SELF_TEST_P = 0.05
SELF_TEST_NUMEL = 1 << 16
SELF_TEST_RATE_TOLERANCE = 0.005


def _dropout_pair(w: torch.Tensor, use_reentrant: bool) -> torch.Tensor:
    """One checkpointed dropout and its backward. The output is the forward's mask (``w`` is ones, scaled by
    ``1 / (1 - p)``), and ``w.grad`` is the mask the backward's recompute drew, so the two are equal iff the recompute
    redrew the forward's."""
    y = checkpoint(lambda t: F.dropout(t, SELF_TEST_P, training=True), w, use_reentrant=use_reentrant)
    y.sum().backward()
    return y


def _mask_problem(y: torch.Tensor, grad: torch.Tensor, use_reentrant: bool) -> str | None:
    """What is wrong with one pair: a recompute that drew other masks, or a rate that is not the module's p."""
    if not torch.equal(y, grad):
        return f"the recompute drew other masks than the forward (use_reentrant={use_reentrant})"
    zeros = float((y == 0).float().mean())
    if abs(zeros - SELF_TEST_P) > SELF_TEST_RATE_TOLERANCE:
        return f"{zeros:.4f} of a mask is zero, not p={SELF_TEST_P} within {SELF_TEST_RATE_TOLERANCE}"
    return None


def _captured_pairs(device: torch.device, use_reentrant: bool) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """The pair of two replays of one captured checkpointed dropout step, each as copies."""
    w = torch.ones(SELF_TEST_NUMEL, device=device, dtype=torch.bfloat16, requires_grad=True)
    side = torch.cuda.Stream(device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        _dropout_pair(w, use_reentrant)
    torch.cuda.current_stream(device).wait_stream(side)
    w.grad = None
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, capture_error_mode="thread_local"):
        y = _dropout_pair(w, use_reentrant)
    pairs = []
    for _ in range(2):
        graph.replay()
        torch.cuda.synchronize(device)
        pairs.append((y.detach().clone(), w.grad.detach().clone()))
    graph.reset()
    return pairs


def _dropout_self_test_problem(device: torch.device) -> str | None:
    """The proof's three answers, on the device in front of this run, for both checkpoint forms."""
    for use_reentrant in (False, True):
        first, second = _captured_pairs(device, use_reentrant)
        for y, grad in (first, second):
            if (problem := _mask_problem(y, grad, use_reentrant)) is not None:
                return problem
        if torch.equal(first[0], second[0]):
            return f"a replay drew the mask of the one before it (use_reentrant={use_reentrant})"
    return None


@functools.cache
def dropout_self_test() -> str | None:
    """None where a checkpointed dropout, captured in a graph on this device, passes the proof's checks, else what
    failed. Once per process, a few milliseconds, on one tiny layer. The run's RNG stream is left as it was: the test runs
    inside ``fork_rng`` (CPU and this CUDA device restored on exit, the seed it sets with them), and both states are read
    before and after and compared, a difference being a failure."""
    if not torch.cuda.is_available():
        return "no CUDA device to run it on"
    try:
        device = torch.device("cuda", torch.cuda.current_device())
        start = time.perf_counter()
        cpu_before, cuda_before = torch.get_rng_state(), torch.cuda.get_rng_state(device)
        with torch.random.fork_rng(devices=[device.index]):
            torch.manual_seed(0)
            problem = _dropout_self_test_problem(device)
        if not (
            torch.equal(cpu_before, torch.get_rng_state())
            and torch.equal(cuda_before, torch.cuda.get_rng_state(device))
        ):
            problem = problem or "it changed the run's RNG state"
        elapsed = 1000 * (time.perf_counter() - start)
    except Exception as error:
        return f"it could not run: {type(error).__name__}: {error}"
    if problem is None and is_global_main_process():
        logger.info(
            f"Step graph dropout self test passed in {elapsed:.0f} ms (p={SELF_TEST_P}, both checkpoint forms)"
        )
    return problem


def _unverified_checkpoint_reason(trainer) -> str | None:
    """Why the checkpoint the run configured is not the one the proof covered: ``preserve_rng_state`` off, any other
    argument (a generator, a context function), or a function that is not torch's own checkpoint. None where nothing is
    declared or all of it is covered."""
    declared = [(getattr(trainer.args, "gradient_checkpointing_kwargs", None) or {}, "gradient_checkpointing_kwargs")]
    for module in trainer.model.modules():
        function = getattr(module, "_gradient_checkpointing_func", None)
        if function is None or getattr(module, "gradient_checkpointing", False) is not True:
            continue
        while (wrapped := getattr(function, "__wrapped__", None)) is not None:
            function = wrapped
        if getattr(function, "func", function) is not checkpoint:
            return f"the checkpoint function {function!r} is not torch.utils.checkpoint.checkpoint"
        declared.append((getattr(function, "keywords", None) or {}, "the checkpoint function"))
    for keywords, source in declared:
        # Keys halo reads itself (every_n_layers, offload) never reach torch's checkpoint, so the args are screened for
        # the RNG ones only; the installed function's own keywords must all be covered.
        if keywords.get("preserve_rng_state", True) is not True:
            return f"{source} sets preserve_rng_state off, so a recompute does not restore the forward's RNG"
        if source != "gradient_checkpointing_kwargs" and not set(keywords) <= _VERIFIED_CHECKPOINT_KEYWORDS:
            return f"{source} passes {sorted(set(keywords) - _VERIFIED_CHECKPOINT_KEYWORDS)}, beyond what the proof covered"
        if any("generator" in key for key in keywords):
            return f"{source} passes a generator, a custom RNG the proof did not cover"
    return None


def _dropout_reason(trainer) -> str | None:
    """Why live dropout keeps the step out of a graph. None where the model drops nothing, or neither a PEFT adapter's
    dropout nor a checkpointed recompute is involved, and where the capture is verified: torch on
    :data:`VERIFIED_DROPOUT_TORCH`, the checkpoint one the proof covered (no ``preserve_rng_state`` off, no generator),
    and :func:`dropout_self_test` passing on this device. The proof is one run on torch 2.11 over one tiny model; what the
    real row does under it is measured by its own pair."""
    model = trainer.model
    dropouts = {name: m.p for name, m in model.named_modules() if isinstance(m, _DropoutNd) and m.p > 0}
    attention = getattr(getattr(model, "config", None), "attention_dropout", 0.0) or 0.0
    if attention > 0:
        dropouts["config.attention_dropout"] = attention
    if not dropouts:
        return None
    name, rate = next(iter(dropouts.items()))
    if is_peft_model(model) and any("lora_dropout" in key for key in dropouts):
        cause = f"a PEFT model with lora_dropout above 0 ({name} p={rate})"
    elif getattr(trainer.args, "gradient_checkpointing", False) or any(
        getattr(m, "gradient_checkpointing", False) is True for m in model.modules()
    ):
        cause = f"gradient checkpointing recomputes the forward over live dropout ({name} p={rate})"
    else:
        return None
    if not torch.__version__.startswith(VERIFIED_DROPOUT_TORCH):
        return (
            f"{cause} draws masks the graph is shown to repeat only on torch {'/'.join(VERIFIED_DROPOUT_TORCH)}x, "
            f"and this is torch {torch.__version__}"
        )
    if (reason := _unverified_checkpoint_reason(trainer)) is not None:
        return f"{cause} under a checkpoint the proof did not cover: {reason}"
    if (failure := dropout_self_test()) is not None:
        return f"dropout self test failed: {failure}"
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
    """Captures the step in a CUDA graph after :data:`EAGER_STEPS` eager steps, and after a trainer's own FP8 warm up
    past them, then replays it per step. A replay keeps the eager step's host work: the trainer's loss and metric
    records, the clip norm's non-finite verdict, the optimizer's step counts and skip bookkeeping. A batch the graph
    cannot replay frees it, and the run goes on eager."""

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
        """From step :data:`EAGER_STEPS` and the trainer's own warm up on, the captured step replayed over this batch;
        the first such step captures it. A batch of another layout, or one the graph cannot take, runs eager and turns
        the graph off for the rest of the run: a step whose batches differ has no single captured step to replay, and
        the trainer's own step, its token and attention accounting included, ran before this one was reached."""
        if self._step_graph_off is not None:
            return super().training_step(model, inputs, num_items_in_batch)
        # A trainer-declared FP8 warm up (fp8_warmup_steps, zero for every trainer without one) spends the eager budget:
        # its bf16 steps come ahead of the first armed step, which primes the scales, and the armed step after it, which
        # arms the emit caches, and both must stay eager or the capture bakes the unprimed path into every replay.
        if self.state.global_step < EAGER_STEPS + getattr(self, "fp8_warmup_steps", 0):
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
