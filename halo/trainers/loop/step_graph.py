"""A CUDA graph over one optimizer step, replayed at a fixed batch shape: the host work of the step still runs, and the
GPU runs the captured forward, backward, clip and optimizer launches with no launch gap between them. Where the step
is not capturable the trainer runs as it does without this mixin, and logs why."""

import logging
import types

import torch
from torch import nn

from halo.distributed.expert_parallel.deepep.backends import free_retired_ep_buffers
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Steps that run eager first: the first compiles every kernel, the second shows the step's peak memory.
EAGER_STEPS = 2
# A graph holds its own memory pool beside the eager step's peak, so the peak must leave a third of the device.
PEAK_SHARE = 2.0 / 3.0


def unreplayable_reason(trainer) -> str | None:
    """Why this trainer's step cannot run as a replayed CUDA graph; None where it can."""
    if not torch.cuda.is_available():
        return "no CUDA device"
    optimizer = getattr(trainer.optimizer, "optimizer", trainer.optimizer)
    if not isinstance(optimizer, AdamWBF16):
        return f"the optimizer is {type(optimizer).__name__}, not AdamWBF16"
    if trainer.args.gradient_accumulation_steps != 1:
        return (
            f"one optimizer step spans {trainer.args.gradient_accumulation_steps} micro-batches, so the step "
            f"has no single batch shape to capture"
        )
    if getattr(trainer, "_pp_runner", None) is not None or trainer._ep_layers():
        return "a pipeline or expert-parallel step runs over stages and buffers a graph cannot hold"
    if trainer._device_mesh is not None or trainer._fsdp_wrapped or trainer.parallelism_config.cp_size > 1:
        return "a sharded or context-parallel step reduces across ranks inside its backward"
    mixed = [p.dtype for group in optimizer.param_groups for p in group["params"] if p.dtype != torch.bfloat16]
    if mixed or not optimizer._use_triton:
        return "only a step whose every parameter takes the fused bf16 launch reads its scalars from tables"
    return None


class StepGraphMixin:
    """Captures the step in a CUDA graph after :data:`EAGER_STEPS` eager steps, then replays it per step. The host
    work of a replayed step is the eager step's own: the trainer's metrics, the clip norm's verdict and the optimizer's
    step counts and tables. A batch of another shape runs eager, and a non-finite step's update is skipped
    by the flag the graph itself computes."""

    _step_graph = None
    _step_graph_clip = None
    _step_graph_inputs: dict[str, torch.Tensor] = {}
    _step_graph_num_items: torch.Tensor | None = None
    _step_graph_loss: torch.Tensor | None = None
    _step_graph_norm: torch.Tensor | None = None
    # Why no step of this run replays; set at the first step that could have been captured.
    _step_graph_off: str | None = None
    # This step runs eager though a graph exists, since its batch has another shape.
    _step_graph_eager = False
    _step_graph_shape_logged = False

    def _install_step_graph(self) -> None:
        """Called once the optimizer exists. A trainer that can replay hands its optimizer's launches over from
        then on; one that cannot logs why on the main process."""
        self._step_graph_off = unreplayable_reason(self)
        if self._step_graph_off is not None:
            if is_global_main_process():
                logger.info(f"Step graph off: {self._step_graph_off}")
            return
        self._step_graph_optimizer().replay_launches()
        self._step_graph_clip = self.accelerator.clip_grad_norm_
        self.accelerator.clip_grad_norm_ = self._clip_or_replayed_norm
        for model in {id(self.model): self.model, id(self.model_wrapped): self.model_wrapped}.values():
            if model is not None:
                # The captured backward writes into the parameters' current grad storage.
                model.zero_grad = types.MethodType(_keep_grad_storage, model)

    def _clip_or_replayed_norm(self, parameters, max_norm, norm_type=2):
        """The installed clip: a replayed step's norm is the captured one, and it issues no pass over the gradients;
        any other step clips as the trainer installed it."""
        if self._step_graph is None or self._step_graph_eager:
            return self._step_graph_clip(parameters, max_norm, norm_type)
        return self._step_graph_norm

    def training_step(self, model, inputs, num_items_in_batch=None):
        """Replay the captured step over this batch's tensors, copied into the captured ones ahead of the replay."""
        if self._step_graph_off is not None or self.state.global_step < EAGER_STEPS:
            return super().training_step(model, inputs, num_items_in_batch)
        if self._step_graph is not None:
            if self._step_runs_eager(inputs):
                return super().training_step(model, inputs, num_items_in_batch)
            if self._step_graph_eager:
                self._step_graph_eager = False
                self._step_graph_optimizer().replay_launches()
            # The step's host work stays, as the eager step runs it past the forward and backward.
            self._accumulate_unmasked_output_tokens(self._extract_output_token_count(inputs))
            self._accumulate_attention_flops(inputs)
            self._set_window_end(self.accelerator.sync_gradients)
            self._copy_step_inputs(inputs, num_items_in_batch)
            self._step_graph.replay()
            self._finish_fsdp2_backward(model)
            if self.accelerator.sync_gradients:
                free_retired_ep_buffers()
            return self._step_graph_loss
        self._capture_step_graph(model, inputs, num_items_in_batch)
        return super().training_step(model, inputs, num_items_in_batch)

    def _step_runs_eager(self, inputs) -> bool:
        """A batch of another shape runs eager, as the graph holds one batch's. The optimizer launches again for
        it, and hands its launches back to the graph at the next replay."""
        if not self._batch_shape_differs(inputs):
            return False
        if is_global_main_process() and not self._step_graph_shape_logged:
            logger.info(f"Step graph: step {self.state.global_step} runs eager, the batch has another shape")
        self._step_graph_shape_logged = True
        self._step_graph_eager = True
        self._step_graph_optimizer().replay_launches(False)
        return True

    def _batch_shape_differs(self, inputs) -> bool:
        return any(
            not isinstance(inputs.get(key), torch.Tensor) or inputs[key].shape != static.shape
            for key, static in self._step_graph_inputs.items()
        )

    def _copy_step_inputs(self, inputs, num_items_in_batch) -> None:
        for key, static in self._step_graph_inputs.items():
            static.copy_(inputs[key], non_blocking=True)
        if self._step_graph_num_items is not None:
            self._step_graph_num_items.copy_(num_items_in_batch, non_blocking=True)

    def _capture_step_graph(self, model, inputs, num_items_in_batch) -> None:
        """Capture the step over this batch's tensors, at their fixed addresses, without executing it: the step
        itself then runs eager. The capture advances the optimizer's step counts, which are returned afterwards."""
        total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
        peak = torch.cuda.max_memory_allocated()
        if peak > PEAK_SHARE * total:
            self._turn_step_graph_off(
                f"the eager step peaks at {peak / 2**30:.0f} GiB of {total / 2**30:.0f} GiB, past "
                f"{PEAK_SHARE:.0%}, so the graph's own memory pool would not fit"
            )
            return
        self._step_graph_inputs = {
            key: value.clone() for key, value in inputs.items() if isinstance(value, torch.Tensor)
        }
        if isinstance(num_items_in_batch, torch.Tensor):
            self._step_graph_num_items = num_items_in_batch.clone()
        optimizer = self._step_graph_optimizer()
        optimizer.replay_launches(False)
        counts = [state["step"] for state in optimizer.state.values() if state]
        # This step's verdict is the eager step's to hand over; the capture arms the graph's own flag instead.
        armed, self._device_skip = self._device_skip, None
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            optimizer.zero_grad(set_to_none=False)
            self._step_graph_loss = (
                super().training_step(model, self._step_graph_inputs, self._step_graph_num_items).detach()
            )
            self._step_graph_norm = (
                self.accelerator.clip_grad_norm_(model.parameters(), self.args.max_grad_norm)
                if self.args.max_grad_norm > 0
                else self.accelerator.clip_grad_norm_(model.parameters(), float("inf"))
            )
            # The guard's device flag, taken inside the graph so the captured update skips a non-finite step
            # itself, as the eager launch reads the flag the host arms.
            optimizer.skip_next_step_if(torch.isfinite(self._step_graph_norm).logical_not_())
            self.optimizer.step()
        self._device_skip = armed
        for state, count in zip((state for state in optimizer.state.values() if state), counts, strict=True):
            state["step"] = count
        optimizer.zero_grad(set_to_none=False)
        optimizer.replay_launches()
        self._step_graph = graph
        if is_global_main_process():
            logger.info(
                f"✓ Step graph: captured step {self.state.global_step} over "
                f"{sum(value.numel() for value in self._step_graph_inputs.values())} input elements"
            )

    def _turn_step_graph_off(self, reason: str) -> None:
        """Give the launches back to the optimizer and the gradient storage to the trainer's own zero_grad."""
        self._step_graph_off = reason
        self._step_graph_optimizer().replay_launches(False)
        self.accelerator.clip_grad_norm_ = self._step_graph_clip
        for model in (self.model, self.model_wrapped):
            if model is not None and "zero_grad" in vars(model):
                del model.zero_grad
        if is_global_main_process():
            logger.info(f"Step graph off: {reason}")

    def _step_graph_optimizer(self) -> AdamWBF16:
        """The optimizer that steps, inside accelerate's wrapper."""
        return getattr(self.optimizer, "optimizer", self.optimizer)


def _keep_grad_storage(model: nn.Module, set_to_none: bool = True) -> None:
    """``Module.zero_grad`` that keeps every gradient's storage, where a graph replays the backward into it."""
    nn.Module.zero_grad(model, set_to_none=False)
