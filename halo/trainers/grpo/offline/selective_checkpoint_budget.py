"""Offline GRPO's operator-level selective checkpoint (``halo.models.selective_checkpoint``) on the steps whose retained
set the device holds, and the stock layer checkpoint on the others. The unpadded step hands the backbone one varlen row
of the batch's real tokens, so a layer's GEMM and attention outputs are a few GB and the replay of the matmuls is
what the selective checkpoint removes. Every layer then keeps ``retained_bytes_per_token`` for each token of the step
through the forward and the backward, so the choice is made per step, on the token count and on the allocator readings
of the last step that ran stock, and every rank takes the same one."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace

import torch
from transformers import TrainerCallback

from halo.callbacks.gradient_checkpointing_plan import CUDA_MEMORY, MemoryReader
from halo.env import env_flag, env_int
from halo.model_loading.dtype import resolve_training_dtype
from halo.models.gradient_checkpointing_plan import (
    StepMemory,
    plan_budget_bytes,
    plan_layers,
    predict_selective_peak,
)
from halo.models.selective_checkpoint import (
    OperatorSavePolicy,
    apply_selective_checkpoint,
    is_selective,
    non_reentrant_layers,
    retained_bytes_per_token,
)
from halo.runtime.consensus import rank_max
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# "0" keeps the stock layer checkpoint on every step, for the A/B against the selective one.
SELECTIVE_ENV = "HALO_GRPO_SELECTIVE_CHECKPOINT"
# Backbone tokens a step may hold under the selective checkpoint, in place of the allocator-based prediction: a bound
# measured for the shape, which also lets a step run selectively before any stock step has been read.
MAX_TOKENS_ENV = "HALO_GRPO_SELECTIVE_CHECKPOINT_MAX_TOKENS"
# The device share the predicted peak may fill. The stride run's 26 kept layers held 136.76 of the card's 139.81 GiB
# and ran out of memory at its second step, so the share leaves the allocator its fragmentation and the step to step
# spread of a peak the prediction scales by tokens alone.
BUDGET_FRACTION = 0.90
GIB = 2**30


@dataclass(frozen=True)
class StockStep:
    """One step that ran the stock layer checkpoint, from this rank's allocator: its backbone tokens, the bytes held at
    its begin (weights, optimizer state), its peak before the optimizer step and the reserved peak and non-allocator bytes
    :func:`halo.models.gradient_checkpointing_plan.plan_budget_bytes` reads."""

    tokens: int
    persistent: int
    peak: int
    reserved_peak: int
    non_torch: int


class SelectiveCheckpointBudget(TrainerCallback):
    """The run's two checkpoint functions, installed on the layers lazily and bound to a step by :meth:`choose` and
    :meth:`bind`. As a callback it reads the allocator at the begin of each step and before its optimizer step."""

    def __init__(
        self,
        *,
        num_layers: int,
        retained_per_token: int,
        total_device_bytes: int | None,
        max_tokens: int | None = None,
        reader: MemoryReader = CUDA_MEMORY,
    ):
        self.num_layers = num_layers
        self.retained_per_token = retained_per_token
        self.total_device_bytes = total_device_bytes
        self.max_tokens = max_tokens
        self.reader = reader
        self.policy = OperatorSavePolicy()
        self.selective = False
        self.stock: StockStep | None = None
        self._bound: bool | None = None
        self._refused = False
        self._announced = False
        self._local_tokens: int | None = None
        self._persistent = 0
        self._predicted = 0
        self._reported_ops = False

    def retained_bytes(self, tokens: int) -> int:
        """Everything the selective checkpoint holds across the layers for ``tokens`` backbone tokens."""
        return self.num_layers * self.retained_per_token * tokens

    def predicted_peak(self, tokens: int) -> tuple[int, int] | None:
        """This rank's predicted allocated peak and budget for a selective step of ``tokens``, from the last stock step:
        the bytes held now plus the stock step's activation peak (its peak less what it began with), scaled up with the
        tokens, plus the retained set. ``None`` before any stock step ran, or without a device total."""
        if self.stock is None or self.total_device_bytes is None:
            return None
        stock = self.stock
        activation = (stock.peak - stock.persistent) * max(1.0, tokens / max(stock.tokens, 1))
        peak = self.reader.allocated() + int(activation)
        reference = StepMemory(stock.peak, stock.peak, stock.peak, 0, 0, stock.reserved_peak, stock.non_torch)
        step = replace(reference, peak=peak, head_phase_peak=peak, backward_peak=peak)
        budget = plan_budget_bytes(reference, self.total_device_bytes, 1, BUDGET_FRACTION)
        return predict_selective_peak(step, self.num_layers, self.retained_per_token * tokens), budget

    def fits(self, tokens: int) -> tuple[bool, str]:
        """This rank's verdict and the reason, for a step whose largest micro-batch is ``tokens`` backbone tokens."""
        if self.max_tokens is not None:
            return tokens <= self.max_tokens, f"{tokens} tokens against {MAX_TOKENS_ENV}={self.max_tokens}"
        prediction = self.predicted_peak(tokens)
        if prediction is None:
            return False, "no stock step has been measured yet"
        predicted, budget = prediction
        self._predicted = predicted
        return predicted <= budget, f"predicted peak {predicted / GIB:.1f} GiB against a {budget / GIB:.1f} GiB budget"

    def choose(self, tokens: int | None) -> bool:
        """COLLECTIVE: whether the step takes the selective checkpoint, the same on every rank. A rank whose count never
        reached it (no count, an evaluation batch) and any rank whose prediction does not fit send the world to stock."""
        if tokens is None or self._refused:
            self.selective, self._local_tokens = False, tokens
            return False
        fit, reason = self.fits(tokens)
        unfit, widest = rank_max([int(not fit), tokens])
        selective = not unfit
        if selective != self.selective or not self._announced:
            self._announce(selective, widest, reason if fit == selective else f"a peer rank: {reason}")
            self._announced = True
        self.selective, self._local_tokens = selective, tokens
        return selective

    def _announce(self, selective: bool, tokens: int, reason: str) -> None:
        if is_global_main_process():
            name = "operator-level selective checkpoint" if selective else "stock layer checkpoint"
            logger.info(
                f"Gradient checkpointing: {name} for a step of up to {tokens} backbone tokens a rank "
                f"({self.retained_bytes(tokens) / GIB:.1f} GiB retained if selective; {reason})"
            )

    def bind(self, model, *, unpadded: bool) -> None:
        """Install the step's function on the layers when it differs from the one installed. A micro-batch that runs
        padded keeps the stock one, as the count the choice was made on is its real tokens. A reentrant checkpoint takes
        no ``context_fn``: the run, which every rank configured alike, keeps the stock function and says so."""
        if self.selective and not unpadded:
            self.selective = False
            logger.warning(
                "A micro-batch runs padded in a step chosen for the selective checkpoint, whose count is the real tokens: "
                "it takes the stock layer checkpoint, and so does the rest of the step."
            )
        if self.selective and not non_reentrant_layers(model):
            self._refused, self.selective = True, False
            logger.warning(
                "Selective checkpoint stays off: the layers' checkpoint function is reentrant, and only a non-reentrant "
                "one takes a context_fn. Set gradient_checkpointing_kwargs.use_reentrant: false."
            )
        # A re-enable of gradient checkpointing installs the stock function again, whatever was bound.
        if self._bound != self.selective or (self.selective and not is_selective(plan_layers(model)[0])):
            apply_selective_checkpoint(model, self.policy if self.selective else None)
            self._bound = self.selective

    def on_step_begin(self, args, state, control, **kwargs):
        self._persistent = self.reader.allocated()
        self.reader.reset_peak()
        self.policy.saved.clear()

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        peak = self.reader.peak()
        if self._local_tokens is None:
            return
        if self.selective:
            self._report_step(peak)
            return
        self.stock = StockStep(
            self._local_tokens, self._persistent, peak, self.reader.reserved_peak(), self.reader.non_torch()
        )

    def _report_step(self, peak: int) -> None:
        if not is_global_main_process():
            return
        saved = {name: count / self.num_layers for name, count in self.policy.saved.items()}
        predicted = f"predicted {self._predicted / GIB:.2f}" if self._predicted else "no prediction"
        logger.info(
            f"Selective checkpoint step {self._local_tokens} tokens: peak {peak / GIB:.2f} GiB allocated "
            f"({predicted}); ops saved a layer: {saved}"
        )
        if not self._reported_ops and not (self.policy.saved.keys() & {"aten::mm", "aten::addmm"}):
            logger.warning(
                "The selective checkpoint saved no matmul output: it recomputes every GEMM, as the stock one."
            )
        self._reported_ops = True


def selective_checkpoint_budget(
    args, parallelism_config, model, *, unpadded: bool
) -> SelectiveCheckpointBudget | None:
    """``None`` (the stock layer checkpoint on every step) with the reason logged, unless the run checkpoints every layer
    non-reentrantly and its offline GRPO step packs the real tokens: the retained set of a padded row is the padded
    batch's, several times larger. Not under context or pipeline parallelism, with an explicit stride or with offload."""
    if not env_flag(SELECTIVE_ENV, True):
        return None
    kwargs = getattr(args, "gradient_checkpointing_kwargs", None) or {}
    refusals = {
        "gradient checkpointing is off": not args.gradient_checkpointing,
        "an explicit every_n_layers policy is never overridden": kwargs.get("every_n_layers", 1) != 1,
        "activation offload keeps the layer inputs on the host": bool(kwargs.get("offload")),
        "the unpadded step does not run": not unpadded,
        "context parallelism splits the sequence the budget counts": parallelism_config.is_cp_mode,
        "no text decoder layer is a GradientCheckpointingLayer": not plan_layers(model),
    }
    reasons = [reason for reason, refused in refusals.items() if refused]
    if reasons:
        if is_global_main_process():
            logger.info(f"Selective checkpoint stays off: {'; '.join(reasons)}.")
        return None
    max_tokens = env_int(MAX_TOKENS_ENV, None)
    if max_tokens is not None and max_tokens < 1:
        raise ValueError(f"{MAX_TOKENS_ENV}={max_tokens} is invalid: it is a positive count of backbone tokens.")
    total = None
    if torch.cuda.is_available():
        total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
    if total is None and max_tokens is None:
        if is_global_main_process():
            logger.info("Selective checkpoint stays off: no CUDA device to read the budget from.")
        return None
    layers = plan_layers(model)
    return SelectiveCheckpointBudget(
        num_layers=len(layers),
        retained_per_token=retained_bytes_per_token(layers[0], resolve_training_dtype(args).itemsize),
        total_device_bytes=total,
        max_tokens=max_tokens,
    )
