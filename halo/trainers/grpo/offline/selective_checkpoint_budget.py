"""Offline GRPO's operator-level selective checkpoint (``halo.models.selective_checkpoint``) on the steps whose retained
set the device holds, and the stock layer checkpoint on the others. Every layer keeps ``retained_bytes_per_token`` for
each token of the step through the forward and the backward, so the choice is made per step, on the token count and on
the allocator readings of the last step that ran stock, and every rank takes the same one."""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass

import torch
from transformers import TrainerCallback

from halo.callbacks.gradient_checkpointing_plan import CUDA_MEMORY, MemoryReader
from halo.env import env_flag, env_float, env_int
from halo.model_loading.dtype import resolve_training_dtype
from halo.models.gradient_checkpointing_plan import StepMemory, plan_layers, predict_selective_peak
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
# The share of the card the predicted allocated peak may fill, in place of BUDGET_FRACTION: a run sets it lower to be
# more careful or up to 0.99 to run more steps selectively (on the 4096x8 row's recorded widths, with rank balance, 0.93
# and 0.90 run all 95 measured steps selectively and 0.88 runs 94).
CARD_SHARE_ENV = "HALO_GRPO_SELECTIVE_CHECKPOINT_CARD_SHARE"
# The device share the predicted allocated peak may fill, less the bytes outside the allocator. The stride run that ran
# out of memory held 136.76 GiB allocated of the card's 139.81 and asked for 1.80 more, so allocated bytes fill the
# card to within the context's own share: this leaves 7 percent (9.8 GiB) for the step to step spread of a peak the
# prediction only scales by tokens. It is not scaled by the reserved-to-allocated ratio of the stock step: that ratio
# (0.84 on the 4096x8 row, 88.77 allocated of 105.21 reserved) is the allocator's cache from the widest step, which
# it frees before it fails an allocation, and scaling by it took 15 percent off a budget the retained set did not
# need to fit under. The default is 0.88, the share the measured Modal run (arm D, 4.5886 samples/s/GPU, 117.11 GiB
# peak allocated, selective on 94 of 95 steps, no step over its estimate) ran at: the shipped head is the measured one.
BUDGET_FRACTION = 0.88
# The most the feedback margin may take off the budget: a step whose measured peak went over its prediction raises the
# margin by the excess (the largest excess seen, any rank's), up to this.
MARGIN_CAP = 8 * 2**30
# Steps from which a missing stock reading is a fault: the first step has none, the second is read from the first.
READING_DUE_STEP = 3
# Measured window of the reference benchmark, 1-based.
MEASURED_FROM_STEP = 6
GIB = 2**30


@dataclass(frozen=True)
class StockStep:
    """One step that ran the stock layer checkpoint, from this rank's allocator: its backbone tokens, the bytes held at
    its begin (weights, optimizer state), the bytes held once its backward ended (those and the gradients), its peak
    before the optimizer step, and the bytes outside the allocator."""

    tokens: int
    persistent: int
    floor: int
    peak: int
    non_torch: int


class SelectiveCheckpointBudget(TrainerCallback):
    """The run's two checkpoint functions, installed on the layers lazily and bound to a step by :meth:`choose` and
    :meth:`bind`. As a callback it reads the allocator at the begin of each step and before its optimizer step, and
    logs each step's policy and the run's share of selective steps."""

    def __init__(
        self,
        *,
        num_layers: int,
        retained_per_token: int,
        total_device_bytes: int | None,
        max_tokens: int | None = None,
        reader: MemoryReader | None = None,
        card_share: float = BUDGET_FRACTION,
    ):
        self.num_layers = num_layers
        self.retained_per_token = retained_per_token
        self.total_device_bytes = total_device_bytes
        self.max_tokens = max_tokens
        self.card_share = card_share
        # Bytes the budget gives up for a measured peak that went over its prediction, and the last step's signed error.
        self.margin = 0
        self.error: int | None = None
        self.reader = reader or CUDA_MEMORY
        self.policy = OperatorSavePolicy()
        self.selective = False
        self.stock: StockStep | None = None
        # One (selective, kind) per optimizer step: the policy it ran under and, for a stock step, why.
        self.history: list[tuple[bool, str]] = []
        self._bound: bool | None = None
        self._refused = False
        self._announced = False
        self._decided = 0
        self._local_tokens: int | None = None
        self._reason = ""
        self._kind = ""
        self._persistent = 0
        self._predicted = 0
        self._stock_estimate = 0
        self._read_this_step = False
        self._reported_ops = False

    def retained_bytes(self, tokens: int) -> int:
        """Everything the selective checkpoint holds across the layers for ``tokens`` backbone tokens."""
        return self.num_layers * self.retained_per_token * tokens

    def predicted_peak(self, tokens: int) -> tuple[int, int] | None:
        """This rank's predicted allocated peak and budget for a selective step of ``tokens``, from the last stock step:
        what is held now and the gradients that step held at its backward's end, its activation peak (its peak less what
        it held then) scaled up with the tokens, plus the retained set. ``None`` before any stock step ran, or without a
        device total."""
        if self.stock is None or self.total_device_bytes is None:
            return None
        stock = self.stock
        gradients = max(stock.floor - stock.persistent, 0)
        activations = max(stock.peak - stock.floor, 0) * max(1.0, tokens / max(stock.tokens, 1))
        peak = self.reader.allocated() + gradients + int(activations)
        step = StepMemory(peak, peak, peak, 0, 0, 0, stock.non_torch)
        budget = int(self.total_device_bytes * self.card_share) - stock.non_torch - self.margin
        self._stock_estimate = peak
        return predict_selective_peak(step, self.num_layers, self.retained_per_token * tokens), budget

    def fits(self, tokens: int) -> tuple[bool, str]:
        """This rank's verdict and the reason, for a step whose largest micro-batch is ``tokens`` backbone tokens."""
        self._predicted = self._stock_estimate = 0
        prediction = self.predicted_peak(tokens)
        if prediction is not None:
            self._predicted = prediction[0]
        if self.max_tokens is not None:
            fit = tokens <= self.max_tokens
            self._kind = "fits" if fit else "over the token bound"
            return fit, f"{tokens} tokens against {MAX_TOKENS_ENV}={self.max_tokens}"
        if prediction is None:
            self._kind = "no stock reading yet"
            return False, "no stock step has been measured yet"
        predicted, budget = prediction
        self._kind = "fits" if predicted <= budget else "over the memory budget"
        verdict = "fits" if predicted <= budget else "does not fit"
        return (
            predicted <= budget,
            f"predicted peak {predicted / GIB:.1f} GiB {verdict} a {budget / GIB:.1f} GiB budget",
        )

    def choose(self, tokens: int | None) -> bool:
        """COLLECTIVE: whether the step takes the selective checkpoint, the same on every rank. A rank whose count never
        reached it (no count, an evaluation batch) and any rank whose prediction does not fit send the world to stock.
        Raises on every rank when a rank has still no stock reading at :data:`READING_DUE_STEP`, as the step's events
        never reached the callback and the gate would stay on stock for the whole run."""
        if tokens is None or self._refused:
            self.selective, self._local_tokens = False, tokens
            self._reason = self._kind = "no token count" if tokens is None else "refused for this run"
            return False
        self._decided += 1
        fit, reason = self.fits(tokens)
        unreadable = int(self.max_tokens is None and self.stock is None and self._decided >= READING_DUE_STEP)
        unfit, widest, no_reading, margin = rank_max([int(not fit), tokens, unreadable, self.margin])
        self.margin = max(self.margin, margin)
        if no_reading:
            raise RuntimeError(
                f"Selective checkpoint: no stock step has been read by step {self._decided} (a rank's allocator readings "
                f"never reached the callback), so the gate would keep every step on the stock checkpoint. Set "
                f"{SELECTIVE_ENV}=0 to run stock on purpose, or {MAX_TOKENS_ENV} to bound the tokens by hand."
            )
        selective = not unfit
        self._reason = reason if fit == selective else f"a peer rank: {reason}"
        if fit != selective:
            self._kind = "a peer rank did not fit"
        if selective != self.selective or not self._announced:
            self._announce(selective, widest)
            self._announced = True
        self.selective, self._local_tokens = selective, tokens
        return selective

    def _announce(self, selective: bool, tokens: int) -> None:
        if is_global_main_process():
            name = "operator-level selective checkpoint" if selective else "stock layer checkpoint"
            logger.info(
                f"Gradient checkpointing: {name} for step {self._decided}, up to {tokens} backbone tokens a rank "
                f"({self.retained_bytes(tokens) / GIB:.1f} GiB retained if selective; {self._reason})"
            )

    def bind(self, model, *, unpadded: bool) -> None:
        """Install the step's function on the layers when it differs from the one installed. A micro-batch that runs
        padded keeps the stock one, as the count the choice was made on is its real tokens. A reentrant checkpoint takes
        no ``context_fn``: the run, which every rank configured alike, keeps the stock function and says so."""
        if self.selective and not unpadded:
            self.selective, self._reason, self._kind = False, "a micro-batch ran padded", "a micro-batch ran padded"
            logger.warning(
                "A micro-batch runs padded in a step chosen for the selective checkpoint, whose count is the real tokens: "
                "it takes the stock layer checkpoint, and so does the rest of the step."
            )
        if self.selective and not non_reentrant_layers(model):
            self._refused, self.selective = True, False
            self._reason = self._kind = "the checkpoint is reentrant"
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
        self._read_this_step = False
        self.reader.reset_peak()
        self.policy.saved.clear()

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        self._read_step(self.reader.peak(), self.reader.allocated())

    def on_step_end(self, args, state, control, **kwargs):
        """A step whose pre-optimizer event never came is read here, from the peak of the whole step and with no gradient
        bytes known, which only raises the prediction; the history has the step's policy either way."""
        if not self._read_this_step and self._local_tokens is not None:
            logger.warning(
                "The selective checkpoint callback missed the pre-optimizer event of this step; reading its peak at the step's end."
            )
            self._read_step(self.reader.peak(), self._persistent)
        if self._local_tokens is not None:
            self.history.append((self.selective, self._kind))

    def _read_step(self, peak: int, floor: int) -> None:
        self._read_this_step = True
        if self._local_tokens is None:
            return
        expected = self._predicted if self.selective else self._stock_estimate
        self.error = peak - expected if expected else None
        if self.error is not None and self.error > 0:
            self.margin = min(MARGIN_CAP, max(self.margin, self.error))
        if not self.selective:
            self.stock = StockStep(self._local_tokens, self._persistent, floor, peak, self.reader.non_torch())
        if is_global_main_process():
            name = "selective" if self.selective else "stock"
            against = (
                f"{'predicted' if self.selective else 'stock estimate'} {expected / GIB:.2f} GiB, error "
                f"{self.error / GIB:+.2f} GiB, margin {self.margin / GIB:.2f} GiB"
                if self.error is not None
                else "no prediction yet"
            )
            logger.info(
                f"Checkpoint step {self._decided}: {name}, {self._local_tokens} tokens, measured peak {peak / GIB:.2f} GiB "
                f"allocated before the optimizer ({against}); {self._reason}"
            )
            if self.selective:
                self._report_ops()

    def _report_ops(self) -> None:
        saved = {name: count / self.num_layers for name, count in self.policy.saved.items()}
        logger.info(f"Selective checkpoint step {self._decided}: ops saved a layer: {saved}")
        if not self._reported_ops and not (self.policy.saved.keys() & {"aten::mm", "aten::addmm"}):
            logger.warning(
                "The selective checkpoint saved no matmul output: it recomputes every GEMM, as the stock one."
            )
        self._reported_ops = True

    def on_train_end(self, args, state, control, **kwargs):
        if is_global_main_process() and self.history:
            logger.info(self.summary())

    def summary(self) -> str:
        """The run's share of selective steps, overall and over the reference benchmark's measured window, and why each
        stock step took the stock checkpoint."""
        steps = len(self.history)
        selective = sum(chosen for chosen, _ in self.history)
        window = self.history[MEASURED_FROM_STEP - 1 :]
        in_window = sum(chosen for chosen, _ in window)
        reasons = Counter(kind for chosen, kind in self.history if not chosen)
        return (
            f"Selective checkpoint summary: {selective} of {steps} steps ran selectively ({selective / steps:.0%}); "
            f"in steps {MEASURED_FROM_STEP} to {steps}: {in_window} of {len(window)}; "
            f"stock steps by reason: {dict(reasons)}"
        )


def _device_total_bytes() -> int | None:
    if not torch.cuda.is_available():
        return None
    return torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory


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
    card_share = env_float(CARD_SHARE_ENV, BUDGET_FRACTION)
    if not 0.5 <= card_share <= 0.99:
        raise ValueError(f"{CARD_SHARE_ENV}={card_share} is invalid: it is the share of the card, from 0.5 to 0.99.")
    total = _device_total_bytes()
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
        card_share=card_share,
    )
