"""TRL's SFTTrainer under the trainer spine, with tree packing, router aux-loss weighting, the CP loss and its own loss
metrics, folded across the world once per log."""

import gc
import inspect
import logging
from functools import cached_property
from typing import ClassVar

import datasets
import torch
from accelerate.utils import is_peft_model
from transformers import Trainer
from trl import SFTTrainer
from trl.trainer.sft_trainer import DataCollatorForLanguageModeling as TRLDataCollatorForLanguageModeling

from halo.data.collators.supervised_capacity import (
    SUPERVISED_POSITIONS_KEY,
    SUPERVISED_TARGETS_KEY,
    SupervisedCapacityCollator,
    resolve_supervised_capacity,
)
from halo.distributed.context_parallel.sequence_chunks import cp_local_targets, cp_shift_against_full_labels
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.lowp.fp8_linear import set_fp8_warmup
from halo.model_loading.liger.cross_entropy import (
    declare_folded_bf16_loss_unit_upstream_scale,
    takes_shift_labels,
    token_accuracy_count,
    unpatch_loss_utils_bf16_loss,
)
from halo.model_loading.tokenizer_setup import resolve_tokenizer
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.moe.balancing import expert_load_token_weights
from halo.models.moe.config_fields import require_router_aux_loss_coef
from halo.models.mtp.acceptance import MTP_ACCEPTANCE_GREEDY, MTP_ACCEPTANCE_TV, MTP_SCORED_POSITIONS, MTP_TOP1
from halo.runtime.ranks import is_global_main_process
from halo.trainers.construction.ctor_slots import get_ctor_arg, get_ctor_config, resolve_ctor_positions
from halo.trainers.construction.trainer_rules import reject_cp_packed_collator, reject_multi_document_collator
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.grpo.offline.checkpoint_relief import install_checkpoint_relief
from halo.trainers.metrics.world_metrics import WorldMetrics

logger = logging.getLogger(__name__)

_CTOR_POSITIONS = resolve_ctor_positions(SFTTrainer, "model", "args", "data_collator", "train_dataset")


def _forward_owner(model):
    """The module whose class holds the forward the head reads: a PEFT wrapper's own ``forward(**kwargs)`` hands every
    argument on to its base model's."""
    return model.get_base_model() if is_peft_model(model) else model


def _forward_slices_by_position(model) -> bool:
    """Whether the model's own forward cuts its hidden states by ``logits_to_keep`` through transformers'
    ``slice_logits_to_keep``, which takes per-row positions; a forward that indexes a tensor itself reads them as one
    position list for every row."""
    return "slice_logits_to_keep" in inspect.unwrap(type(model).forward).__code__.co_names


def _hand_trl_a_row_stand_in(ctor_args: tuple, kwargs: dict) -> tuple[tuple, dict, torch.utils.data.Dataset | None]:
    """``(ctor_args, kwargs, rows)``: a map-style torch dataset of collated rows (the token mix) swapped for a one-row
    ``datasets.Dataset`` of its first row, and the dataset to restore after the base init, else ``rows`` None. TRL
    type-checks ``train_dataset`` against the ``datasets`` classes before it reads ``skip_prepare_dataset``, under
    which it reads only the first row's keys."""
    rows = get_ctor_arg(ctor_args, kwargs, "train_dataset", _CTOR_POSITIONS)
    if not isinstance(rows, torch.utils.data.Dataset) or isinstance(
        rows, datasets.Dataset | torch.utils.data.IterableDataset
    ):
        return ctor_args, kwargs, None
    training_args = get_ctor_config(ctor_args, kwargs, _CTOR_POSITIONS)
    if not (getattr(training_args, "dataset_kwargs", None) or {}).get("skip_prepare_dataset"):
        raise ValueError(
            f"train_dataset is a map-style {type(rows).__name__} of collated rows, which TRL's dataset preparation "
            "cannot map over. Pass it with dataset_kwargs={'skip_prepare_dataset': True}, as disable_trl_dataset_prep "
            "sets."
        )
    stand_in = datasets.Dataset.from_list([rows[0]])
    if "train_dataset" in kwargs:
        return ctor_args, {**kwargs, "train_dataset": stand_in}, rows
    slot = _CTOR_POSITIONS["train_dataset"]
    return (*ctor_args[:slot], stand_in, *ctor_args[slot + 1 :]), kwargs, rows


def _replace_chunked_nll_loss_type(training_args) -> None:
    """TRL defaults an unset ``loss_type`` to ``chunked_nll`` when ``use_liger_kernel`` is off, whose forward projects
    ``lm_head`` itself: it skips the family's head transform, the router aux loss and the logits a subclass's loss
    reads."""
    if training_args is None or getattr(training_args, "loss_type", None) != "chunked_nll":
        return
    if is_global_main_process():
        logger.warning(
            "Setting loss_type to 'nll': TRL's 'chunked_nll' replaces the model's forward with its own lm_head "
            "projection, which skips the family's head transform and the router aux loss."
        )
    training_args.loss_type = "nll"


@torch.no_grad()
def _record_loss_metrics(
    metrics: WorldMetrics,
    outputs,
    inputs,
    labels,
    cp_shard: tuple[int, int] | None,
    *,
    training: bool,
    selected_targets: torch.Tensor | None = None,
) -> None:
    """No collective and no host read. ``cp_shard`` is ``(cp_rank, cp_size)`` when the forward covers its chunk alone;
    a non-final rank's last position then predicts the next chunk's first token, as in the loss.
    ``selected_targets`` are the targets of a forward whose logits cover only the selected positions, slot for slot.

    Token accuracy is the only read of the logits, and only when the loss did not count it: the per-step entropy
    diagnostic that streamed the plane a second time is gone, since nothing in a run reads it.
    """
    logits = getattr(outputs, "logits", None)
    # The rank's own targets, which a forward that projects selected positions hands over itself.
    if selected_targets is not None:
        targets = selected_targets
    elif labels is None:
        targets = None
    else:
        targets = labels[:, 1:] if cp_shard is None else cp_local_targets(labels, *cp_shard)
    # Accuracy, cheapest source first. The bf16 fork counts the rows whose prediction is their target in the pass that
    # scores them and hands the count back on the loss; a fused head reports its own; only a loss that does neither
    # costs an argmax over this rank's logits plane.
    counted = token_accuracy_count(getattr(outputs, "loss", None))
    if targets is not None and counted is not None:
        metrics.fraction("mean_token_accuracy", counted, (targets != LABEL_IGNORE_INDEX).sum())
    elif targets is not None and getattr(outputs, "token_accuracy", None) is not None:
        tokens = (targets != LABEL_IGNORE_INDEX).sum()
        metrics.fraction("mean_token_accuracy", outputs.token_accuracy * tokens, tokens)
    elif labels is not None and logits is not None:
        if selected_targets is not None:
            shift_logits, shift_labels = logits, selected_targets
        elif cp_shard is not None:
            shift_logits, shift_labels = cp_shift_against_full_labels(logits, labels, *cp_shard)
        else:
            # Prompt-learning adapters prepend virtual-token logits the labels do not cover.
            shift_logits, shift_labels = logits[:, logits.size(1) - labels.size(1) : -1], labels[:, 1:]
        mask = shift_labels != LABEL_IGNORE_INDEX
        tokens = mask.sum()
        metrics.fraction("mean_token_accuracy", ((shift_logits.argmax(dim=-1) == shift_labels) & mask).sum(), tokens)
    # The whole batch on every rank, padding-free rows by their length: the flush divides the world sum by the ranks
    # sharing a batch. Only train advances the run's counter; eval contributes a structural zero.
    attention_mask = inputs.get("attention_mask")
    attended = attention_mask.sum() if attention_mask is not None else inputs["input_ids"].numel()
    metrics.sum("attended_tokens", attended * int(training))

    aux_loss = getattr(outputs, "aux_loss", None)
    if aux_loss is not None:
        # mean(): a family whose aux loss arrives per layer must still record one value.
        metrics.fraction("aux_loss", aux_loss.detach().mean(), 1)

    mtp_split = getattr(outputs, "mtp_loss_split", None)
    if mtp_split is not None:
        metrics.fraction("ntp_ce", mtp_split.next_token_sum, mtp_split.next_token_targets)
        metrics.fraction("mtp_ce", mtp_split.head_sum, mtp_split.head_targets)

    acceptance = getattr(outputs, "mtp_acceptance", None)
    if acceptance is not None:
        metrics.fraction(MTP_ACCEPTANCE_TV, acceptance.overlap_sum, acceptance.positions)
        metrics.fraction(MTP_ACCEPTANCE_GREEDY, acceptance.greedy_sum, acceptance.positions)
        metrics.fraction(MTP_TOP1, acceptance.top1_sum, acceptance.positions)
        metrics.sum(MTP_SCORED_POSITIONS, acceptance.positions)


def _hf_loss_scale(args, accelerator, tp_size: int | None) -> int | None:
    """The factor ``Trainer.compute_loss`` multiplies a ``num_items_in_batch`` loss by after the head, or None where the
    step's arguments do not say. One statement of HF's branch for both readers: the settle that decides whether the
    folded bf16 loss may keep the batch's own scale, and the router weighting that has to divide out that same factor.
    None is not 1: an unknown factor keeps the stock plane rather than printing a second scale."""
    average_tokens = getattr(args, "average_tokens_across_devices", None)
    if average_tokens is None:
        return None
    if not average_tokens:
        return 1
    # > 1 in the one-process DataParallel case, where HF multiplies by the devices sharing the batch.
    n_gpu = getattr(args, "n_gpu", None)
    if n_gpu is None:
        return None
    if n_gpu > 1:
        return n_gpu
    processes = getattr(accelerator, "num_processes", None)
    # TP ranks see replicated batches, so HF divides by ``num_processes`` and multiplies by ``processes // tp_size``.
    if processes is None or not tp_size:
        return None
    return processes // tp_size


class DistributedSFTTrainer(DistributedTrainerMixin, SFTTrainer):
    SUPPORTS_CP = True
    SUPPORTS_HYBRID_CP = True
    # Canonical last-stage loss; the PP-incompatible knobs are rejected in _split_pipeline_stage.
    PP_REFUSAL = None
    SUPPORTS_LOWP_PRECISION = True
    SUPPORTS_NATIVE_LOWP = True
    # Forwards with ``labels``, so ``*ForCausalLM.forward`` folds the router aux loss into outputs.loss.
    ROUTER_AUX_LOSS_ADDED_BY = "model_forward"
    # False lets loss-only eval take Liger's fused-CE ``skip_logits`` path; a subclass whose loss reads
    # ``outputs.logits`` must flip it (lce_forward returns None there, and raises without labels).
    LOSS_READS_LOGITS: ClassVar[bool] = False
    # False for a subclass whose own loss records none of the loss metrics below: their per-log flush would be a
    # world collective carrying nothing.
    RECORDS_LOSS_METRICS: ClassVar[bool] = True
    # The SFT step reads no host value between forward and optimizer, so the step graph may capture it.
    SUPPORTS_STEP_GRAPH = True
    # The steps this run's FP8 linears run in bf16 before they arm, set from ``sft_fp8_warmup_steps`` by the script
    # that installs them. Zero for a run without them, and for every other trainer.
    fp8_warmup_steps: int = 0

    def __init__(self, *args, **kwargs):
        _replace_chunked_nll_loss_type(get_ctor_config(args, kwargs, _CTOR_POSITIONS))
        kwargs = self._init_distributed_config(kwargs, ctor_args=args, ctor_positions=_CTOR_POSITIONS)
        collator = get_ctor_arg(args, kwargs, "data_collator", _CTOR_POSITIONS)
        reject_cp_packed_collator(collator, is_cp_mode=self.parallelism_config.is_cp_mode)
        args, kwargs, rows = _hand_trl_a_row_stand_in(args, kwargs)
        super().__init__(*args, **kwargs)
        if rows is not None:
            # Every loader reads the dataset from here at train time; the base init kept the stand-in.
            self.train_dataset = rows
        # On the model the base built, so a model id handed to the constructor is checked too.
        reject_multi_document_collator(collator, getattr(self.model, "config", None))
        if self.parallelism_config.is_cp_mode:
            # The CP loss is its own mean: HF's num_items_in_batch scaling would inflate it cp_size x.
            self.model_accepts_loss_kwargs = False
        self._configure_distributed_modes()

        self._loss_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}
        self._settle_folded_bf16_loss()
        self._install_supervised_capacity()
        self._install_checkpoint_relief()
        self._freeze_loaded_objects()

    def _install_checkpoint_relief(self) -> None:
        """The memory keyed keep plan on the model the base built, for a run whose step may replay as a CUDA graph: it
        only decides which layers recompute, and a run without checkpointing or with its own policy keeps what it set."""
        self._checkpoint_relief = None
        if getattr(self, "args", None) is None or getattr(self, "model", None) is None:
            # A construction that stubs the base init, as the trainer's own tests do, has no step to plan for.
            return
        self._checkpoint_relief = install_checkpoint_relief(
            self.args, self.model, peft=is_peft_model(self.model), step_graph=True
        )

    def _freeze_loaded_objects(self) -> None:
        """Move what the run has loaded into the collector's permanent generation, once the model, tokenizer, dataset
        and this trainer's own trees exist and before the first step.

        Nothing moves those objects out of the young generations otherwise, so every gen-2 collection walks the whole
        run on a step. The collector stays enabled: the closures, hooks and loader iterators a step does build are
        cyclic, and disabling it would trade a per-step scan for memory the long points need.
        """
        gc.freeze()

    def _settle_folded_bf16_loss(self) -> None:
        """Keep the folded bf16 loss only for a step that leaves the loss alone after the head's own. It returns the
        gradient the kernel wrote, with the batch's scale already in it, so HF's division by the accumulation steps
        (on a loss it did not normalize by ``num_items_in_batch``) or the factor ``Trainer.compute_loss`` multiplies
        by after the head would have printed a scale the plane cannot carry. Those runs score over the stock fp32
        plane instead.
        """
        # Both flags come from the base trainer's init, and both are read as unset when it did not run (a construction
        # that stubs it) or when HF's own version does not have them: unset means the step's scaling is unknown, and an
        # unknown scaling keeps the stock plane rather than printing a second one.
        if (
            getattr(self, "loss_is_scaled_for_ga", False) is False
            or not getattr(self, "model_accepts_loss_kwargs", False)
            or (
                _hf_loss_scale(
                    getattr(self, "args", None),
                    getattr(self, "accelerator", None),
                    self.get_tp_size() if hasattr(self, "get_tp_size") else None,
                )
                != 1
            )
        ):
            unpatch_loss_utils_bf16_loss()
            if is_global_main_process():
                logger.info(
                    "Scoring the loss over the stock fp32 logits plane: this step rescales the loss after the head's "
                    "(gradient accumulation on a loss HF divides, or the device factor HF multiplies by on the "
                    "averaged-token path), and the folded bf16 loss carries the batch's own scale into the gradient "
                    "it returns."
                )
        else:
            # The step's own scaling is the identity, so the folded loss can store the gradient it wrote instead of
            # multiplying it by the scalar HF's backward hands down: one pass over the logits plane per backward.
            declare_folded_bf16_loss_unit_upstream_scale()

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Under CP, the wrapper's loss on this rank's chunk. Metrics are recorded for the once-per-log flush, where
        TRL gathers and reads them per micro-batch."""
        self._warn_once_on_empty_labels(inputs)
        prediction_loss_only = inputs.pop("_prediction_loss_only", None)
        inputs["use_cache"] = False
        # Both selection keys leave the batch here, before any forward or loss sees them. A batch without them, and an
        # eval pass, keep every position.
        positions = inputs.pop(SUPERVISED_POSITIONS_KEY, None)
        targets = inputs.pop(SUPERVISED_TARGETS_KEY, None)
        training = bool(getattr(getattr(self, "model", None), "training", False))
        selection = (positions, targets) if positions is not None and training else None
        config = self.parallelism_config
        cp_shard = (self.cp_config.cp_rank, config.cp_size) if config.is_cp_mode else None
        if cp_shard is not None:
            self._pad_to_cp_multiple(inputs)
        # Set aside: HF pops the labels under a label smoother or a compute_loss_func.
        labels = inputs.get("labels")
        if cp_shard is not None:
            # No num_items_in_batch: per-token loss scaling is wrong under CP.
            loss, outputs = Trainer.compute_loss(self, model, inputs, return_outputs=True)
        else:
            self._add_trl_forward_inputs(inputs, prediction_loss_only)
            if selection is not None:
                # The forward projects these positions alone and the loss scores their targets, as a collator's
                # ``shift_labels`` would.
                inputs["logits_to_keep"], inputs["shift_labels"] = selection
            tree_plan = inputs.get(TREE_ATTENTION_KEY)
            with expert_load_token_weights(None if tree_plan is None else tree_plan["leaf_count"]):
                loss, outputs = Trainer.compute_loss(
                    self, model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch
                )
            loss = self._weigh_router_aux_loss(model, loss, outputs, num_items_in_batch)
        training = self.model.training
        _record_loss_metrics(
            self._loss_metrics["train" if training else "eval"],
            outputs,
            inputs,
            labels,
            cp_shard,
            training=training,
            selected_targets=None if selection is None else selection[1],
        )
        return (loss, outputs) if return_outputs else loss

    def _add_trl_forward_inputs(self, inputs, prediction_loss_only: bool | None) -> None:
        """The forward inputs ``SFTTrainer.compute_loss`` adds: router logits where TRL weighs the aux loss and, under
        Liger, the skip-logits verdict, token accuracy, DFT's token scaling and the supervised-only head."""
        if self.aux_loss_enabled:
            inputs["output_router_logits"] = True
        if self.args.use_liger_kernel:
            inputs["skip_logits"] = (
                self.model.training
                or self.args.prediction_loss_only
                or (
                    self.compute_metrics is None
                    and self.preprocess_logits_for_metrics is None
                    and prediction_loss_only is not False
                )
            )
            inputs["return_token_accuracy"] = True
            inputs["use_token_scaling"] = self.args.loss_type == "dft"
            # The fused loss projects the head on supervised positions alone; a collator's own ``shift_labels`` and
            # DFT's token scaling keep every row, as does a forward without the parameter.
            if (
                inputs["skip_logits"]
                and "labels" in inputs
                and "shift_labels" not in inputs
                and not inputs["use_token_scaling"]
                and self._forward_accepts_supervised_head
            ):
                inputs["supervised_head"] = True

    def _supervised_capacity_off_reason(self) -> str | None:
        """Why the training batches cannot carry a fixed count of supervised positions, which the forward projects
        alone; None where they can. The count is read off the dataset's labels, so the batches must be its first rows
        in order, scored as given, and the forward and loss must take positions and targets in place of every row."""
        config, args = self.parallelism_config, self.args
        model = _forward_owner(self._top_level_model())
        if config.is_cp_mode or config.is_pp_mode or getattr(args, "world_size", None) != 1:
            return "the batches are split across ranks or stages"
        if args.loss_type != "nll" or self.LOSS_READS_LOGITS:
            return f"the loss reads every position's logits (loss_type {args.loss_type})"
        if not _forward_slices_by_position(model):
            return f"{type(model).__name__}'s forward does not slice its hidden states by logits_to_keep"
        if not takes_shift_labels(model.loss_function):
            return "the model's loss is not the causal LM loss, which takes shift_labels"
        if args.train_sampling_strategy != "sequential" or args.max_steps <= 0:
            return "the batches are not the first rows in order for a set number of steps"
        if not isinstance(self.train_dataset, datasets.Dataset) or "labels" not in self.train_dataset.column_names:
            return "the dataset holds no baked labels"
        collator = self.data_collator
        if not isinstance(collator, TRLDataCollatorForLanguageModeling) or collator.padding_free:
            return f"{type(collator).__name__} masks, flattens or packs rows"
        return None

    def _install_supervised_capacity(self) -> None:
        """Wrap the collator so each batch carries its supervised positions at the largest count a row of the run holds,
        where the batches are known in advance: the head then runs one shape every step. Logs which head runs."""
        if getattr(self, "args", None) is None or getattr(self, "data_collator", None) is None:
            # A construction that stubs the base init, as the trainer's own tests do, has no run to size a head from.
            return
        reason = self._supervised_capacity_off_reason()
        if reason is not None:
            if is_global_main_process():
                logger.info(f"Supervised head off: {reason}")
            return
        rows = self.args.max_steps * self.args.gradient_accumulation_steps * self._train_batch_size
        labels = self.train_dataset.select(range(min(rows, len(self.train_dataset)))).select_columns(["labels"])
        capacity = resolve_supervised_capacity(row["labels"] for row in labels.with_format("numpy"))
        self.data_collator = SupervisedCapacityCollator(self.data_collator, capacity)
        if is_global_main_process():
            logger.info(f"Supervised head on: {capacity} positions per row, the most any row of the run trains")

    def _pad_to_cp_multiple(self, inputs) -> None:
        """Pad sequence columns in place to a multiple of ``cp_size``, with the tokenizer's pad id (never vocabulary
        token 0) on ``input_ids`` and the ignore index on ``labels``."""
        cp_size = self.parallelism_config.cp_size
        labels = inputs.get("labels")
        if labels is None or labels.shape[1] % cp_size == 0:
            return
        pad_len = cp_size - labels.shape[1] % cp_size
        pad_token_id = resolve_tokenizer(self.processing_class).pad_token_id
        if pad_token_id is None:
            raise ValueError(
                "Context parallelism pads every sequence to a multiple of "
                "context_parallel_size and needs the tokenizer's pad_token_id; the "
                "processing_class passed to the trainer has none. Set one (commonly the "
                "EOS token) rather than padding with vocabulary token 0."
            )
        fills = {"input_ids": pad_token_id, "labels": LABEL_IGNORE_INDEX, "attention_mask": 0, "position_ids": 0}
        for key, fill in fills.items():
            if key in inputs:
                inputs[key] = torch.nn.functional.pad(inputs[key], (0, pad_len), value=fill)

    def _weigh_router_aux_loss(self, model, loss, outputs, num_items_in_batch):
        """``coef x mean(aux)`` per optimizer step, ``coef x aux`` in an eval batch; HF's ``num_items_in_batch`` path
        would weigh the aux mean ``processes x accumulation`` times. The forward adds the term only when handed labels,
        which HF withholds under a label smoother or ``compute_loss_func``; it is then added here alone."""
        aux = outputs.get("aux_loss") if isinstance(outputs, dict) else None
        if aux is None or num_items_in_batch is None:
            return loss
        weighted = require_router_aux_loss_coef(base_transformers_model(model).config) * aux.to(loss.dtype)
        forward_added = weighted if self.label_smoother is None and self.compute_loss_func is None else 0.0
        target = weighted / self.current_gradient_accumulation_steps if model.training else weighted
        # The factor Trainer.compute_loss multiplies a loss by on the num_items_in_batch path: the same statement the
        # settle reads. It resolves to a number here, since args and the device graph are built before a loss is
        # computed, so the fallback only keeps the weighting finite.
        hf_loss_scale = _hf_loss_scale(self.args, self.accelerator, self.get_tp_size())
        if hf_loss_scale is None:
            hf_loss_scale = 1
        return loss - forward_added * hf_loss_scale + target

    def log(self, logs: dict[str, float], start_time: float | None = None):
        """Fold the deferred loss-metric sums into ``_metrics`` before the base trainer averages them."""
        self._drain_loss_metrics()
        super().log(logs, start_time)

    def _drain_loss_metrics(self):
        """COLLECTIVE outside PP. A window with no loss forward anywhere emits nothing rather than a 0.0 accuracy. PP
        records nothing here, so it skips the flush, as does a subclass with :attr:`RECORDS_LOSS_METRICS` off."""
        if self._pp_runner is not None or not self.RECORDS_LOSS_METRICS:
            return
        mode = "train" if self.model.training else "eval"
        world = self._loss_metrics[mode].flush()
        if not world:
            return
        # Every rank records its whole batch, which the ranks of a TP/ETP/CP group share.
        attended = int(world.pop("attended_tokens")) // self.parallelism_config.non_dp_replication_factor
        self._total_train_tokens += attended
        self._metrics[mode]["num_attended_tokens_seen"] = [self._total_train_tokens]
        for key, value in world.items():
            self._metrics[mode][key].append(value)

    @cached_property
    def _forward_accepts_skip_logits(self) -> bool:
        """Whether forward was patched with Liger ``lce_forward``; read at the first eval step, so both the class-level
        patch and TRL's instance-level re-application are visible."""
        model = self._top_level_model()
        try:
            return "skip_logits" in inspect.signature(model.forward).parameters
        except (TypeError, ValueError):
            return False

    @cached_property
    def _forward_accepts_supervised_head(self) -> bool:
        """Whether forward is Halo's ``lce_forward`` that gathers supervised rows on request; read at the first
        forward that asks, so both the class-level patch and TRL's instance-level re-application are visible."""
        model = _forward_owner(self._top_level_model())
        try:
            return "supervised_head" in inspect.signature(model.forward).parameters
        except (TypeError, ValueError):
            return False

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        """Route loss-only eval through Liger's fused CE rather than materialize full ``[B, S, vocab]`` fp32 logits;
        every other clause names a consumer that still needs real logits."""
        if (
            prediction_loss_only
            and not self.LOSS_READS_LOGITS
            and not self.parallelism_config.is_cp_mode
            and self.args.use_liger_kernel
            and "skip_logits" not in inputs
            and inputs.get("labels") is not None
            and self._forward_accepts_skip_logits
        ):
            inputs = {**inputs, "skip_logits": True}
        return super().prediction_step(model, inputs, prediction_loss_only, ignore_keys=ignore_keys)

    def training_step(self, model, inputs, num_items_in_batch=None):
        """Hold the FP8 linears in bf16 for the run's first steps: step 1 has no delayed amax history, so its FP8
        forward primes every scale from the tensor it reads."""
        # Read at forward time in Python, so the step a graph captures sees the flag it was left with.
        set_fp8_warmup(self.state.global_step < self.fp8_warmup_steps)
        return super().training_step(model, inputs, num_items_in_batch)
