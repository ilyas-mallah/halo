"""``gradient_checkpointing_plan: auto`` for SMPO's flat forward: the token bound the planner prices its kept layers at,
read from the tokenized pairs, and the plan callback added once the trainer has resolved ``padding_free``."""

import copy
import heapq
import itertools
import logging
from collections.abc import Iterator

from datasets import Dataset
from torch.utils.data import SequentialSampler

from halo.callbacks.gradient_checkpointing_plan import build_gradient_checkpointing_plan_callback
from halo.env import env_flag
from halo.runtime.consensus import rank_max, rank_min
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# "0" turns the plan off for a run that leaves ``gradient_checkpointing_plan`` unset; an explicit setting wins.
CHECKPOINT_PLAN_ENV = "HALO_SMPO_CHECKPOINT_PLAN"

PROMPT_COLUMN, CHOSEN_COLUMN, REJECTED_COLUMN = "prompt_input_ids", "chosen_input_ids", "rejected_input_ids"
SCAN_BATCH = 4096


def smpo_plan_enabled(configured: str | None) -> bool:
    """An explicit ``auto`` or ``off`` as written; unset follows the env flag, on by default."""
    return env_flag(CHECKPOINT_PLAN_ENV, True) if configured is None else configured == "auto"


def flat_token_bound(trainer) -> int:
    """The worst case a micro-batch feeds the decoder: the chosen and rejected sequences of
    ``per_device_train_batch_size`` pairs, each at most ``max_length`` (``FORWARD_ROWS_PER_EXAMPLE`` sequences a pair),
    flattened without padding."""
    args = trainer.args
    return trainer.FORWARD_ROWS_PER_EXAMPLE * args.per_device_train_batch_size * args.max_length


def _readable(dataset) -> bool:
    """A non-empty map-style dataset with the tokenized columns."""
    columns = {PROMPT_COLUMN, CHOSEN_COLUMN, REJECTED_COLUMN}
    return isinstance(dataset, Dataset) and len(dataset) > 0 and columns <= set(dataset.column_names)


def _pair_tokens(dataset: Dataset) -> Iterator[int]:
    """The flat tokens of each pair in dataset order, a pair being its prompt twice (once with the chosen, once with
    the rejected completion) plus both completions; one pass over the length columns in chunks."""
    columns = [PROMPT_COLUMN, CHOSEN_COLUMN, REJECTED_COLUMN]
    for chunk in dataset.select_columns(columns).iter(batch_size=SCAN_BATCH):
        for prompt, chosen, rejected in zip(
            chunk[PROMPT_COLUMN], chunk[CHOSEN_COLUMN], chunk[REJECTED_COLUMN], strict=False
        ):
            yield 2 * len(prompt) + len(chosen) + len(rejected)


def largest_pairs_tokens(dataset, pairs: int) -> int | None:
    """The flat tokens of the ``pairs`` largest pairs of the tokenized split; ``None`` for a split that is not a
    readable map-style dataset (see :func:`_readable`)."""
    return sum(heapq.nlargest(pairs, _pair_tokens(dataset))) if _readable(dataset) else None


def replayed_batch_tokens(trainer, *, resumed: bool) -> int:
    """The most flat tokens one micro-batch of this rank's training epoch holds, replayed from the batches the sampler
    builds. Only a plain sequential sampler is a pure function of the dataset: its batches are consecutive runs of
    ``per_device_train_batch_size`` pairs, the same in every epoch, and a shorter split (the rank equalizer's cut) only
    drops the tail. Raises ``ValueError`` naming the reason for any run whose batches are not known exactly."""
    args, size = trainer.args, trainer.args.per_device_train_batch_size
    refusals = {
        "the run resumes from a checkpoint": resumed,
        "gradient_accumulation_steps is above 1": args.gradient_accumulation_steps != 1,
        "the batch size is not per_device_train_batch_size": trainer._train_batch_size != size,
        "the loader's workers do not keep the order": args.dataloader_num_workers > 0 and not args.dataloader_in_order,
        "accelerate deals the batches of an unsharded dataset across ranks": (
            trainer.parallelism_config.data_parallel_size > 1 and not trainer._dataset_presharded
        ),
        "the split has no readable pair lengths": not _readable(trainer.train_dataset),
    }
    if reasons := [reason for reason, refused in refusals.items() if refused]:
        raise ValueError(reasons[0])
    sampler = trainer._get_train_sampler()
    if type(sampler) is not SequentialSampler:
        raise ValueError(f"the sampler is {type(sampler).__name__}, not a sequential one")
    return max(sum(batch) for batch in itertools.batched(_pair_tokens(trainer.train_dataset), size))


def smpo_row_token_bound(trainer, *, resumed: bool) -> int:
    """COLLECTIVE: the most flat tokens any micro-batch of any rank can hold, every rank's agreed value. A micro-batch
    is ``per_device_train_batch_size`` distinct pairs of the rank's split, so it holds at most the tokens of that
    split's largest pairs; the worst case of :func:`flat_token_bound` caps it, and stands when a rank cannot read.
    Below that, :func:`replayed_batch_tokens` prices the exact batches of a sequential sampler; when any rank cannot
    replay its own, every rank keeps the largest pairs' bound."""
    worst = flat_token_bound(trainer)
    largest = largest_pairs_tokens(trainer.train_dataset, trainer.args.per_device_train_batch_size)
    if not rank_min([int(largest is not None)])[0]:
        if is_global_main_process():
            logger.info(f"The SMPO checkpointing plan keeps the worst-case bound of {worst} tokens: a split is unread")
        return worst
    bound, why = min(rank_max([largest])[0], worst), ""
    try:
        replayed = replayed_batch_tokens(trainer, resumed=resumed)
    except Exception as error:  # a replay must never stop a run: the largest pairs' bound is always safe
        replayed, why = None, str(error) or type(error).__name__
    if not rank_min([int(replayed is not None)])[0]:
        if is_global_main_process():
            logger.info(
                f"The SMPO checkpointing plan prices {bound} tokens a micro-batch, from its largest pairs: "
                f"{why or 'another rank cannot replay its batches'}."
            )
        return bound
    bound = min(rank_max([replayed])[0], bound)
    if is_global_main_process():
        logger.info(f"The SMPO checkpointing plan prices {bound} tokens a micro-batch: its largest exact batch.")
    return bound


def add_smpo_checkpointing_plan(trainer, script_args, config, model, context, *, gradient_checkpointing: bool) -> None:
    """COLLECTIVE: with the plan on, the callback priced at :func:`smpo_row_token_bound`. Only the flat forward has
    that bound: the padded one feeds the decoder its padding, and ``padding_free`` is on only for a text run without CP
    or PP. The script builds its callback roster with the plan off, as ``padding_free`` resolves in the trainer's
    constructor. ``gradient_checkpointing`` is the config's setting read before the trainer was built, which an EP
    trainer clears in its constructor once it has enabled its own scoped checkpointing."""
    if not smpo_plan_enabled(script_args.gradient_checkpointing_plan):
        return
    if not trainer.args.padding_free:
        if is_global_main_process():
            logger.info("SMPO gets no checkpointing plan: the padded forward sets no bound on a micro-batch's tokens.")
        return
    plan_config = copy.copy(config)
    plan_config.gradient_checkpointing = gradient_checkpointing
    plan = build_gradient_checkpointing_plan_callback(
        plan_config,
        model,
        context.parallelism_config,
        context.trainer_cls,
        row_token_bound=smpo_row_token_bound(trainer, resumed=context.resume_checkpoint is not None),
        multimodal_rows=False,
    )
    if plan is not None:
        trainer.add_callback(plan)
