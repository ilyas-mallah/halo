"""``gradient_checkpointing_plan: auto`` for SMPO's flat forward: the token bound the planner prices its kept layers at,
read from the tokenized pairs, and the plan callback added once the trainer has resolved ``padding_free``."""

import copy
import heapq
import logging

from datasets import Dataset

from halo.callbacks.gradient_checkpointing_plan import build_gradient_checkpointing_plan_callback
from halo.env import env_flag
from halo.runtime.consensus import rank_max, rank_min
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Turns the plan on for a run that leaves ``gradient_checkpointing_plan`` unset; an explicit setting wins.
CHECKPOINT_PLAN_ENV = "HALO_SMPO_CHECKPOINT_PLAN"

PROMPT_COLUMN, CHOSEN_COLUMN, REJECTED_COLUMN = "prompt_input_ids", "chosen_input_ids", "rejected_input_ids"
SCAN_BATCH = 4096


def smpo_plan_enabled(configured: str | None) -> bool:
    """An explicit ``auto`` or ``off`` as written; unset follows the env flag, off by default."""
    return env_flag(CHECKPOINT_PLAN_ENV) if configured is None else configured == "auto"


def flat_token_bound(trainer) -> int:
    """The worst case a micro-batch feeds the decoder: the chosen and rejected sequences of
    ``per_device_train_batch_size`` pairs, each at most ``max_length`` (``FORWARD_ROWS_PER_EXAMPLE`` sequences a pair),
    flattened without padding."""
    args = trainer.args
    return trainer.FORWARD_ROWS_PER_EXAMPLE * args.per_device_train_batch_size * args.max_length


def largest_pairs_tokens(dataset, pairs: int) -> int | None:
    """The flat tokens of the ``pairs`` largest pairs of the tokenized split, a pair being its prompt twice (once with
    the chosen, once with the rejected completion) plus both completions; one pass over the length columns. ``None``
    for a split that is not a map-style dataset with the tokenized columns, or is empty."""
    columns = [PROMPT_COLUMN, CHOSEN_COLUMN, REJECTED_COLUMN]
    if not isinstance(dataset, Dataset) or len(dataset) == 0 or not set(columns) <= set(dataset.column_names):
        return None
    largest: list[int] = []
    for chunk in dataset.select_columns(columns).iter(batch_size=SCAN_BATCH):
        tokens = (
            2 * len(prompt) + len(chosen) + len(rejected)
            for prompt, chosen, rejected in zip(chunk[PROMPT_COLUMN], chunk[CHOSEN_COLUMN], chunk[REJECTED_COLUMN])
        )
        largest = heapq.nlargest(pairs, [*largest, *tokens])
    return sum(largest)


def smpo_row_token_bound(trainer) -> int:
    """COLLECTIVE: the most flat tokens any micro-batch of any rank can hold, every rank's agreed value. A micro-batch
    is ``per_device_train_batch_size`` distinct pairs of the rank's split, so it holds at most the tokens of that
    split's largest pairs; the worst case of :func:`flat_token_bound` caps it, and stands when a rank cannot read."""
    worst = flat_token_bound(trainer)
    largest = largest_pairs_tokens(trainer.train_dataset, trainer.args.per_device_train_batch_size)
    if not rank_min([int(largest is not None)])[0]:
        if is_global_main_process():
            logger.info(f"The SMPO checkpointing plan keeps the worst-case bound of {worst} tokens: a split is unread")
        return worst
    # The plan's token guard checks this bound: a micro-batch built from this data cannot pass it, only foreign rows.
    bound = min(rank_max([largest])[0], worst)
    if is_global_main_process():
        logger.info(f"The SMPO checkpointing plan prices {bound} tokens a micro-batch, from its largest pairs.")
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
        row_token_bound=smpo_row_token_bound(trainer),
        multimodal_rows=False,
    )
    if plan is not None:
        trainer.add_callback(plan)
