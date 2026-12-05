"""``gradient_checkpointing_plan: auto`` for offline GRPO: the token bound the planner prices its kept layers at, read from
the tokenized rows, and the plan callback added once the trainer has tokenized them."""

import copy
import heapq
import logging
import math
from dataclasses import dataclass

from halo.callbacks.gradient_checkpointing_plan import build_gradient_checkpointing_plan_callback
from halo.runtime.consensus import rank_max, rank_min
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

PROMPT_COLUMN, COMPLETION_COLUMN = "prompt_input_ids", "completion_input_ids"
SCAN_BATCH = 4096


@dataclass(frozen=True)
class LongestRows:
    """The longest tokenized prompt and completion of a split (an empty completion trains as one pad token)."""

    prompt: int
    completion: int


def longest_rows(dataset) -> LongestRows | None:
    """``None`` for an empty split or one without the tokenized columns."""
    if dataset is None or len(dataset) == 0 or not {PROMPT_COLUMN, COMPLETION_COLUMN} <= set(dataset.column_names):
        return None
    prompt = completion = 0
    for chunk in dataset.select_columns([PROMPT_COLUMN, COMPLETION_COLUMN]).iter(batch_size=SCAN_BATCH):
        prompt = max(prompt, max(len(row) for row in chunk[PROMPT_COLUMN]))
        completion = max(completion, max(max(len(row), 1) for row in chunk[COMPLETION_COLUMN]))
    return LongestRows(prompt, completion)


def padded_batch_bound(rows_per_batch: int, longest: LongestRows) -> int:
    """The most tokens one micro-batch feeds the decoder: its rows pad to the batch's widest prompt and completion, never
    wider than the split's, and the unpadded step feeds fewer (the real tokens of the same rows)."""
    return rows_per_batch * (longest.prompt + longest.completion)


def largest_real_row_lengths(dataset, count: int) -> list[int]:
    """The ``count`` largest real lengths of a tokenized split, a row's prompt plus its completion without padding (an
    empty completion trains as one pad token), largest first. Every row is at least 2 long: a prompt is never empty."""
    largest: list[int] = []
    for chunk in dataset.select_columns([PROMPT_COLUMN, COMPLETION_COLUMN]).iter(batch_size=SCAN_BATCH):
        lengths = (
            len(p) + max(len(c), 1) for p, c in zip(chunk[PROMPT_COLUMN], chunk[COMPLETION_COLUMN], strict=True)
        )
        largest = heapq.nlargest(count, [*largest, *lengths])
    return largest


def real_batch_bound(rows_per_batch: int, row_lengths: list[int], unpadded_share: float) -> int | None:
    """The most tokens one micro-batch feeds layer 0 when the run takes the unpadded step, or ``None`` when no batch
    does. A batch whose pads reach ``unpadded_share`` of its tokens feeds its real tokens, at most the sum of the
    ``rows_per_batch`` largest real row lengths (``row_lengths``, largest first); any other batch stays padded and feeds
    ``P`` tokens of which more than ``1 - unpadded_share`` are real, so ``P`` stays below that sum over ``1 - share``."""
    if unpadded_share >= 1.0 or not row_lengths:
        return None
    return math.ceil(sum(row_lengths[:rows_per_batch]) / (1.0 - max(unpadded_share, 0.0)))


def row_token_bound_refusal(args, parallelism_config, longest: LongestRows | None) -> str | None:
    """Why this run's micro-batch has no known token bound, or ``None``."""
    if parallelism_config.is_cp_mode or parallelism_config.is_pp_mode:
        return "context and pipeline parallelism feed the decoder a different row shape than the padded batch"
    if args.per_device_train_batch_size < 1:
        return "per_device_train_batch_size is below 1"
    if longest is None:
        return "the tokenized training rows could not be read"
    return None


def offline_row_token_bound(
    args, parallelism_config, train_dataset, *, unpadded_share: float | None = None
) -> int | None:
    """COLLECTIVE: the bound every rank agrees on, or ``None`` on every rank when any rank has none, which keeps the
    configured checkpointing. A rank whose run takes the unpadded step (``unpadded_share``, the padded share a batch
    must reach to take it) bounds its micro-batches by the smaller of the padded bound and :func:`real_batch_bound`; the
    world takes the largest, so one rank on the padded step keeps the padded bound for all."""
    longest = longest_rows(train_dataset)
    reason = row_token_bound_refusal(args, parallelism_config, longest)
    known = rank_min([int(reason is None)])[0]
    if not known:
        if is_global_main_process():
            logger.info(f"Offline GRPO gets no checkpointing plan: {reason or 'another rank has no token bound'}.")
        return None
    rows_per_batch = args.per_device_train_batch_size
    padded = padded_batch_bound(rows_per_batch, longest)
    real = None
    if unpadded_share is not None:
        real = real_batch_bound(
            rows_per_batch, largest_real_row_lengths(train_dataset, rows_per_batch), unpadded_share
        )
    bound = rank_max([padded if real is None else min(padded, real)])[0]
    if is_global_main_process():
        logger.info(
            f"Offline GRPO checkpointing plan bound: {bound} tokens a micro-batch (padded bound {padded}, real token "
            f"bound {real if real is not None else 'none, no unpadded step'}, world maximum of the rank bounds)."
        )
    return bound


def add_checkpointing_plan(trainer, script_args, config, model, context, *, gradient_checkpointing: bool) -> None:
    """COLLECTIVE: with ``gradient_checkpointing_plan: auto``, the plan callback priced at the bound of the rows the trainer
    tokenized. The script's callback roster is built with the plan off, as the bound exists only after tokenization.
    ``gradient_checkpointing`` is the config's setting read before the trainer was built: an EP trainer clears the flag
    in its constructor once it has enabled its own scoped checkpointing, which the plan then relaxes layer by layer."""
    if script_args.gradient_checkpointing_plan != "auto":
        return
    plan_config = copy.copy(config)
    plan_config.gradient_checkpointing = gradient_checkpointing
    bound = offline_row_token_bound(
        config, context.parallelism_config, trainer.train_dataset, unpadded_share=trainer.unpadded_step_share()
    )
    plan = build_gradient_checkpointing_plan_callback(
        plan_config,
        model,
        context.parallelism_config,
        context.trainer_cls,
        row_token_bound=bound,
        multimodal_rows=False,
    )
    if plan is not None:
        trainer.add_callback(plan)
