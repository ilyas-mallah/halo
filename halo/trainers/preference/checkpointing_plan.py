"""``gradient_checkpointing_plan: auto`` for SMPO's flat forward: the token bound the planner prices its kept layers at,
and the plan callback added once the trainer has resolved ``padding_free``."""

import copy
import logging

from halo.callbacks.gradient_checkpointing_plan import build_gradient_checkpointing_plan_callback
from halo.env import env_flag
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Turns the plan on for a run that leaves ``gradient_checkpointing_plan`` unset; an explicit setting wins.
CHECKPOINT_PLAN_ENV = "HALO_SMPO_CHECKPOINT_PLAN"


def smpo_plan_enabled(configured: str | None) -> bool:
    """An explicit ``auto`` or ``off`` as written; unset follows the env flag, off by default."""
    return env_flag(CHECKPOINT_PLAN_ENV) if configured is None else configured == "auto"


def flat_token_bound(trainer) -> int:
    """The most tokens one micro-batch feeds the decoder: the chosen and rejected sequences of
    ``per_device_train_batch_size`` pairs, each at most ``max_length`` (``FORWARD_ROWS_PER_EXAMPLE`` sequences a pair),
    flattened without padding."""
    args = trainer.args
    return trainer.FORWARD_ROWS_PER_EXAMPLE * args.per_device_train_batch_size * args.max_length


def add_smpo_checkpointing_plan(trainer, script_args, config, model, context, *, gradient_checkpointing: bool) -> None:
    """COLLECTIVE: with the plan on, the callback priced at :func:`flat_token_bound`. Only the flat forward has that bound:
    the padded one feeds the decoder its padding, and ``padding_free`` is on only for a text run without CP or PP. The
    script builds its callback roster with the plan off, as ``padding_free`` resolves in the trainer's constructor.
    ``gradient_checkpointing`` is the config's setting read before the trainer was built, which an EP trainer clears in
    its constructor once it has enabled its own scoped checkpointing."""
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
        row_token_bound=flat_token_bound(trainer),
        multimodal_rows=False,
    )
    if plan is not None:
        trainer.add_callback(plan)
