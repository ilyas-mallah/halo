"""``HALO_SMPO_CHECKPOINT_PLAN=1``: the gradient-checkpointing plan on SMPO's padding-free forward, its one measured step
priced at the most flat tokens a micro-batch of the epoch holds, read from the tokenized pairs before the first step."""

import copy
import itertools
import logging

from datasets import Dataset
from torch.utils.data import SequentialSampler

from halo.callbacks.gradient_checkpointing_plan import build_gradient_checkpointing_plan_callback
from halo.env import env_flag
from halo.runtime.consensus import rank_max, rank_min
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

CHECKPOINT_PLAN_ENV = "HALO_SMPO_CHECKPOINT_PLAN"
PAIR_COLUMNS = ("prompt_input_ids", "chosen_input_ids", "rejected_input_ids")


def epoch_batch_tokens(trainer, *, resumed: bool) -> int | None:
    """The flat tokens of the largest micro-batch this rank trains: a pair flattens to its prompt twice plus both
    replies, and a sequential sampler batches consecutive pairs, the same runs every epoch. ``None`` when the batches
    are not known from the split alone (another sampler, accumulation, a resume, accelerate dealing an unsharded split)."""
    args, dataset, size = trainer.args, trainer.train_dataset, trainer.args.per_device_train_batch_size
    known = (
        not resumed
        and args.gradient_accumulation_steps == 1
        and trainer._train_batch_size == size
        and (trainer._dataset_presharded or trainer.parallelism_config.data_parallel_size == 1)
        and isinstance(dataset, Dataset)
        and len(dataset) > 0
        and set(PAIR_COLUMNS) <= set(dataset.column_names)
        and type(trainer._get_train_sampler()) is SequentialSampler
    )
    if not known:
        return None
    prompts, chosen, rejected = (dataset[column] for column in PAIR_COLUMNS)
    pairs = (2 * len(p) + len(c) + len(r) for p, c, r in zip(prompts, chosen, rejected, strict=True))
    return max(sum(batch) for batch in itertools.batched(pairs, size))


def add_smpo_checkpointing_plan(trainer, config, model, context, *, gradient_checkpointing: bool) -> None:
    """COLLECTIVE: with the switch on and the padding-free forward (whose tokens a micro-batch's pairs fix), the plan
    callback priced at the world's largest micro-batch. ``gradient_checkpointing`` is the config's value from before
    the trainer, which an EP trainer clears once it has enabled its own scoped checkpointing."""
    if not env_flag(CHECKPOINT_PLAN_ENV) or not trainer.args.padding_free:
        return
    local = epoch_batch_tokens(trainer, resumed=context.resume_checkpoint is not None)
    if not rank_min([int(local is not None)])[0]:
        if is_global_main_process():
            logger.info("SMPO keeps full checkpointing: a rank cannot read its largest micro-batch from its split.")
        return
    bound = rank_max([local])[0]
    plan_config = copy.copy(config)
    plan_config.gradient_checkpointing = gradient_checkpointing
    trainer.add_callback(
        build_gradient_checkpointing_plan_callback(
            plan_config,
            model,
            context.parallelism_config,
            context.trainer_cls,
            packed_rows=False,
            multimodal_rows=False,
            token_bound=bound,
        )
    )
    if is_global_main_process():
        logger.info(f"The SMPO checkpointing plan prices its measured step at {bound} flat tokens a micro-batch.")
