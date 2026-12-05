"""Offline GRPO's dataset rows: each stored ``(prompt, completions, rewards)`` group becomes one tokenized training
row per completion, carrying its group-relative advantage."""

import logging
from typing import Any

from datasets import DatasetDict

from halo.data.pipeline.coordinated_map import (
    coordinated_dataset_transform,
    resolve_map_num_proc,
    staged_map,
)
from halo.data.pipeline.prompt_completion import tokenize_prompt_completions
from halo.data.turn_markers import resolve_eos_token_ids
from halo.model_loading.tokenizer_setup import resolve_tokenizer
from halo.runtime.ranks import is_global_main_process
from halo.trainers.grpo.objective.advantages import compute_group_advantages

logger = logging.getLogger(__name__)

# How the two staged splits are named in a log line, keyed by their name in the prepared copy.
_SPLIT_NAMES = {"train": "training", "eval": "evaluation"}


def tokenize_offline_grpo_rows(
    batch: dict[str, list],
    indices: list[int],
    *,
    processing_class: Any,
    max_prompt_length: int | None,
    max_completion_length: int | None,
    advantage_method: str,
    best_completion_emphasis: float | str,
    eos_token_ids: frozenset[int] = frozenset(),
    drop_degenerate_groups: bool = False,
) -> dict[str, list]:
    tokenizer = resolve_tokenizer(processing_class)
    columns = {
        name: [] for name in ("prompt_input_ids", "completion_input_ids", "group_id", "group_size", "advantage")
    }
    for prompt, completions_list, rewards_list, idx in zip(
        batch["prompt"], batch["completions"], batch["rewards"], indices, strict=True
    ):
        if len(completions_list) != len(rewards_list):
            raise ValueError(
                f"Offline GRPO row {idx}: {len(completions_list)} completions but "
                f"{len(rewards_list)} rewards — each completion needs exactly one reward "
                f"(silent zip truncation would train on mispaired advantages and record a "
                f"wrong group_size)."
            )
        # Dropped at tokenization rather than in the loss, which also skips those rows' forwards and holds
        # across every mode, PP's metadata denominators included.
        if drop_degenerate_groups and (len(rewards_list) < 2 or max(rewards_list) == min(rewards_list)):
            continue
        advantages_list = compute_group_advantages(rewards_list, advantage_method, best_completion_emphasis)

        prompt_ids, completion_ids_list = tokenize_prompt_completions(
            prompt,
            completions_list,
            tokenizer,
            max_prompt_length=max_prompt_length,
            max_completion_length=max_completion_length,
            truncation_mode="keep_end",
            joint_boundary=False,
            eos_token_ids=eos_token_ids,
        )
        # Raised here, inside the coordinated map, so every rank aborts: the collator is the one
        # rank that drew the row, and a raise there strands its peers in the next collective.
        if completions_list and not prompt_ids:
            raise ValueError(
                f"Offline GRPO row {idx}: the prompt tokenizes to no tokens, so its completions "
                f"would train against no context. Fix or drop the row."
            )
        for completion_ids, advantage in zip(completion_ids_list, advantages_list, strict=True):
            columns["prompt_input_ids"].append(prompt_ids)
            columns["completion_input_ids"].append(completion_ids)
            columns["group_id"].append(idx)
            columns["group_size"].append(len(completions_list))
            columns["advantage"].append(advantage)
    return columns


def tokenize_offline_splits(train_dataset, eval_dataset, args, processing_class, model_config, generation_config):
    """COLLECTIVE: the row's tokenized splits, tokenized once and published, so a later launch of the same data and the
    same tokenizer reads them back instead of expanding 8192 groups again."""
    num_proc = resolve_map_num_proc(args.dataset_num_proc)
    # In fn_kwargs, not closed over: the map fn must stay picklable, and the cache key fingerprints fn_kwargs.
    tokenize_kwargs = {
        "processing_class": processing_class,
        "max_prompt_length": args.max_prompt_length,
        "max_completion_length": args.max_completion_length,
        "advantage_method": args.advantage_method,
        "best_completion_emphasis": args.best_completion_emphasis,
        "eos_token_ids": resolve_eos_token_ids(resolve_tokenizer(processing_class), model_config, generation_config),
        "drop_degenerate_groups": args.drop_degenerate_groups,
    }
    splits = {"train": train_dataset}
    if eval_dataset is not None:
        splits["eval"] = eval_dataset
    num_groups_in = {name: len(split) for name, split in splits.items()}

    def tokenize_every_split():
        return DatasetDict(
            {
                name: _tokenize_split(split, name, num_proc=num_proc, tokenize_kwargs=tokenize_kwargs)
                for name, split in splits.items()
            }
        )

    prepared = coordinated_dataset_transform(
        DatasetDict(splits),
        tokenize_every_split,
        "offline GRPO tokenization",
        cache_key_extras=tokenize_kwargs,
        functions=(tokenize_offline_grpo_rows, _tokenize_split),
    )
    if not isinstance(prepared, DatasetDict):
        raise TypeError(f"offline GRPO tokenization published {type(prepared).__name__}, not a DatasetDict.")
    # Checked on the prepared copy, not only on the run that wrote it: a launch that reads it back must refuse an
    # all-degenerate dataset the same way.
    for name, split in prepared.items():
        verify_degenerate_drop(
            args, split, num_groups_in[name] if args.drop_degenerate_groups else 0, _SPLIT_NAMES[name]
        )
    return prepared["train"], prepared.get("eval")


def _tokenize_split(dataset, name: str, *, num_proc: int, tokenize_kwargs: dict):
    """One split's expansion, mapped plainly (:func:`staged_map`): the prepared copy is published, so this runs on the load rank alone."""
    return staged_map(
        dataset,
        tokenize_offline_grpo_rows,
        num_proc=num_proc if num_proc > 1 else None,
        remove_columns=dataset.column_names,
        desc=f"Tokenizing and expanding the {_SPLIT_NAMES[name]} dataset",
        batched=True,
        batch_size=32,
        with_indices=True,
        fn_kwargs=tokenize_kwargs,
    )


def verify_degenerate_drop(args, dataset, num_groups_in: int, what: str) -> None:
    """Refuse an all-degenerate dataset, which would otherwise surface steps later as an opaque dataloader error and
    reads the same as a mis-scored dataset."""
    if not args.drop_degenerate_groups:
        return
    num_groups_kept = len(set(dataset["group_id"])) if len(dataset) else 0
    if is_global_main_process():
        logger.info(
            f"drop_degenerate_groups: kept {num_groups_kept}/{num_groups_in} {what} groups "
            f"(dropped groups scored all-alike or held < 2 completions)"
        )
    if num_groups_kept == 0:
        raise ValueError(
            f"drop_degenerate_groups removed every {what} group: all groups scored all-alike "
            f"rewards or held fewer than two completions. Such data carries no group-relative "
            f"signal — fix the rewards (or disable drop_degenerate_groups to train on "
            f"zero-advantage rows anyway)."
        )
