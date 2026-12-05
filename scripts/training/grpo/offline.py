#!/usr/bin/env python
"""Distributed offline GRPO: group-relative policy optimization over pre-computed completions and rewards."""

from functools import partial

from datasets import DatasetDict

from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.data.chat_render import render_chat_template
from halo.data.conversation import chat_template_kwargs, reject_image_content, template_column_kwargs
from halo.data.pipeline.coordinated_map import coordinated_dataset_transform, resolve_map_num_proc
from halo.data.pipeline.prompt_completion import render_prompt_completions
from halo.data.pipeline.text_rows import prepare_generative_row
from halo.data.render_columns import render_column_checks_across_ranks
from halo.data.vlm_detection import reject_image_columns
from halo.entrypoints.data_setup import load_script_datasets, log_script_dataset_examples
from halo.entrypoints.model_setup import (
    apply_prompt_completion_window,
    default_padded_attn_implementation,
    load_export_processor,
    load_model_and_tokenizer,
    log_model_info,
)
from halo.entrypoints.script import (
    ScriptContext,
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    parse_script_args,
    run_trainer,
    with_distributed_teardown,
)
from halo.model_loading.parallel.frozen_models import load_frozen_reference_model
from halo.model_loading.parallel.peft_setup import configure_adapter_training, wraps_in_peft_model
from halo.runtime.collectives import barrier
from halo.trainers.construction.training_args_overrides import uses_evaluation
from halo.trainers.grpo.offline.liger_default import apply_offline_grpo_liger_default
from halo.trainers.grpo.offline.offline_rules import reject_unsupported_reference_input
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.grpo.offline.unpadded_rows import unpadded_attn_default


def render_offline_grpo_row(row, tokenizer, tools_field: str | None, reasoning_effort_field: str | None):
    reject_image_content(row["prompt"], "offline GRPO field 'prompt'")
    for completion in row["completions"]:
        reject_image_content(completion, "offline GRPO field 'completions'")
    template_kwargs = chat_template_kwargs(
        row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
    )
    row["prompt"], row["completions"] = render_prompt_completions(
        partial(render_chat_template, tokenizer, **template_kwargs),
        row["prompt"],
        [("completions", completion) for completion in row["completions"]],
    )
    return row


def render_offline_grpo_row_with_generation(
    row, tokenizer, tools_field, reasoning_effort_field, max_generation_length
):
    """The row's render, plus its eval-generation prompt taken from the row as stored: the generation prompt is built
    before the render replaces the conversation with the text of it."""
    generation = prepare_generative_row(
        row,
        tokenizer,
        max_length=max_generation_length,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )
    row = render_offline_grpo_row(row, tokenizer, tools_field, reasoning_effort_field)
    row["generation_input_ids"] = generation["input_ids"]
    row["generation_attention_mask"] = generation["attention_mask"]
    return row


def _render_offline_splits(
    dataset,
    tokenizer,
    template_knobs: dict[str, str | None],
    num_proc: int,
    generation_max_length: int | None = None,
    eval_split: str = "test",
):
    """Every split's chat render, ready to be published. With a generation length set, the eval split's rows carry
    the eval-generation prompt too, so that set costs no second pass over the split. The prepared copy is what a
    later launch reads, so this runs on the load rank alone and maps plainly: a coordinated call inside would hold
    its peers outside this join."""
    workers = num_proc if num_proc > 1 else None
    prepared = {}
    for name, split in dataset.items():
        generation = generation_max_length is not None and name == eval_split
        map_fn = (
            partial(
                render_offline_grpo_row_with_generation,
                tokenizer=tokenizer,
                max_generation_length=generation_max_length,
                **template_knobs,
            )
            if generation
            else partial(render_offline_grpo_row, tokenizer=tokenizer, **template_knobs)
        )
        rendered = split.map(map_fn, num_proc=workers, desc="Applying chat templates")
        if generation:
            prepared["generation"] = rendered.select_columns(
                ["generation_input_ids", "generation_attention_mask"]
            ).rename_columns({"generation_input_ids": "input_ids", "generation_attention_mask": "attention_mask"})
            rendered = rendered.remove_columns(["generation_input_ids", "generation_attention_mask"])
        prepared[name] = rendered
    return DatasetDict(prepared)


def _load_kl_reference(
    args,
    context: ScriptContext,
    offline_grpo_config: OfflineGRPOConfig,
    model_config: ModelArguments,
    *,
    policy,
    tokenizer,
    peft_config,
    attn_default: str | None,
):
    """The frozen KL reference the trainer cannot derive from ``policy``, or ``None``. Full fine-tuning sweeps raw
    run-start scores once; only native expert LoRA needs a live, unadapted base, loaded from the configured model, not
    a trained resume checkpoint."""
    if not OfflineGRPOTrainer.requires_ref_model(policy, offline_grpo_config, context.parallelism_config, peft_config):
        return None
    return load_frozen_reference_model(
        args,
        model_config,
        offline_grpo_config,
        tokenizer,
        model_config.model_name_or_path,
        is_vlm=False,
        reset_sinks=args.reset_sinks,
        attn_default=attn_default,
    )


def main():
    args, offline_grpo_config, model_config, dist_args = parse_script_args(
        OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments
    )

    context = init_training_script(
        args,
        offline_grpo_config,
        model_config,
        dist_args,
        script_prefix="offline-grpo",
        trainer_cls=OfflineGRPOTrainer,
    )
    parallelism_config = context.parallelism_config

    ds, dataset_presharded = load_script_datasets(
        args,
        parallelism_config,
        conversation_field="prompt",
    )
    with render_column_checks_across_ranks(str(args.dataset), sharded=dataset_presharded):
        reject_image_columns(ds, "Offline GRPO")
    # The trainer refuses the same splits at construction; checked here, before the model load.
    reject_unsupported_reference_input(
        ds["train"],
        ds["test"],
        active=OfflineGRPOTrainer.sweeps_run_start_reference(
            model_config.model_name_or_path,
            offline_grpo_config.kl_beta,
            parallelism_config,
            peft=wraps_in_peft_model(model_config),
        ),
        presharded=dataset_presharded,
    )

    # Padded batches: the CP collator right-pads full rows, the non-CP layout left-pads prompts.
    requested_attn = unpadded_attn_default(
        default_padded_attn_implementation(
            model_config, sinks_reset=args.reset_sinks, context_parallel=parallelism_config.is_cp_mode
        ),
        model_config,
        offline_grpo_config,
        parallelism_config,
    )
    apply_offline_grpo_liger_default(offline_grpo_config, model_config, parallelism_config)
    model, tokenizer = load_model_and_tokenizer(
        context, offline_grpo_config, model_config, args, attn_default=requested_attn
    )

    # Both budgets are truncation caps here, and either may be null ("no cap"), so the tokenizer is
    # pinned only when they jointly bound the sequence.
    tokenizer, _ = apply_prompt_completion_window(
        args,
        model,
        tokenizer,
        max_prompt_length=offline_grpo_config.max_prompt_length,
        max_completion_length=offline_grpo_config.max_completion_length,
    )

    peft_config = configure_adapter_training(args, model, model_config, "CAUSAL_LM")

    ref_model = _load_kl_reference(
        args,
        context,
        offline_grpo_config,
        model_config,
        policy=model,
        tokenizer=tokenizer,
        peft_config=peft_config,
        attn_default=requested_attn,
    )

    log_model_info(model, tokenizer)

    map_kwargs = {"num_proc": resolve_map_num_proc(offline_grpo_config.dataset_num_proc)}
    # Only when the callback will consume it, and only when the run evaluates at all: the callback hangs off
    # on_evaluate, so a no-eval run would prepare the whole test split for a pass it never fires.
    generation_max_length = (
        offline_grpo_config.max_prompt_length
        if args.generate_eval_examples and uses_evaluation(offline_grpo_config)
        else None
    )

    # Published once, render and generation prompt together: every later launch reads both back instead of
    # re-rendering 8192 rows, and the eval split is rendered in the same pass that prepares its prompts.
    ds_processed = coordinated_dataset_transform(
        ds,
        partial(
            _render_offline_splits,
            ds,
            tokenizer=tokenizer,
            template_knobs=template_column_kwargs(args),
            num_proc=map_kwargs["num_proc"],
            generation_max_length=generation_max_length,
        ),
        "offline GRPO chat render",
        cache_key_extras={
            "tokenizer": tokenizer,
            "generation_max_length": generation_max_length,
            **template_column_kwargs(args),
        },
    )
    if not isinstance(ds_processed, DatasetDict):
        raise TypeError(f"offline GRPO chat render published {type(ds_processed).__name__}, not a DatasetDict.")

    # The pass prepared it: the callback reads a tokenized prompt, and no second map runs over the test split.
    generate_dataset = ds_processed.pop("generation", None)

    train_dataset = ds_processed["train"]
    eval_dataset = ds_processed["test"]

    log_script_dataset_examples(
        {"train": train_dataset, "test": eval_dataset, "generate": generate_dataset},
        tokenizer,
        args,
        offline_grpo_config,
    )

    # Imported here, not at module scope: the callback's module pulls a tracking client, a pandas table and the
    # Ulysses model, and a run that never generates imports none of it before its first log line.
    from halo.callbacks.generate_examples import GenerateExamplesCallback  # noqa: PLC0415 — deferred

    callbacks = configure_balancing_and_build_callbacks(
        args,
        offline_grpo_config,
        model,
        context,
        generate_callback=GenerateExamplesCallback.from_config(args, offline_grpo_config, generate_dataset, tokenizer),
    )

    barrier()

    export_processor = load_export_processor(model_config, args, tokenizer)
    trainer = OfflineGRPOTrainer(
        model=model,
        args=offline_grpo_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        ref_model=ref_model,
        callbacks=callbacks,
        resume_checkpoint=context.resume_checkpoint,
        **distributed_trainer_kwargs(args, parallelism_config, dataset_presharded=dataset_presharded),
    )
    trainer.export_processing_class = export_processor
    run_trainer(trainer, context, method_name="Offline GRPO")


if __name__ == "__main__":
    with_distributed_teardown(main)()
