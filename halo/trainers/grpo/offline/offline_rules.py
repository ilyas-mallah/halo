"""Offline GRPO's construction refusals, run before the trainer loads its model or tokenizes its data."""

from collections.abc import Mapping

from datasets import Dataset

from halo.data.collators.offline_grpo import REF_PER_TOKEN_LOGPS_COLUMN
from halo.env import env_flag, env_str
from halo.model_loading.tokenizer_setup import resolve_tokenizer
from halo.models.attention.selection import effective_attn_implementation
from halo.models.introspection.config_access import text_config
from halo.models.introspection.context_window import is_bounded_length
from halo.models.moe.family_specs import attention_reads_row_positions
from halo.runtime.consensus import reject_across_ranks
from halo.trainers.construction.training_args_overrides import uses_evaluation
from halo.trainers.grpo.offline.reference import ReferenceMode
from halo.trainers.grpo.rounds.packed_rules import reject_unpackable_model
from halo.trainers.parallelism.pipeline_rules import reject_pp_compute_metrics, reject_pp_peft

# "auto" packs where the rules below admit it, "0" keeps the padded or per-row forward (logged), "1" refuses to start
# where the rules do not admit it. Read on every rank, and the trainer refuses a run whose ranks resolve it apart.
PACK_ROWS_ENV = "HALO_OFFLINE_GRPO_PACK_ROWS"
PACK_ROWS_MODES = ("auto", "0", "1")
# Off by default. On, a packed row keeps the column positions its padded row has (left pads counted in), so its bf16
# RoPE tables are the padded forward's own: the step-1 loss of the two forwards then differs by less.
PACK_COLUMN_POSITIONS_ENV = "HALO_OFFLINE_GRPO_PACK_COLUMN_POSITIONS"

# Attention that reads a token's row index, and does so only through positions that restart at 0 in every packed
# row, so the packed forward scores a row as it does alone (Mistral 4's stepped query scale, checked against the
# per-row forward on CPU in tests/cpu/grpo/test_offline_grpo_fa4_pack.py).
_ROW_RESTARTING_MODEL_TYPES = frozenset({"mistral4"})
# Rope tables fixed by position alone: a packed row's restarted positions give the values the row has alone. A
# dynamic or longrope table is chosen by the sequence length, which the flattened row changes.
_POSITION_ONLY_ROPE_TYPES = (None, "default", "yarn", "linear", "llama3")


def resolve_pack_rows_mode() -> str:
    mode = env_str(PACK_ROWS_ENV, "auto").strip().lower() or "auto"
    if mode not in PACK_ROWS_MODES:
        raise ValueError(f"{PACK_ROWS_ENV}={mode!r} is not one of {list(PACK_ROWS_MODES)}.")
    return mode


def fa4_pack_refusal(args, parallelism_config, model) -> str | None:
    """Why this run keeps its padded or per-row forward, or ``None`` when training can merge a micro-batch's rows
    into one FA4 varlen call of the real tokens. Every refusal names its cause; none is silent (the trainer logs the
    verdict once, and :data:`PACK_ROWS_ENV` ``=1`` turns a refusal into an error)."""
    config = model.config
    attn = effective_attn_implementation(config)
    if attn != "flash_attention_4":
        return (
            f"attn_implementation resolved to {attn!r}, and only flash_attention_4 takes the packed varlen call here"
        )
    if args.per_device_train_batch_size <= 1:
        return "per_device_train_batch_size is 1, so a micro-batch holds no rows to merge"
    if not args.disable_dropout:
        return "disable_dropout is false, and a packed forward draws its dropout masks in another order"
    if parallelism_config.is_cp_mode or parallelism_config.is_pp_mode:
        return "context and pipeline parallelism score rows through their own layouts"
    if parallelism_config.requires_rdma:
        return "the EP group spans NVLink domains, whose dispatch ceiling a merged micro-batch could pass"
    text = text_config(config)
    rope_type = (getattr(text, "rope_parameters", None) or {}).get("rope_type")
    if rope_type not in _POSITION_ONLY_ROPE_TYPES:
        return f"rope_type {rope_type!r} is chosen by sequence length, which flattening the rows changes"
    if getattr(text, "model_type", None) in _ROW_RESTARTING_MODEL_TYPES:
        return None
    try:
        reject_unpackable_model(model, attn)
    except ValueError as error:
        return str(error)
    return None


def packs_fa4_rows(args, parallelism_config, model) -> bool:
    """Whether training scores each micro-batch's rows as one flattened FA4 varlen call (``fa4_pack_refusal`` is
    ``None``), unless :data:`PACK_ROWS_ENV` says otherwise. Local and deterministic, so every rank of a run agrees."""
    mode = resolve_pack_rows_mode()
    if mode == "0":
        return False
    refusal = fa4_pack_refusal(args, parallelism_config, model)
    if refusal is not None and mode == "1":
        raise ValueError(f"{PACK_ROWS_ENV}=1 asks for packed rows, and this run cannot take them: {refusal}")
    return refusal is None


# Off by default. On, the packed head rounds its logits to bf16 before the fp32 logsumexp, as the padded forward's bf16
# lm_head does, so the two forwards score the same logit values.
PACK_BF16_LOGITS_ENV = "HALO_OFFLINE_GRPO_PACK_BF16_LOGITS"


def packs_column_positions(model) -> bool:
    """Whether packed rows keep their padded columns as positions (:data:`PACK_COLUMN_POSITIONS_ENV`). A family whose
    attention reads the row index scores through restarted positions alone, so it refuses the switch."""
    if not env_flag(PACK_COLUMN_POSITIONS_ENV):
        return False
    if getattr(text_config(model.config), "model_type", None) in _ROW_RESTARTING_MODEL_TYPES:
        raise ValueError(f"{PACK_COLUMN_POSITIONS_ENV}=1 is not supported where attention reads a token's row index.")
    return True


def require_tokenizer(processing_class):
    """The tokenizer behind ``processing_class`` (a VLM ``ProcessorMixin`` keeps its token ids on an inner one)."""
    if processing_class is None:
        raise ValueError(
            "OfflineGRPOTrainer requires processing_class: the stored prompts and completions are "
            "tokenized with it at construction, and its pad id pads every batch."
        )
    return resolve_tokenizer(processing_class)


def reject_offline_pp_options(args, parallelism_config, peft_config, compute_metrics) -> None:
    """Its own gate rather than the spine's ``_reject_unsupported_pp_options`` hook, which never sees ``peft_config``
    and ``compute_metrics``, explicit constructor parameters."""
    if parallelism_config is None or not parallelism_config.is_pp_mode:
        return
    if args.use_chunked_grpo_logprobs:
        raise ValueError(
            "use_chunked_grpo_logprobs does nothing under pipeline parallelism: the pipeline drives "
            "stages through the PP loss adapter and never calls _get_per_token_logps, so the last "
            "stage still materializes its own [rows, max_length, vocab] logits plane. Remove it, and "
            "lower per_device_train_batch_size or raise pipeline_parallel_size to fit the plane."
        )
    reject_pp_compute_metrics(
        compute_metrics,
        (
            "this trainer's own "
            "prediction_step returns the loss and NO predictions (loss, None, None) in every "
            "mode, so compute_metrics is never called off-PP either — there is no prediction "
            "convention for the pipeline to reproduce. Serving it under PP would broadcast the "
            "last stage's raw [rows, max_length, vocab] logits to every rank in the chain and "
            "feed metrics a tensor no non-PP run ever produces. Drop compute_metrics; the "
            "objective's own statistics are logged as metrics already."
        ),
    )
    reject_pp_peft(peft_config, explicit_param_trainer="OfflineGRPOTrainer")
    if not is_bounded_length(args.max_prompt_length) or not is_bounded_length(args.max_completion_length):
        raise ValueError(
            f"Pipeline parallelism requires bounded sequences (the P2P buffer shapes freeze on "
            f"the first step): set both max_prompt_length (got {args.max_prompt_length!r}) and "
            f"max_completion_length (got {args.max_completion_length!r}) to positive values."
        )


def forwards_rows_alone(args, parallelism_config, config) -> bool:
    """Whether this run must score each row through the per-row path: a left-padded row's columns are not the positions
    a family's attention reads (:func:`~halo.models.moe.family_specs.attention_reads_row_positions`). Under PP the
    stages forward the collated batch whole, so such a family is refused above one row per batch."""
    if not attention_reads_row_positions(config):
        return False
    if parallelism_config is None or not parallelism_config.is_pp_mode:
        return True
    rows = max(args.per_device_train_batch_size, args.per_device_eval_batch_size if uses_evaluation(args) else 0)
    if rows > 1:
        raise ValueError(
            f"{config.model_type}'s attention reads a token's row index, and offline GRPO under pipeline parallelism "
            f"left-pads a batch's prompts, so a batch of {rows} rows would score its shorter rows at the wrong "
            f"positions. Set per_device_train_batch_size and per_device_eval_batch_size to 1, or drop "
            f"pipeline_parallel_size to take the per-row scorer."
        )
    return False


def resolve_pp_max_length(args, parallelism_config) -> int | None:
    """The fixed shape every pipeline batch pads to, which bounds the P2P buffers: the two caps' sum. ``None`` off PP."""
    if parallelism_config is None or not parallelism_config.is_pp_mode:
        return None
    return args.max_prompt_length + args.max_completion_length


def reject_offline_cp_options(parallelism_config, ref_model, reference_mode: ReferenceMode) -> None:
    if parallelism_config is None or not parallelism_config.is_cp_mode:
        return
    if reference_mode is not ReferenceMode.RUN_START:
        raise ValueError(
            "Offline GRPO with CP requires a full policy fine-tune: PEFT and native expert LoRA are "
            "not validated under offline-GRPO CP (their adapter checkpoint path, and at kl_beta > 0 "
            "their adapter-disabled reference). Fully fine-tune the policy, or drop context parallelism."
        )
    if ref_model is not None:
        raise ValueError(
            "Offline GRPO with CP scores its run-start reference through the distributed policy. "
            "An explicit ref_model would never be read. Drop ref_model."
        )


def reject_encoder_decoder(model) -> None:
    """The objective scores each completion as the continuation of its prompt in one causal sequence."""
    if model.config.is_encoder_decoder:
        raise ValueError(
            f"OfflineGRPOTrainer trains decoder-only models; {type(model).__name__} is an encoder-decoder. "
            "The objective scores each completion as the continuation of its prompt in one causal sequence."
        )


def reject_unsupported_reference_input(
    train_dataset, eval_dataset, *, active: bool = True, presharded: bool = False
) -> None:
    """COLLECTIVE; inert unless ``active``. Refuse the splits a run-start reference sweep cannot score."""
    if not active:
        return
    reason = None
    if presharded:
        reason = (
            "Offline GRPO reference precompute is not supported with a pre-sharded dataset; load the same "
            "unsharded dataset on every rank."
        )
    elif not isinstance(train_dataset, Dataset):
        reason = (
            "Offline GRPO KL reference preparation requires a finite datasets.Dataset training split, not "
            "streaming or schema-less input."
        )
    elif isinstance(eval_dataset, Mapping):
        reason = (
            "Offline GRPO constructor KL reference preparation requires one finite evaluation Dataset. Use "
            "evaluate() for named tokenized splits after construction."
        )
    elif eval_dataset is not None and not isinstance(eval_dataset, Dataset):
        reason = "Offline GRPO KL reference preparation requires a finite datasets.Dataset evaluation split."
    elif any(
        REF_PER_TOKEN_LOGPS_COLUMN in split.column_names
        for split in (train_dataset, eval_dataset)
        if split is not None
    ):
        reason = (
            "Supplied ref_per_token_logps are not supported by offline GRPO full-finetuning KL; load an "
            "unsharded dataset and let the trainer prepare its checkpointed run-start reference."
        )
    reject_across_ranks(reason, "Validating offline GRPO reference inputs", exc_type=ValueError)
