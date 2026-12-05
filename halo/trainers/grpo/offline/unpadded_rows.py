"""Offline GRPO on the real tokens: a collated batch whose rows pad to its widest row runs its backbone once over the
rows' real tokens, as one varlen row, and the log-probs come back in the padded completion window the loss reads."""

import logging
import os
from dataclasses import dataclass

import torch

from halo.models.attention.selection import effective_attn_implementation
from halo.trainers.grpo.logprob_scoring import RowSpan, host_row_spans, row_spans_on_device, rows_forward_densely
from halo.trainers.grpo.rounds.packed_rules import reject_unpackable_model

logger = logging.getLogger(__name__)

# "0" runs the padded path, for an A/B against the unpadded one.
UNPADDED_ENV = "HALO_UNPADDED_GRPO"
# The padded share of a batch's tokens below which the padded path stays: a nearly dense batch gains little and the
# packed call builds its document table on the host.
MIN_SHARE_ENV = "HALO_UNPADDED_MIN_SHARE"
DEFAULT_MIN_SHARE = 0.10


@dataclass(frozen=True)
class UnpaddedBatch:
    """The host spans (:func:`host_row_spans`) of a batch and the share of its ``rows * width`` tokens that are pads."""

    spans: tuple[list[tuple[int, int]], list[int]]
    padded_share: float


def padded_share(spans: list[tuple[int, int]], width: int) -> float:
    return 1.0 - sum(hi - lo for lo, hi in spans) / (len(spans) * width)


def unpadded_batch(attention_mask: torch.Tensor, completion_width: int, min_share: float) -> UnpaddedBatch | None:
    """The batch's spans when its padded share reaches ``min_share``, else ``None`` (also for a row whose real tokens
    are not one contiguous span, which only the padded path scores). One host read of a ``[rows, 4]`` table."""
    table = row_spans_on_device(attention_mask, completion_width).cpu()
    if table[:, RowSpan.MALFORMED].any():
        return None
    spans = host_row_spans(table)
    share = padded_share(spans[0], attention_mask.size(1))
    return UnpaddedBatch(spans, share) if share >= min_share else None


def unpadded_min_share() -> float | None:
    """``None`` when the toggle is off."""
    if os.environ.get(UNPADDED_ENV, "1") == "0":
        return None
    return float(os.environ.get(MIN_SHARE_ENV, DEFAULT_MIN_SHARE))


def unpadded_refusal(model, batch_size: int) -> str | None:
    """Why this model and batch size keep the padded path, or ``None``. Rows the dense per-row scorer already trims
    (batch 1, FA4, a family whose attention reads row positions) are not packed again."""
    if batch_size <= 1:
        return "a batch of one row has no pads"
    if rows_forward_densely(model, batch_size):
        return "its rows already forward one by one on their real tokens"
    try:
        reject_unpackable_model(model, effective_attn_implementation(model.config))
    except ValueError as error:
        return str(error)
    return None


def packs_unpadded_rows(args, parallelism_config, model) -> bool:
    """Whether a training run takes the unpadded step: the toggle on, no pipeline, and no :func:`unpadded_refusal`."""
    if unpadded_min_share() is None or (parallelism_config is not None and parallelism_config.is_pp_mode):
        return False
    return unpadded_refusal(model, args.per_device_train_batch_size) is None


def may_take_unpadded_step(args, parallelism_config) -> bool:
    """Whether the run's own settings let the unpadded step run: the toggle on, more than one row a batch, and neither
    pipeline nor context parallelism. The model may still refuse it (:func:`unpadded_refusal`)."""
    return (
        unpadded_min_share() is not None
        and args.per_device_train_batch_size > 1
        and not (parallelism_config.is_pp_mode or parallelism_config.is_cp_mode)
    )


def unpadded_attn_default(padded_default: str | None, model_config, args, parallelism_config) -> str | None:
    """The attention a run loads when its YAML pins none. sdpa cannot keep a packed row's documents apart, so a run the
    unpadded step may take loads the loader's own pick (the GPU's flash kernel) in place of the padded default."""
    if padded_default != "sdpa" or model_config.attn_implementation:
        return padded_default
    return None if may_take_unpadded_step(args, parallelism_config) else padded_default
