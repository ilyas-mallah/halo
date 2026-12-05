"""Offline GRPO on the real tokens: a collated batch whose rows pad to its widest row runs its backbone once over the
rows' real tokens, as one varlen row, and the log-probs come back in the padded completion window the loss reads."""

import logging
import os
from dataclasses import dataclass

import torch

from halo.models.attention.selection import effective_attn_implementation
from halo.runtime.ranks import is_global_main_process
from halo.trainers.grpo.logprob_scoring import RowSpan, host_row_spans, row_spans_on_device, rows_forward_densely
from halo.trainers.grpo.rounds.packed_rules import reject_unpackable_model

logger = logging.getLogger(__name__)

# "0" runs the padded path, for an A/B against the unpadded one.
UNPADDED_ENV = "HALO_UNPADDED_GRPO"
# The padded share of a batch's tokens below which the padded path stays: a nearly dense batch gains little and the
# packed call builds its document table on the host.
MIN_SHARE_ENV = "HALO_UNPADDED_MIN_SHARE"
DEFAULT_MIN_SHARE = 0.10
# The fewest rows a rank steps on for the unpadded step to run. Below it the run takes the base's own path: padded rows,
# the full-logits scorer, the padded default attention (what ``HALO_UNPADDED_GRPO=0`` gives). Measured on Qwen3-4B, one
# H200, one launch a side (noise unknown): the unpadded step (the head) ran 0.84 to 0.89x of the base at batch 2 to 4 and
# 1.97x at batch 8; against the padded arm (chunked scorer, FA3) the head lost at batch 2, 3 and 4 and won at batch 5
# (1.062, a cold launch so a lower bound), 6 (1.23) and 7 (1.36); the plain path (padded, full logits, sdpa) beat both the
# head and the arm at 128x2 and 512x4. So 5 is the first batch where the head is measured at least equal to the arm. The
# plain path against the head at batch 5 to 7 is not measured, so 5 may still be low; raise it with that data. A bare
# row count, not a cost model: the loss at batch 3 and 4 held at 512 and 2048 tokens alike, so a fixed cost per step,
# not the token count, sets the break-even, and how a larger model's per token cost moves it is not measured (no model
# term is built).
MIN_ROWS_ENV = "HALO_UNPADDED_MIN_ROWS"
DEFAULT_MIN_ROWS = 5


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


def unpadded_min_rows() -> int:
    """Rows per rank at which the unpadded step starts (``HALO_UNPADDED_MIN_ROWS``, default :data:`DEFAULT_MIN_ROWS`);
    1 turns the row gate off."""
    raw = os.environ.get(MIN_ROWS_ENV)
    if raw is None:
        return DEFAULT_MIN_ROWS
    try:
        rows = int(raw)
    except ValueError:
        rows = 0
    if rows < 1:
        raise ValueError(f"{MIN_ROWS_ENV}={raw!r} must be a whole number of rows, 1 or more")
    return rows


def small_batch_refusal(batch_size: int) -> str | None:
    """Why a rank stepping on this many rows takes the base's own path, or ``None``. The path is the toggle off:
    ``packs_unpadded_rows`` (the chunked scorer), ``unpadded_attn_default`` (the flash default) and the Liger default
    (``may_take_unpadded_step``) read this too, so they agree and the gate forces nothing on."""
    min_rows = unpadded_min_rows()
    if batch_size >= min_rows:
        return None
    return (
        f"{batch_size} rows per rank is below {MIN_ROWS_ENV}={min_rows}, where the packed call costs more than the pads "
        "it removes"
    )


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


def unpadded_step_refusal(model, batch_size: int) -> str | None:
    """Why a run scores every batch on the padded path: :func:`unpadded_refusal`, else :func:`small_batch_refusal`."""
    return unpadded_refusal(model, batch_size) or small_batch_refusal(batch_size)


def packs_unpadded_rows(args, parallelism_config, model) -> bool:
    """Whether a training run is one the unpadded step may take, which scores through the chunked head: the toggle on,
    no pipeline, at least ``HALO_UNPADDED_MIN_ROWS`` rows per rank, and no :func:`unpadded_refusal`."""
    if unpadded_min_share() is None or (parallelism_config is not None and parallelism_config.is_pp_mode):
        return False
    batch_size = args.per_device_train_batch_size
    return small_batch_refusal(batch_size) is None and unpadded_refusal(model, batch_size) is None


def log_unpadded_plan(args, parallelism_config, model) -> None:
    """The plan of a run the toggle leaves on, once on the main process: a warning when the row gate sends it to the
    base's path (and why), an info line when its batches may take the unpadded step."""
    if unpadded_min_share() is None or (parallelism_config is not None and parallelism_config.is_pp_mode):
        return
    batch_size = args.per_device_train_batch_size
    if (reason := small_batch_refusal(batch_size)) is not None:
        message = (
            f"Offline GRPO takes the base path for the whole run (padded rows, no unpadded step, and no chunked scorer "
            f"or flash default or Liger roles added for it): {reason}"
        )
    elif unpadded_refusal(model, batch_size) is None:
        message = f"Offline GRPO takes the unpadded step on batches of {batch_size} rows per rank"
    else:
        return
    if is_global_main_process():
        (logger.warning if reason else logger.info)(message)


def may_take_unpadded_step(args, parallelism_config) -> bool:
    """Whether the run's own settings let the unpadded step run: the toggle on, more than one row a batch and at least
    ``HALO_UNPADDED_MIN_ROWS`` of them (:func:`small_batch_refusal`), and neither pipeline nor context parallelism. The
    model may still refuse it (:func:`unpadded_refusal`). The flash default and the Liger default read this, so a run the
    row gate sends to the base's path gets neither."""
    return (
        unpadded_min_share() is not None
        and args.per_device_train_batch_size > 1
        and small_batch_refusal(args.per_device_train_batch_size) is None
        and not (parallelism_config.is_pp_mode or parallelism_config.is_cp_mode)
    )


def unpadded_attn_default(padded_default: str | None, model_config, args, parallelism_config) -> str | None:
    """The attention a run loads when its YAML pins none. sdpa cannot keep a packed row's documents apart, so a run the
    unpadded step may take loads the loader's own pick (the GPU's flash kernel) in place of the padded default. A run the
    row gate sends to the base's path (:func:`small_batch_refusal`) keeps the padded default, as the toggle off does."""
    if padded_default != "sdpa" or model_config.attn_implementation:
        return padded_default
    return None if may_take_unpadded_step(args, parallelism_config) else padded_default
