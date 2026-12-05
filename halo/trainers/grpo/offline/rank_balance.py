"""Offline GRPO's token-balanced deal of a training micro-batch's rows across the data-parallel ranks, so FSDP2's
per-layer waits on the heaviest rank shrink. Run inside ``compute_loss``, after the recorder digested the sampler's
rows and before the loss reads them; the loss's global denominator and row-local numerator make it a reordering only.
Re-implemented from the idea of veRL's ``balance_batch`` (``verl/utils/seqlen_balancing.py``, Apache-2.0, Bytedance)."""

import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from halo.data.collators.offline_grpo import REF_PER_TOKEN_LOGPS_COLUMN
from halo.runtime.collectives import all_gather_cat
from halo.runtime.consensus import agree_across_ranks
from halo.runtime.ranks import get_global_rank, get_global_world_size, is_global_main_process, is_multi_rank_run
from halo.trainers.grpo.offline.unpadded_rows import unpadded_min_share
from halo.trainers.grpo.rounds.microbatch_plan import balanced_partition
from halo.trainers.grpo.rounds.rank_balance import RankSpread, max_over_mean

logger = logging.getLogger(__name__)

# "0" keeps every rank on the rows the sampler gave it.
RANK_BALANCE_ENV = "HALO_OFFLINE_RANK_BALANCE"
SPREAD_BEFORE_KEY = "rank_balance/tokens_max_over_mean_before"
SPREAD_AFTER_KEY = "rank_balance/tokens_max_over_mean_after"
# Log the first steps' spread, then every this many micro-batches.
_LOG_FIRST = 3
_LOG_EVERY = 25
# Pair swaps after the greedy deal; each strictly lowers the heavier rank of its pair, so the loop ends well before.
_MAX_SWAPS = 512
# Row costs are rounded to this many units a token, so the deal is an integer program every rank solves identically.
_COST_UNITS = 64

# Left-padded prompt tensors and right-padded completion tensors, [rows, width]; the optional reference log-probs
# align with the completion tokens.
PROMPT_KEYS = ("prompt_input_ids", "prompt_attention_mask")
COMPLETION_KEYS = ("completion_input_ids", "completion_attention_mask", REF_PER_TOKEN_LOGPS_COLUMN)
# One value a row.
ROW_KEYS = ("group_id", "group_size", "advantage")
_ID_KEYS = ("prompt_input_ids", "completion_input_ids")
_KNOWN_KEYS = frozenset(PROMPT_KEYS + COMPLETION_KEYS + ROW_KEYS)


def rank_balance_enabled() -> bool:
    return os.environ.get(RANK_BALANCE_ENV, "1") != "0"


def row_cost(prompt_tokens: int, completion_tokens: int, attention_weight: float = 0.0) -> int:
    """What a row costs a rank: its attended tokens, plus ``attention_weight`` tokens for each square token of its
    causal attention, in :data:`_COST_UNITS` a token."""
    tokens = prompt_tokens + completion_tokens
    return round(_COST_UNITS * (tokens + attention_weight * tokens * tokens))


def deal_order(costs: Sequence[int], ranks: int) -> list[int]:
    """Row indices in the order rank 0's rows, rank 1's, and so on, ``len(costs) // ranks`` each, each rank's rows in
    index order. Longest row first onto the lightest rank with a free place (ties to the lowest), then, while some swap
    between the heaviest rank and another lowers the heavier of the two, the best such swap. Raises when the rows do
    not divide over the ranks."""
    if ranks < 1 or len(costs) % ranks:
        raise ValueError(f"Cannot deal {len(costs)} rows over {ranks} ranks in equal shares.")
    bins = balanced_partition(costs, ranks, capacity=len(costs) // ranks)
    loads = [sum(costs[row] for row in rows) for rows in bins]
    for _ in range(_MAX_SWAPS):
        heavy = max(range(ranks), key=lambda rank: (loads[rank], -rank))
        best = None
        for light in range(ranks):
            if light == heavy:
                continue
            for i in bins[heavy]:
                for j in bins[light]:
                    shift = costs[i] - costs[j]
                    if shift <= 0:
                        continue
                    pair_max = max(loads[heavy] - shift, loads[light] + shift)
                    if pair_max < loads[heavy] and (best is None or (pair_max, light, i, j) < best):
                        best = (pair_max, light, i, j)
        if best is None:
            break
        _, light, i, j = best
        shift = costs[i] - costs[j]
        bins[heavy].remove(i)
        bins[light].remove(j)
        bins[heavy].append(j)
        bins[light].append(i)
        loads[heavy] -= shift
        loads[light] += shift
    return [row for rows in bins for row in sorted(rows)]


def unbalanceable_keys(batch: dict) -> list[str]:
    """The batch's per-row tensors the deal does not move: a batch carrying any is left as the sampler made it."""
    return sorted(
        key
        for key, value in batch.items()
        if key not in _KNOWN_KEYS and isinstance(value, torch.Tensor) and value.ndim > 0
    )


def rank_balance_refusal(parallelism_config, *, pp: bool, data_parallel_ranks: int, world_size: int) -> str | None:
    """Why this run keeps the sampler's rows, or ``None``: a deal needs every rank to hold its own data-parallel slice,
    where TP/ETP/CP peers share rows and a pipeline runs another schedule."""
    if world_size < 2:
        return "this run has one rank"
    if pp or parallelism_config.is_pp_mode:
        return "pipeline parallelism runs its own schedule"
    if parallelism_config.is_cp_mode:
        return "context parallelism shards each row across ranks"
    if parallelism_config.is_tp_mode or parallelism_config.is_expert_tp_mode:
        return "tensor-parallel peers train the same rows"
    if data_parallel_ranks != world_size:
        return f"{world_size} ranks hold {data_parallel_ranks} data-parallel slices, so some ranks share rows"
    return None


@dataclass(frozen=True)
class DealtBatch:
    batch: dict
    spread: RankSpread
    moved: bool


def _padded_shares(lengths: list[tuple[int, int]], order: Sequence[int], ranks: int) -> list[float]:
    """Each rank's share of ``rows * width`` that is padding, for the rows ``order`` gives it."""
    rows = len(order) // ranks
    shares = []
    for rank in range(ranks):
        mine = [lengths[row] for row in order[rank * rows : (rank + 1) * rows]]
        width = max(p for p, _ in mine) + max(max(c, 1) for _, c in mine)
        shares.append(1.0 - sum(p + c for p, c in mine) / (rows * width))
    return shares


@dataclass(frozen=True)
class DealPlan:
    """What the deal does to a micro-batch, from every rank's row lengths alone: ``table`` has a row ``(prompt tokens,
    completion tokens, prompt width, completion width)`` for each of the world's rows in rank order, ``order`` the
    rows by rank after the deal, ``moved`` whether it is made."""

    table: list[list[int]]
    order: list[int]
    rows: int
    spread: RankSpread
    moved: bool

    def rank_tokens(self, rank: int) -> int:
        """The real tokens ``rank`` holds once the deal is made."""
        return sum(
            self.table[row][0] + self.table[row][1] for row in self.order[rank * self.rows : (rank + 1) * self.rows]
        )


def plan_deal(
    batch: dict, *, min_padded_share: float = 0.0, attention_weight: float = 0.0, group=None, device=None
) -> DealPlan:
    """COLLECTIVE over the world: one all-gather of the rows' lengths, on ``device`` (the masks' own by default; the
    step's choice of checkpoint runs on the collator's host masks). The same plan on every rank."""
    ranks = get_global_world_size()
    rows = batch["advantage"].size(0)
    prompt_mask, completion_mask = batch["prompt_attention_mask"], batch["completion_attention_mask"]
    device = prompt_mask.device if device is None else device
    local = torch.stack(
        [
            prompt_mask.sum(dim=1, dtype=torch.long).to(device),
            completion_mask.sum(dim=1, dtype=torch.long).to(device),
            torch.full((rows,), prompt_mask.size(1), dtype=torch.long, device=device),
            torch.full((rows,), completion_mask.size(1), dtype=torch.long, device=device),
        ],
        dim=1,
    )
    table = all_gather_cat(local, 0, group, ranks).cpu().tolist()
    lengths = [(p, c) for p, c, _, _ in table]
    costs = [row_cost(p, c, attention_weight) for p, c in lengths]
    identity = list(range(len(lengths)))
    order = deal_order(costs, ranks)
    tokens = [p + c for p, c in lengths]
    before, after = max_over_mean(costs, identity, ranks), max_over_mean(costs, order, ranks)
    spread = RankSpread(max_over_mean(tokens, identity, ranks), max_over_mean(tokens, order, ranks))
    if after >= before or min(_padded_shares(lengths, order, ranks)) < min_padded_share:
        return DealPlan(table, identity, rows, RankSpread(spread.before, spread.before), False)
    return DealPlan(table, order, rows, spread, True)


def deal_rows_across_ranks(
    batch: dict,
    *,
    pad_token_id: int,
    min_padded_share: float = 0.0,
    attention_weight: float = 0.0,
    group=None,
) -> DealtBatch:
    """COLLECTIVE over the world. ``batch`` (the collated micro-batch every rank holds, the same number of rows each)
    with its rows dealt by :func:`deal_order` over every rank's attended tokens, each rank keeping its row count, the
    rows' padding trimmed to what the rank's own rows need, and ``batch``'s other entries as they are. The input dict
    and its tensors are not written. A micro-batch the deal would not make lighter at its heaviest rank, or would leave
    a rank below ``min_padded_share`` of padding (where the padded path would take over), comes back as it is."""
    ranks = get_global_world_size()
    plan = plan_deal(batch, min_padded_share=min_padded_share, attention_weight=attention_weight, group=group)
    if not plan.moved:
        return DealtBatch(batch, plan.spread, False)
    rows, table, order = plan.rows, plan.table, plan.order
    lengths = [(p, c) for p, c, _, _ in table]
    prompt_mask = batch["prompt_attention_mask"]
    prompt_width = max(row[2] for row in table)
    completion_width = max(row[3] for row in table)
    mine = order[get_global_rank() * rows : (get_global_rank() + 1) * rows]
    index = torch.tensor(mine, dtype=torch.long, device=prompt_mask.device)
    keep_prompt = max(1, max(lengths[row][0] for row in mine))
    keep_completion = max(1, max(lengths[row][1] for row in mine))

    dealt: dict[str, torch.Tensor] = {}
    for key in PROMPT_KEYS + COMPLETION_KEYS:
        value = batch.get(key)
        if value is None:
            continue
        fill = pad_token_id if key in _ID_KEYS else 0
        if key in PROMPT_KEYS:
            value = F.pad(value, (prompt_width - value.size(1), 0), value=fill)
            dealt[key] = all_gather_cat(value, 0, group, ranks)[index][:, prompt_width - keep_prompt :].contiguous()
        else:
            value = F.pad(value, (0, completion_width - value.size(1)), value=fill)
            dealt[key] = all_gather_cat(value, 0, group, ranks)[index][:, :keep_completion].contiguous()
    for key in ROW_KEYS:
        dealt[key] = all_gather_cat(batch[key], 0, group, ranks)[index]
    return DealtBatch(batch | dealt, plan.spread, True)


class OfflineRankBalanceMixin:
    """The sampler cuts rows across ranks and shuffles inside a rank, so a rank's attended tokens vary by about 18
    percent, and the unpadded step costs time in proportion to them. Every rank gathers a micro-batch's row lengths,
    computes the same :func:`deal_order` and takes its rows from an all-gather. A row's numerator, ``1/group_size``
    weight and advantage ride the row and the step's denominator is the sum over the sampler's batches
    (``_get_num_items_in_batch``), so only the summation order moves; groups already straddle ranks.

    The host provides ``parallelism_config``, ``_pp_runner``, ``padding_value``, ``model``,
    ``_use_chunked_grpo_logprobs``, ``_unpadded_refusal`` and a ``log`` whose logs :meth:`_drain_rank_balance_metrics`
    can extend. :meth:`_rank_balanced` runs in each training micro-step on every rank, ahead of the rows' use."""

    _rank_balance_state: str | None = None  # None undecided, "" balancing, else the reason it is off
    _rank_balance_steps = 0
    _rank_balance_values: dict[str, list[float]] | None = None

    def _decide_rank_balance(self, min_padded_share: float | None) -> str:
        """COLLECTIVE once. ``""`` when the deal runs, else why the run keeps the sampler's rows."""
        if not rank_balance_enabled():
            reason = f"{RANK_BALANCE_ENV}=0"
        elif min_padded_share is None or self._pp_runner is not None:
            reason = "the unpadded step is not in use, so tokens are not what a rank pays for"
        elif self._unpadded_refusal() is not None:
            reason = f"the unpadded step is refused ({self._unpadded_refusal()})"
        else:
            data_parallel, _ = self.dp_shard_geometry()
            reason = rank_balance_refusal(
                self.parallelism_config,
                pp=self._pp_runner is not None,
                data_parallel_ranks=data_parallel,
                world_size=get_global_world_size(),
            )
        reason = reason or ""
        if is_multi_rank_run() and not agree_across_ranks(reason):
            raise RuntimeError(
                "The ranks disagree on whether offline GRPO rank balancing runs; set it the same on all."
            )
        if is_global_main_process():
            if reason:
                logger.info(f"Offline GRPO rank balance OFF: {reason}.")
            else:
                logger.info(
                    "Offline GRPO rank balance ON: each micro-batch's rows are dealt across ranks by attended tokens "
                    f"(same rows per rank, loss and gradient unchanged up to summation order); {RANK_BALANCE_ENV}=0 "
                    "turns it off."
                )
        return reason

    def _rank_balance_share(self, inputs: dict, *, train_loop: bool = False) -> float | None:
        """COLLECTIVE once (the run's decision). The padded share a deal must leave every rank above when this
        micro-step deals, ``None`` when it keeps the sampler's rows: evaluation, one rank, a run that refuses. A
        checkpoint loaded for training is in eval mode until its first ``training_step``, so ``train_loop`` (the caller
        runs only in the train loop) stands for ``model.training``."""
        if get_global_world_size() < 2 or not (train_loop or getattr(self.model, "training", False)):
            return None
        # getattr: a trainer built without the scorer's flags (a test host) is not one the unpadded step runs on.
        chunked = getattr(self, "_use_chunked_grpo_logprobs", False)
        min_padded_share = unpadded_min_share() if chunked else None
        if self._rank_balance_state is None:
            self._rank_balance_state = self._decide_rank_balance(min_padded_share)
        if self._rank_balance_state:
            return None
        return min_padded_share

    def _dealt_backbone_tokens(self, inputs: dict) -> int | None:
        """COLLECTIVE when balancing runs. The real tokens this rank's backbone gets from ``inputs`` once
        :meth:`_rank_balanced` has dealt them, which is what the step's checkpoint choice must count (the sampler's rows
        carry the heaviest rank's extra tokens, 6,543 against 4,645 at the row's worst step). ``None`` when the micro-batch keeps the sampler's rows
        and its own count stands. The plan is a function of the row lengths, so it is the one ``compute_loss`` makes."""
        share = self._rank_balance_share(inputs, train_loop=True)
        if share is None or unbalanceable_keys(inputs):
            return None
        plan = plan_deal(inputs, min_padded_share=share, device=self.accelerator.device)
        return plan.rank_tokens(get_global_rank()) if plan.moved else None

    def _rank_balanced(self, inputs: dict) -> dict:
        """COLLECTIVE when balancing runs. ``inputs`` in a training micro-step, with its rows dealt across the ranks;
        evaluation, one rank and any run that keeps the sampler's rows get ``inputs`` back."""
        min_padded_share = self._rank_balance_share(inputs)
        if min_padded_share is None:
            return inputs
        refused = unbalanceable_keys(inputs)
        if refused:
            if is_global_main_process() and self._rank_balance_steps == 0:
                logger.warning(f"Offline GRPO rank balance keeps the sampler's rows: the batch carries {refused}.")
            self._rank_balance_steps += 1
            return inputs
        dealt = deal_rows_across_ranks(inputs, pad_token_id=self.padding_value, min_padded_share=min_padded_share)
        step = self._rank_balance_steps
        self._rank_balance_steps += 1
        if self._rank_balance_values is None:
            self._rank_balance_values = {SPREAD_BEFORE_KEY: [], SPREAD_AFTER_KEY: []}
        self._rank_balance_values[SPREAD_BEFORE_KEY].append(dealt.spread.before)
        self._rank_balance_values[SPREAD_AFTER_KEY].append(dealt.spread.after)
        if is_global_main_process() and (step < _LOG_FIRST or step % _LOG_EVERY == 0):
            logger.info(
                f"Offline GRPO rank balance, micro-batch {step}: heaviest rank over mean "
                f"{dealt.spread.before:.4f} -> {dealt.spread.after:.4f}" + ("" if dealt.moved else " (kept)")
            )
        return dealt.batch

    def _drain_rank_balance_metrics(self) -> dict[str, float]:
        """The spread means since the last call. Every rank computed the same values, so none is reduced."""
        values, self._rank_balance_values = self._rank_balance_values or {}, None
        return {key: sum(series) / len(series) for key, series in values.items() if series}
