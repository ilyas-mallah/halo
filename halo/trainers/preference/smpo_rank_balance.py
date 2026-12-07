"""SMPO's regroup of a step's preference pairs across the data-parallel ranks (``HALO_SMPO_RANK_BALANCE``), run inside
``compute_loss`` below the recorder's digests, so the packed forward's busiest rank carries fewer real tokens. A moved
pair keeps the loss weights of the rank it came from (:class:`PairShares`), so each world sum is the sampler's.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from halo.env import smpo_rank_balance, smpo_rank_balance_requested
from halo.runtime.collectives import all_gather_cat
from halo.trainers.grpo.rounds.microbatch_plan import balanced_partition

_SIDES = ("prompt", "chosen", "rejected")


def reject_unbalanceable(args, parallelism_config) -> None:
    if not args.padding_free or parallelism_config.non_dp_replication_factor > 1:
        raise ValueError(
            "HALO_SMPO_RANK_BALANCE needs padding_free (tokens are what a rank pays for) and every rank on its own "
            "data-parallel slice, so no TP, expert-TP, CP or PP."
        )


def rank_balance_applies(args, parallelism_config, *, ranks: int) -> bool:
    """Whether the trainer regroups its pairs. The switch is on by default, so a run with nothing to deal (one rank, or
    one pair a rank, where every rank's busiest load is its only pair) or one that cannot regroup (padded, or ranks
    sharing a batch) stays off; only ``HALO_SMPO_RANK_BALANCE=1`` set explicitly raises for the latter."""
    if not smpo_rank_balance() or ranks <= 1 or args.per_device_train_batch_size <= 1:
        return False
    try:
        reject_unbalanceable(args, parallelism_config)
    except ValueError:
        if smpo_rank_balance_requested():
            raise
        return False
    return True


@dataclass(frozen=True)
class PairShares:
    """What a regrouped batch's loss needs to stay the sampler's: per document of its concat (the chosen sides of the
    pairs, then the rejected sides), the original rank of the pair and the weight of one of its tokens.

    A rank's loss reads its own pairs three ways: the mean of their margin losses, two token means (SFT over its chosen and
    its rejected tokens), and the percentile clip bounds taken over its rejected (chosen) tokens. Pair ``p`` keeps the rank
    ``o(p)`` it came from for all three. With ``B`` pairs a rank, ``T_o`` rank ``o``'s count of a side's tokens and ``a`` the
    SFT ratio, the rank that now holds a set ``S`` of pairs has the loss

        sum_{p in S} m_p / B  +  a * sum_{p in S} N^chosen_p / T^chosen_{o(p)}  +  (1 - a) * sum_{p in S} N^rejected_p / T^rejected_{o(p)}

    with ``N_p`` the pair's NLL sum over a side's tokens and ``m_p`` its margin loss, scored with the clip bounds of
    ``o(p)``'s own tokens (:meth:`PairShares.clip_bound`). The regroup puts every pair on exactly one rank, so the sum over
    ranks of these losses is, term for term, the sum of the sampler's per-rank losses; the logged log-prob signals are
    rank means of per-pair means over ``B`` pairs, and the SFT and logit means are the same weighted sums, so each world mean
    is unchanged. Gradients agree because every rank reduction is the same symmetric mean or sum. Only summation order moves.
    """

    weight: torch.Tensor  # [2 * pairs] fp32: 1 / the original rank's token count of the document's side
    origin: torch.Tensor  # [2 * pairs] long
    ranks: int
    width: int  # the most chosen plus rejected tokens one rank holds

    def clip_bound(
        self, values: torch.Tensor, valid: torch.Tensor, q: float, token_origin: torch.Tensor
    ) -> torch.Tensor:
        """COLLECTIVE. Per token, the ``q`` quantile of ``values`` over the ``valid`` tokens of the rank its pair came
        from, wherever those now sit (``NaN``, which clips nothing, for an original rank with none): one all-gather
        of each rank's valid values with their origins."""
        picked = values[valid].detach().float()
        wire = picked.new_full((2, self.width), -1.0)
        wire[0, : picked.numel()] = picked
        wire[1, : picked.numel()] = token_origin[valid]
        # One host read: a quantile per original rank of a few thousand floats is cheaper there than as device syncs.
        gathered = all_gather_cat(wire.unsqueeze(0), 0, None, self.ranks).cpu()
        pooled, origin = gathered[:, 0].reshape(-1), gathered[:, 1].reshape(-1)
        bounds = [pooled[origin == rank] for rank in range(self.ranks)]
        nan = pooled.new_full((), torch.nan)
        return torch.stack([torch.quantile(b, q) if b.numel() else nan for b in bounds]).to(values.device)[
            token_origin
        ]


def weighted_side_statistics(
    seq_logps: torch.Tensor,
    num_chosen: int,
    *,
    chosen: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    rejected: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    token_weight: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """``_side_statistics`` of a regrouped step: each side's logit mean and SFT loss are the sums of ``token_weight`` times
    the token's value, which hold the original ranks' token means (each weight is ``1 /`` that rank's side tokens)."""

    def means(logits: torch.Tensor, mask: torch.Tensor, nll: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        weight = token_weight * mask
        with torch.no_grad():
            logit_mean = (logits.sum(dim=-1, dtype=torch.float32) * weight).sum() / logits.size(-1)
        return logit_mean, (nll * weight).sum()

    chosen_logits, chosen_sft = means(*chosen)
    rejected_logits, rejected_sft = means(*rejected)
    return {
        "chosen_logps": seq_logps[:num_chosen],
        "rejected_logps": seq_logps[num_chosen:],
        "mean_chosen_logits": chosen_logits,
        "mean_rejected_logits": rejected_logits,
        "chosen_sft_loss": chosen_sft,
        "rejected_sft_loss": rejected_sft,
    }


def _deal(cost: Sequence[int], ranks: int) -> list[int]:
    """Pair indices in the order rank 0's pairs, rank 1's, and so on, an equal count each: longest first onto the
    lightest rank with a free place (ties to the lowest), each rank's pairs in index order. A pure function of
    ``cost``, so every rank computes the same deal."""
    owned = balanced_partition(cost, ranks, capacity=len(cost) // ranks)
    return [pair for pairs in owned for pair in sorted(pairs)]


def regroup_pairs(
    batch: dict[str, torch.Tensor], pad_token_id: int, *, ranks: int, rank: int
) -> tuple[dict[str, torch.Tensor], PairShares | None]:
    """COLLECTIVE (two all-gathers, both equal-shaped): this rank's share of the step's pairs, dealt by the flat row's
    tokens (the prompt twice, then both completions), and the :class:`PairShares` its loss needs. ``(batch, None)``
    when the deal would not lower the busiest rank; the input is not written. Prompts are left-padded and completions
    right-padded, as the collator lays them out."""
    keys = [f"{side}_{kind}" for side in _SIDES for kind in ("input_ids", "attention_mask")]
    pairs = batch["prompt_attention_mask"].size(0)
    lengths = torch.stack([batch[f"{side}_attention_mask"].sum(dim=1) for side in _SIDES], dim=1)
    table = all_gather_cat(lengths, 0, None, ranks).tolist()  # [ranks * pairs][prompt, chosen, rejected]
    cost = [2 * prompt + chosen + rejected for prompt, chosen, rejected in table]
    order = _deal(cost, ranks)

    def busiest(rows: Sequence[int]) -> int:
        return max(sum(cost[row] for row in rows[k * pairs : (k + 1) * pairs]) for k in range(ranks))

    if busiest(order) >= busiest(range(len(cost))):
        return batch, None

    def fit(key: str, width: int) -> torch.Tensor:
        extra = width - batch[key].size(1)
        value = pad_token_id if key.endswith("input_ids") else 0
        return F.pad(batch[key], (extra, 0) if key.startswith("prompt") else (0, extra), value=value)

    widths = [max(row[side] for row in table) for side in range(3) for _ in range(2)]
    mine = order[rank * pairs : (rank + 1) * pairs]
    wire = torch.cat([fit(key, width) for key, width in zip(keys, widths, strict=True)], dim=1)
    rows = all_gather_cat(wire, 0, None, ranks)[torch.tensor(mine, device=wire.device)]
    regrouped = {key: part.to(batch[key].dtype) for key, part in zip(keys, rows.split(widths, dim=1), strict=True)}

    def tokens(side: int, rows: Sequence[int]) -> int:
        return sum(table[row][side] for row in rows)

    held = [order[k * pairs : (k + 1) * pairs] for k in range(ranks)]
    origin = [pair // pairs for pair in mine]
    weight = [1 / max(tokens(side, range(o * pairs, (o + 1) * pairs)), 1) for side in (1, 2) for o in origin]
    width = max(tokens(1, rows) + tokens(2, rows) for rows in held)
    shares = PairShares(
        weight=torch.tensor(weight, device=wire.device),
        origin=torch.tensor(origin * 2, device=wire.device),
        ranks=ranks,
        width=width,
    )
    return regrouped, shares
