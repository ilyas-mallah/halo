"""``HALO_SMPO_RANK_BALANCE``: deal a step's preference pairs over the data-parallel ranks by their padding-free tokens,
inside ``compute_loss``, below the recorder's batch digests. Every rank waits for the busiest one at each MoE exchange,
so its token count sets the step.

Pair ``p`` keeps the weight of the rank ``o(p)`` that sampled it. A sampled rank's loss is the mean margin loss of its
``B`` pairs plus SFT token means over its own chosen and rejected tokens (``1 / T_o`` a token), with the rejected
(chosen) log-probs clipped at a quantile of its own tokens. Scoring each pair with ``1 / T_o(p)`` and ``o(p)``'s clip
bound, wherever it now sits, makes each term a function of the pair alone: the ranks' summed loss, its gradients and
the world means of every signal equal the sampler's up to summation order."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from halo.runtime.collectives import all_gather_cat
from halo.trainers.grpo.rounds.microbatch_plan import balanced_partition

_SIDES = ("prompt", "chosen", "rejected")
_KEYS = tuple(f"{side}_{kind}" for side in _SIDES for kind in ("input_ids", "attention_mask"))


def deal_pairs(lengths: Sequence[Sequence[int]], ranks: int) -> list[list[int]] | None:
    """Each rank's pairs, the step's ``(prompt, chosen, rejected)`` lengths in sampler order, ``len // ranks`` a rank:
    longest flat row (the prompt twice, both completions) first onto the lightest rank. ``None`` when that does not
    lower the busiest rank. Pure, so every rank deals the same."""
    cost = [2 * prompt + chosen + rejected for prompt, chosen, rejected in lengths]
    per_rank = len(cost) // ranks
    dealt = [sorted(pairs) for pairs in balanced_partition(cost, ranks, capacity=per_rank)]
    sampled = [range(k * per_rank, (k + 1) * per_rank) for k in range(ranks)]

    def busiest(groups) -> int:
        return max(sum(cost[pair] for pair in pairs) for pairs in groups)

    return dealt if busiest(dealt) < busiest(sampled) else None


@dataclass(frozen=True)
class Regroup:
    """Per document of the regrouped concat (chosen sides, then rejected sides): the rank that sampled its pair and
    ``1 /`` that rank's token count of the document's side."""

    origin: torch.Tensor
    weight: torch.Tensor
    ranks: int
    width: int  # the most completion tokens one rank holds

    def clip_bound(self, values: torch.Tensor, valid: torch.Tensor, q: float, token_origin: torch.Tensor):
        """COLLECTIVE (one all-gather). Per token, the ``q`` quantile of the ``valid`` values of its sampled rank, from
        every rank that now holds them; ``NaN`` (clips nothing) for a rank with none. Detached, as ``cp_quantile``."""
        wire = values.new_full((2, self.width), -1.0, dtype=torch.float32)
        picked = values[valid].detach().float()
        wire[0, : picked.numel()], wire[1, : picked.numel()] = picked, token_origin[valid].float()
        pooled, origin = all_gather_cat(wire.unsqueeze(0), 0, None, self.ranks).cpu().unbind(1)
        bounds = [pooled[origin == rank] for rank in range(self.ranks)]
        bounds = torch.stack([torch.quantile(b, q) if b.numel() else torch.tensor(torch.nan) for b in bounds])
        return bounds.to(values.device)[token_origin]


def regroup_pairs(
    batch: dict[str, torch.Tensor], pad_token_id: int, *, ranks: int, rank: int
) -> tuple[dict[str, torch.Tensor], Regroup | None]:
    """COLLECTIVE (two equal-shaped all-gathers): this rank's dealt pairs as a new batch in the collator's layout
    (prompts left-padded, completions right-padded), or ``(batch, None)`` when the deal keeps the sampler's busiest."""
    lengths = torch.stack([batch[f"{side}_attention_mask"].sum(dim=1) for side in _SIDES], dim=1)
    table = all_gather_cat(lengths, 0, None, ranks).tolist()
    dealt = deal_pairs(table, ranks)
    if dealt is None:
        return batch, None
    per_rank = len(table) // ranks

    def tokens(side: int, pairs: Sequence[int]) -> int:
        return sum(table[pair][side] for pair in pairs)

    widths = [max(row[side] for row in table) for side in range(3) for _ in range(2)]
    wire = torch.cat(
        [
            F.pad(
                batch[key],
                (width - batch[key].size(1), 0) if key.startswith("prompt") else (0, width - batch[key].size(1)),
                value=pad_token_id if key.endswith("input_ids") else 0,
            )
            for key, width in zip(_KEYS, widths, strict=True)
        ],
        dim=1,
    )
    mine = dealt[rank]
    held = all_gather_cat(wire, 0, None, ranks)[torch.tensor(mine, device=wire.device)]
    regrouped = {key: part.to(batch[key].dtype) for key, part in zip(_KEYS, held.split(widths, dim=1), strict=True)}
    origin = [pair // per_rank for pair in mine]
    sampled = [range(o * per_rank, (o + 1) * per_rank) for o in origin]
    weight = [1 / max(tokens(side, pairs), 1) for side in (1, 2) for pairs in sampled]
    return regrouped, Regroup(
        origin=torch.tensor(origin * 2, device=wire.device),
        weight=torch.tensor(weight, device=wire.device),
        ranks=ranks,
        width=max(tokens(1, pairs) + tokens(2, pairs) for pairs in dealt),
    )
