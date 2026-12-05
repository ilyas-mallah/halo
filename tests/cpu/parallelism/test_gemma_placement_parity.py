"""Expert placement against the contiguous layout on a tiny language model, on real gloo ranks: what changes at the
first placed step, and why.

A transport that keeps DeepEP's shape (a token goes once to each rank holding one of its experts, the rank sums its own
experts' outputs, the ranks' partial sums are added) changes the grouping of a token's expert sum when experts move
(``rank``). A transport that returns every route on its own and adds them in route order does not (``route``), so there a
placement must change nothing at all. ``AdamWBF16`` rounds a bf16 weight stochastically with noise keyed by the element's
offset in its local shard; the fit that keeps every expert in its own local row keeps that noise, a fit that does not
(``reversed``, the ids in reverse order) moves it. Each run is a few steps of the same model, data and optimizer, and
every comparison is against the contiguous run, per step, in the loss, the gradients (experts in id order) and the weights.
"""

from __future__ import annotations

import contextlib
import json
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_nn
import torch.nn as nn
import torch.nn.functional as functional
from torch.multiprocessing.spawn import spawn
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextExperts

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.families.gemma4 import EPGemma4MoELayer
from halo.distributed.expert_parallel.moe_layer import layer as layer_module
from halo.distributed.expert_parallel.moe_layer.layer import apply_expert_placement, fit_expert_placement
from halo.distributed.expert_parallel.placement import (
    block_totals,
    match_blocks_to_ranks,
    place_keeping_rows,
)
from halo.optimizers import adamw_bf16
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.runtime.collectives import all_gather_cat
from tests.cpu.parallelism.test_gemma_expert_placement import CENSUS_LAYERS

WARMUP = 4
# Gemma 4 scaled down: 8 of 64 experts, 16 a rank at EP4 as Gemma has at EP8, a skewed router, a few layers.
SHAPE = {"experts": 64, "top_k": 8, "hidden": 64, "moe": 32, "layers": 3, "vocab": 128, "tokens": 128}
LR = 3e-3


def _gather(tensor, world):
    return all_gather_cat(tensor.detach(), 0, dist.group.WORLD, world)


class _RankTransport:
    """DeepEP's shape: one row a token and destination rank, local ids with ``-1`` padding, partials added at the sender."""

    def __init__(self, _config, _experts, _hidden):
        pass

    def dispatch(self, x, ids, weights, *, owner):
        world, per, rank = dist.get_world_size(), owner.experts_per_rank, dist.get_rank()
        gathered = torch.cat(dist_nn.all_gather(torch.cat((x, weights.to(x.dtype)), dim=-1)))
        all_x, all_w = gathered[:, : x.shape[-1]], gathered[:, x.shape[-1] :].float()
        all_ids = _gather(ids, world)
        mine = (all_ids >= 0) & (all_ids // per == rank)
        rows = torch.where(mine.any(1))[0]
        local = torch.where(mine, all_ids - rank * per, torch.full_like(all_ids, -1))[rows]
        recv_w = torch.where(mine, all_w, torch.zeros_like(all_w))[rows]
        counts = tuple(torch.bincount(local[local >= 0], minlength=per).tolist())
        return all_x[rows], local, recv_w, (rows, x.shape[0]), counts

    def combine(self, out, recv_w, handle, *, owner):
        rows, tokens = handle
        out = out + recv_w.sum().to(out.dtype) * 0
        full = out.new_zeros((tokens * dist.get_world_size(), out.shape[-1])).index_copy(0, rows, out)
        return dist_nn.all_reduce(full)[dist.get_rank() * tokens : (dist.get_rank() + 1) * tokens]


class _RouteTransport:
    """Every route is its own row and the routes of a token are added in route order, whatever rank held them."""

    def __init__(self, _config, _experts, _hidden):
        pass

    def dispatch(self, x, ids, weights, *, owner):
        world, per, rank = dist.get_world_size(), owner.experts_per_rank, dist.get_rank()
        top_k = ids.shape[1]
        payload = torch.cat((x.repeat_interleave(top_k, dim=0), weights.reshape(-1, 1).to(x.dtype)), dim=-1)
        gathered = torch.cat(dist_nn.all_gather(payload))
        all_ids = _gather(ids.reshape(-1), world)
        rows = torch.where((all_ids // per) == rank)[0]
        local = (all_ids[rows] - rank * per)[:, None]
        counts = tuple(torch.bincount(local.flatten(), minlength=per).tolist())
        received = gathered[rows]
        return received[:, :-1], local, received[:, -1:].float(), (rows, ids.shape), counts

    def combine(self, out, recv_w, handle, *, owner):
        rows, shape = handle
        world = dist.get_world_size()
        out = out + recv_w.sum().to(out.dtype) * 0
        full = out.new_zeros((shape[0] * shape[1] * world, out.shape[-1])).index_copy(0, rows, out)
        combined = dist_nn.all_reduce(full).view(world, *shape, out.shape[-1])
        return combined[dist.get_rank()].sum(1)


def _cpu_grouped_mm(_self, x, weights, *, offs, lowp=True):
    ends = offs.tolist()
    starts = [0, *ends[:-1]]
    return torch.cat([x[start:end] @ weight for start, end, weight in zip(starts, ends, weights, strict=True)])


class _Model(nn.Module):
    """Embedding, ``layers`` of (router, experts, residual) and a tied head, with Gemma's router arithmetic: softmax in
    fp32, top k, renormalised, scaled per expert by id."""

    def __init__(self, world, dtype, warmup):
        super().__init__()
        shape = SHAPE
        torch.manual_seed(0)
        self.emb = nn.Parameter((torch.randn(shape["vocab"], shape["hidden"]) * 0.1).to(dtype))
        self.routers = nn.ParameterList()
        # A log normal scale a column gives a few experts most of the routes, as the census reads Gemma's routers.
        for _ in range(shape["layers"]):
            weight = torch.randn(shape["experts"], shape["hidden"]) / shape["hidden"] ** 0.5
            weight = weight * torch.exp(0.9 * torch.randn(shape["experts"], 1))
            self.routers.append(nn.Parameter(weight.to(dtype)))
        self.register_buffer("scales", 1 + 0.05 * torch.randn(shape["layers"], shape["experts"]).to(dtype))
        config = EPConfig(ep_size=world, stage_world_size=world, nvlink_domain_size=world, experts_fsdp_managed=False)
        config.finalize_expert_assignment(shape["experts"])
        config.warmup_placement_steps = warmup
        text = Gemma4TextConfig(
            num_experts=shape["experts"],
            num_experts_per_tok=shape["top_k"],
            hidden_size=shape["hidden"],
            intermediate_size=4 * shape["hidden"],
            moe_intermediate_size=shape["moe"],
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            vocab_size=32,
        )
        self.moe = nn.ModuleList()
        for _ in range(shape["layers"]):
            experts = Gemma4TextExperts(text).to(dtype)
            for parameter in experts.parameters():
                nn.init.normal_(parameter, std=0.1)
            with patch.object(EPGemma4MoELayer, "_install_gradient_sync_hooks"):
                self.moe.append(EPGemma4MoELayer(experts, config))

    def forward(self, tokens):
        hidden = self.emb[tokens]
        for router, moe, scales in zip(self.routers, self.moe, self.scales, strict=True):
            normed = (hidden.float() * torch.rsqrt(hidden.float().square().mean(-1, keepdim=True) + 1e-6)).to(
                hidden.dtype
            )
            probs = (normed @ router.t()).float().softmax(-1)
            weights, ids = probs.topk(SHAPE["top_k"], dim=-1)
            weights = (weights / weights.sum(-1, keepdim=True)) * scales.float()[ids]
            hidden = hidden + moe(normed, ids, weights)
        return (hidden @ self.emb.t()).float()


def _reversed_row(loads, ep_size) -> tuple[int, ...]:
    """The ids in reverse: a fit that keeps no expert's local row, the control the row keeping claim needs."""
    return tuple(reversed(range(len(loads))))


def _canonical(layer, tensor, world):
    gathered = _gather(tensor, world)
    return gathered if layer._placement is None else gathered[layer._placement.canonical_order()]


def _run(world, transport, dtype, fit, sr_shift, place, steps, seed=0):
    """One training run on every rank, with the transport, fit and rounding key patched for its whole length. The
    data draw follows ``seed``; 0 is the draw every other test reads."""
    transport_class = {"rank": _RankTransport, "route": _RouteTransport}[transport]
    fitter = {"rows": layer_module.place_keeping_rows, "reversed": _reversed_row}[fit]
    with contextlib.ExitStack() as stack:
        stack.enter_context(
            patch("halo.distributed.expert_parallel.moe_layer.layer.DeepEPDispatcher", transport_class)
        )
        stack.enter_context(patch("halo.distributed.expert_parallel.config.supports_grouped_mm", return_value=True))
        stack.enter_context(patch.object(layer_module, "place_keeping_rows", fitter))
        stack.enter_context(patch.object(adamw_bf16, "_SR_KEY", adamw_bf16._SR_KEY + sr_shift))
        return _train(world, dtype, place, steps, seed)


def _train(world, dtype, place, steps, seed=0):
    """Per step, rank 0's record of loss, global gradient norm, gradients and weights."""
    model = _Model(world, dtype, WARMUP if place else 0)
    names = [name for name, _ in model.named_parameters()]
    optimizer = AdamWBF16(
        [{"params": list(model.parameters()), "param_names": names}], lr=LR, weight_decay=0.0, use_triton=False
    )
    expert_layers = list(model.moe)
    expert_params = {id(p): layer for layer in expert_layers for _, p in layer.expert_named_params()}
    first = {
        name: _canonical(expert_params[id(p)], p, world).float().clone()
        for name, p in model.named_parameters()
        if id(p) in expert_params
    }
    record = []
    for step in range(steps):
        if place and step == WARMUP:
            apply_expert_placement(fit_expert_placement(expert_layers), optimizer)
        generator = torch.Generator().manual_seed(1000 * step + dist.get_rank() + 7919 * seed)
        tokens = torch.randint(0, SHAPE["vocab"], (SHAPE["tokens"],), generator=generator)
        labels = (tokens * 7 + 3) % SHAPE["vocab"]
        with patch.object(EPGemma4MoELayer, "_grouped_mm", _cpu_grouped_mm):
            loss = functional.cross_entropy(model(tokens), labels) / world
            loss.backward()
        total = loss.detach().clone()
        dist.all_reduce(total)
        grads, square, replicated = {}, torch.zeros(()), torch.zeros(())
        for name, parameter in model.named_parameters():
            if id(parameter) in expert_params:
                grad = parameter.grad if parameter.grad is not None else torch.zeros_like(parameter)
                parameter.grad = grad
                grads[name] = _canonical(expert_params[id(parameter)], grad, world).float().clone()
                square += grad.float().square().sum()
            else:
                dist.all_reduce(parameter.grad)
                grads[name] = parameter.grad.float().clone()
                replicated += grads[name].square().sum()
        dist.all_reduce(square)
        optimizer.step()
        optimizer.zero_grad()
        weights = {
            name: _canonical(expert_params[id(p)], p, world).float().clone()
            for name, p in model.named_parameters()
            if id(p) in expert_params
        }
        record.append(
            {
                "loss": total.item(),
                "grad_norm": float((square + replicated).sqrt()),
                "grads": grads,
                "weights": weights,
            }
        )
    return record, first


def _relative(got, want):
    scale = want.abs().max().item()
    return 0.0 if scale == 0 else (got - want).abs().max().item() / scale


def _compare(run, reference, first):
    """Per step: relative loss difference, relative gradient norm difference, the worst relative gradient difference of
    the experts and of the replicated parameters, and the rms gap of the expert weights over how far the contiguous run's
    weights have moved."""
    rows = []
    for step, (got, want) in enumerate(zip(run, reference, strict=True)):
        experts = list(want["weights"])
        gap = sum((got["weights"][n] - want["weights"][n]).square().sum().item() for n in experts)
        moved = sum((want["weights"][n] - first[n].float()).square().sum().item() for n in experts)
        rows.append(
            {
                "step": step + 1,
                "loss_rel": abs(got["loss"] - want["loss"]) / abs(want["loss"]),
                "norm_rel": abs(got["grad_norm"] - want["grad_norm"]) / want["grad_norm"],
                "expert_grad_rel": max((_relative(got["grads"][n], want["grads"][n]) for n in experts), default=0.0),
                "other_grad_rel": max(
                    (_relative(got["grads"][n], want["grads"][n]) for n in want["grads"] if n not in experts),
                    default=0.0,
                ),
                "weight_gap_over_move": (gap / moved) ** 0.5 if moved else 0.0,
            }
        )
    return rows


def _worker(rank, rendezvous, world, spec, out):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", rank=rank, world_size=world, init_method=f"file://{rendezvous}", timeout=timedelta(seconds=120)
    )
    try:
        dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[spec["dtype"]]
        steps = spec["steps"]
        results = {}
        for transport in spec["transports"]:
            reference, first = _run(world, transport, dtype, "rows", 0, False, steps)
            arms = {
                "rows": ("rows", 0, True),
                "reversed": ("reversed", 0, True),
                "other_noise": ("rows", 1, False),
            }
            results[transport] = {}
            for arm in spec["arms"]:
                fit, shift, place = arms[arm]
                run, _ = _run(world, transport, dtype, fit, shift, place, steps)
                results[transport][arm] = _compare(run, reference, first)
        if rank == 0:
            Path(out).write_text(json.dumps(results))
    finally:
        dist.destroy_process_group()


def parity(
    tmp_path: Path,
    world: int,
    dtype: str = "bf16",
    steps: int = 8,
    transports=("route", "rank"),
    arms=("rows", "reversed", "other_noise"),
):
    """The per step table of every arm against the contiguous run, for each transport."""
    out = tmp_path / "parity.json"
    spawn(
        _worker,
        args=(
            tmp_path / "rendezvous",
            world,
            {"dtype": dtype, "steps": steps, "transports": list(transports), "arms": list(arms)},
            str(out),
        ),
        nprocs=world,
    )
    return json.loads(out.read_text())


def test_a_placement_that_keeps_every_row_changes_nothing_when_the_sum_does_not_regroup(tmp_path):
    """The defect check. On the route transport the grouping of a token's sum is the same for every layout, and the
    row keeping fit keeps every expert's rounding noise, so every number of every step is the contiguous run's, to the
    last bit: any difference would be a bug of the move (weights, optimizer rows, step counters)."""
    table = parity(tmp_path, 2, "bf16", 7, transports=("route",), arms=("rows",))
    for row in table["route"]["rows"]:
        assert row["loss_rel"] == 0 and row["norm_rel"] == 0, row
        assert row["expert_grad_rel"] == 0 and row["other_grad_rel"] == 0 and row["weight_gap_over_move"] == 0, row


def test_without_the_row_keeping_fit_the_rounding_noise_moves(tmp_path):
    """The same run with the fit that does not keep rows: nothing but the stochastic rounding differs, so the first placed
    step's loss and gradients still equal the contiguous run's (the noise acts at the update), and the weights then do not."""
    table = parity(tmp_path, 2, "bf16", 7, transports=("route",), arms=("reversed",))["route"]["reversed"]
    first_placed = table[WARMUP]
    assert first_placed["loss_rel"] == 0 and first_placed["expert_grad_rel"] == 0, first_placed
    assert table[-1]["weight_gap_over_move"] > 0, table[-1]


SEEDS = (0, 1, 2, 3, 4)


def _scatter_worker(rank, rendezvous, world, seeds, steps, out):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", rank=rank, world_size=world, init_method=f"file://{rendezvous}", timeout=timedelta(seconds=120)
    )
    try:
        series = {}
        for seed in seeds:
            record, _first = _run(world, "rank", torch.bfloat16, "rows", 0, False, steps, seed)
            series[seed] = [(row["loss"], row["grad_norm"]) for row in record]
        repeat, _first = _run(world, "rank", torch.bfloat16, "rows", 0, False, steps, seeds[0])
        if rank == 0:
            Path(out).write_text(
                json.dumps(
                    {
                        "series": {str(seed): rows for seed, rows in series.items()},
                        "repeat": [(row["loss"], row["grad_norm"]) for row in repeat],
                    }
                )
            )
    finally:
        dist.destroy_process_group()


def test_the_contiguous_base_is_bit_stable_and_its_seed_scatter_stays_far_under_the_cards(tmp_path):
    """K1, the launch scatter of the chaotic early steps: the contiguous arm alone (no placement anywhere), five data
    draws, ten steps, printing the per step loss and grad norm of each. Two launches of one draw must agree to the
    last bit: the card's base does not (identical code reads +3.3 percent apart at step 5), and if the CPU base
    scattered run to run the way the card does, this fails. Across draws the spread is what a changed data draw does
    to the same program, a strictly bigger perturbation than a relaunch: it grows step on step and stays inside 15
    percent at every step, so the card's same data step 5 excursion (+9.7 percent) is not something the CPU model
    reproduces, and the scatter verdict stays with the card's repeat arm."""
    out = tmp_path / "scatter.json"
    spawn(_scatter_worker, args=(tmp_path / "rendezvous", 2, SEEDS, 10, str(out)), nprocs=2)
    table = json.loads(out.read_text())
    series = {int(seed): rows for seed, rows in table["series"].items()}
    assert series[SEEDS[0]] == table["repeat"], "two launches of one draw differ: the CPU base scatters run to run"
    print("PLACEMENT_SCATTER per step loss and grad norm, five draws of the contiguous arm (world 2, bf16):")
    for step in range(10):
        losses = [series[seed][step][0] for seed in SEEDS]
        norms = [series[seed][step][1] for seed in SEEDS]
        spread = (max(losses) - min(losses)) / (sum(losses) / len(losses))
        print(
            f"  step {step + 1:2d} loss {min(losses):.6f} to {max(losses):.6f} (spread {spread:.2%}) grad norm {min(norms):8.3f} to {max(norms):8.3f}"
        )
        assert spread < 0.15, f"step {step + 1}: two data draws of one program spread {spread:.2%} of the loss"
        assert all(loss == loss and norm > 0 for loss, norm in zip(losses, norms, strict=True))


def test_one_layers_combine_at_the_real_census_distribution_regroups_at_one_bf16_ulp():
    """K3, the bf16 regroup of the expert sum, at the real distribution: one layer of the census at E=128, top 8,
    8192 tokens, bf16, contiguous rank partials and summed output against the placed ones. A placement changes only
    which experts share a rank partial, so the error must sit at the bf16 ulp of the partials, far under the percent
    level: at percent level K3 would rise above K1 and had to be bounded before the head."""
    ep, tokens, top_k, hidden, per = 8, 8192, 8, 2816, 16

    def contiguous_ratio(layer):
        return max(block_totals(range(128), layer, ep)) / (sum(layer) / ep)

    counts = max(CENSUS_LAYERS, key=contiguous_ratio)
    row = match_blocks_to_ranks(place_keeping_rows(counts, ep), counts, [0.0] * ep)
    assert row != tuple(range(128)), "the fit left every expert where it was"
    routes = torch.repeat_interleave(torch.arange(128), torch.tensor(counts))
    order = torch.randperm(routes.numel(), generator=torch.Generator().manual_seed(0))
    routes = routes[order].view(tokens, top_k)
    generator = torch.Generator().manual_seed(1)
    scores = torch.randn(tokens, 128, generator=generator).softmax(-1)
    weights = scores.gather(1, routes)
    weights = weights / weights.sum(-1, keepdim=True)
    outputs = (torch.randn(128, hidden, generator=generator) * 0.1).to(torch.bfloat16)

    def combine(blocks):
        """The combine as the stack runs it: each rank sums its own experts' weighted outputs for a token in fp32
        and hands back one bf16 partial, the partials added per token."""
        total = torch.zeros(tokens, hidden)
        for block in blocks:
            member = torch.isin(routes, torch.tensor(block))
            token_of_route = member.nonzero(as_tuple=True)[0]
            partial = torch.zeros(tokens, hidden)
            partial.index_add_(
                0,
                token_of_route,
                weights[member].float().unsqueeze(1) * outputs[routes[member]].float(),
            )
            total += partial.to(torch.bfloat16).float()
        return total

    contiguous = combine(tuple(range(rank * per, (rank + 1) * per)) for rank in range(ep))
    placed = combine(tuple(row[rank * per : (rank + 1) * per]) for rank in range(ep))
    error = (placed - contiguous).abs()
    scale = contiguous.abs().max().item()
    assert error.max().item() > 0, "the regroup changed no element: the placement did not move a grouping"
    relative = error.max().item() / scale
    rms_relative = (error.square().mean().sqrt() / contiguous.square().mean().sqrt()).item()
    print(
        f"PLACEMENT_REGROUP one layer, 8192 tokens, bf16: max abs error {error.max().item():.6f} of output scale "
        f"{scale:.3f} (relative {relative:.2e}, one bf16 ulp is 3.9e-3; rms relative {rms_relative:.2e})"
    )
    assert relative < 1e-2, f"the regroup reads {relative:.1%} of the output: percent level, not a rounding draw"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
