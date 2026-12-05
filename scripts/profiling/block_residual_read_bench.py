#!/usr/bin/env python
"""Time Inkling 2's block residual read, forward and backward, on the eager chain, the three-query fused kernel
(``halo/kernels/block_residual.py``) and the one-program-per-token kernel (``halo/kernels/block_residual_read.py``).

    python scripts/profiling/block_residual_read_bench.py
    python scripts/profiling/block_residual_read_bench.py --positions 4096 --slots 5 --queries 1 --repeats 21

Each row is one read at Inkling-2-Mini's width (2304) with the finished blocks in bf16 over an fp32 partial state, as the
decoder hands them, timed with CUDA events: ``eager`` is the chain the head runs for a one query read (cat, fp32 cast, the
fused unweighted norm, two matmuls, softmax), ``old`` the three-query kernel, ``new`` the closed form kernel. A row also
carries the peak memory above the inputs of one forward and backward and the new kernel's error against the eager chain,
which a timing is not reported without. The ``deferred`` arm (one query) is the new kernel with its feature reduction
done once after the tile loop. A second table sweeps the new kernel's tokens per backward program, warps and that
setting at the lead point. The last line, ``BLOCK_READ_BENCH`` and a JSON object, carries both tables and the decision
figures: the new kernel's speed over eager at the lead point and the slowest ratio over the whole table. ``total`` is a
forward and a backward, ``checkpointed`` adds the no-grad forward a checkpointed layer runs first."""

from __future__ import annotations

import argparse
import itertools
import json
import statistics

import torch
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual

from halo.kernels import block_residual_read
from halo.kernels.block_residual import fused_block_attention_residual
from halo.kernels.block_residual_read import fused_block_residual_read
from halo.models.families.inkling2 import apply_inkling2_patches

HIDDEN = 2304
DEFAULT_POSITIONS = (1024, 2048, 4096, 8192)
# Slots are the finished blocks plus the partial state: 2, 5 and 9 slots are the first, a middle and the last read.
# One query is every sublayer's input, three the full layers' (the old kernel's), four Mini's message read.
DEFAULT_SLOTS_BY_QUERIES = {1: (2, 5, 9), 3: (5,), 4: (5, 9)}
LEAD_POINT = {"positions": 4096, "slots": 5, "queries": 1}
_WARMUP = 3
_GIB = 2**30
# The new kernel's forward against the eager chain, in relative Frobenius norm; a faster wrong kernel reports no time.
_PARITY = 1e-5


def _eager(module, block_states, partial, query):
    stacked = torch.cat([block_states, partial.unsqueeze(-2)], dim=-2).float()
    stacked = module.norm(stacked)
    queries = query.float().view(-1, stacked.shape[-1])
    weights = (stacked @ queries.T * stacked.shape[-1] ** -0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked


def _old(module, block_states, partial, query):
    return torch.stack(fused_block_attention_residual(block_states, partial, query.view(-1, query.shape[-1])), dim=-2)


def _new(module, block_states, partial, query):
    return fused_block_residual_read(block_states, partial, query)


def _deferred(module, block_states, partial, query):
    """The new kernel with its feature reduction deferred past the tile loop, one query only; the backward follows the
    forward's setting."""
    block_residual_read._DEFERRED_REDUCTION = True
    try:
        return fused_block_residual_read(block_states, partial, query)
    finally:
        block_residual_read._DEFERRED_REDUCTION = False


ARMS = {"eager": _eager, "old": _old, "new": _new, "deferred": _deferred}


def _inputs(positions: int, slots: int, queries: int, device: torch.device):
    generator = torch.Generator(device=device).manual_seed(positions + 10 * slots + queries)
    block_states = torch.randn(positions, slots - 1, HIDDEN, device=device, dtype=torch.bfloat16, generator=generator)
    partial = torch.randn(positions, HIDDEN, device=device, generator=generator)
    query = torch.randn(queries, HIDDEN, device=device, generator=generator)
    grad = torch.randn(positions, queries, HIDDEN, device=device, generator=generator)
    return block_states, partial, query, grad


def _time_arm(arm, module, tensors, grad, repeats: int) -> tuple[float, float, float, float]:
    """Median no-grad forward, forward, backward and peak memory above the inputs of one arm. A checkpointed layer runs all
    three calls, so the no-grad forward is timed on its own."""
    leaves = [tensor.detach().clone().requires_grad_() for tensor in tensors]
    nograd_ms, forward_ms, backward_ms = [], [], []
    peak = 0.0
    for step in range(_WARMUP + repeats):
        for leaf in leaves:
            leaf.grad = None
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        first, start, middle, end = (torch.cuda.Event(enable_timing=True) for _ in range(4))
        first.record()
        with torch.no_grad():
            arm(module, *leaves)
        start.record()
        out = arm(module, *leaves)
        middle.record()
        out.backward(grad)
        end.record()
        torch.cuda.synchronize()
        if step >= _WARMUP:
            nograd_ms.append(first.elapsed_time(start))
            forward_ms.append(start.elapsed_time(middle))
            backward_ms.append(middle.elapsed_time(end))
            peak = (torch.cuda.max_memory_allocated() - base) / _GIB
    return statistics.median(nograd_ms), statistics.median(forward_ms), statistics.median(backward_ms), peak


def _parity(module, tensors, arm=_new) -> float:
    reference = _eager(module, *tensors)
    got = arm(module, *tensors)
    return ((got.double() - reference.double()).norm() / reference.double().norm()).item()


def _row(module, positions: int, slots: int, queries: int, repeats: int, device) -> dict:
    block_states, partial, query, grad = _inputs(positions, slots, queries, device)
    tensors = (block_states, partial, query)
    row: dict = {"positions": positions, "slots": slots, "queries": queries}
    row["error"] = _parity(module, tensors)
    if row["error"] > _PARITY:
        raise AssertionError(f"the new kernel differs from the eager chain by {row['error']:.2e} at {row}")
    arms = [name for name in ARMS if name != "deferred" or queries == 1]
    if queries == 1 and _parity(module, tensors, _deferred) > _PARITY:
        raise AssertionError(f"the deferred kernel differs from the eager chain at {row}")
    for name in arms:
        nograd, forward, backward, peak = _time_arm(ARMS[name], module, tensors, grad, repeats)
        row[name] = {
            "nograd_ms": nograd,
            "forward_ms": forward,
            "backward_ms": backward,
            "total_ms": forward + backward,
            "checkpointed_ms": nograd + forward + backward,
            "peak_gib": peak,
        }
    row["speed_over_eager"] = row["eager"]["total_ms"] / row["new"]["total_ms"]
    if "deferred" in row:
        row["deferred_speed_over_eager"] = row["eager"]["total_ms"] / row["deferred"]["total_ms"]
    row["checkpointed_speed_over_eager"] = row["eager"]["checkpointed_ms"] / row["new"]["checkpointed_ms"]
    return row


def _sweep(module, repeats: int, device) -> list[dict]:
    """The new kernel's backward tokens, warps (1, 2, 4 and 8) and deferred reduction at the lead point; it reads
    them from its module.
    Loop unroll and tile size stay at their defaults, which the probe found within 5 percent of every other setting."""
    point = LEAD_POINT
    block_states, partial, query, grad = _inputs(point["positions"], point["slots"], point["queries"], device)
    tensors = (block_states, partial, query)
    names = ("_BACKWARD_TOKENS", "_NUM_WARPS", "_UNROLL", "_TILE_ELEMENTS", "_DEFERRED_REDUCTION")
    saved = [getattr(block_residual_read, name) for name in names]
    rows = []
    try:
        for settings in itertools.product((1, 2), (1, 2, 4, 8), (3,), (4096,), (False, True)):
            for name, value in zip(names, settings, strict=True):
                setattr(block_residual_read, name, value)
            _, forward, backward, peak = _time_arm(_new, module, tensors, grad, repeats)
            rows.append(
                {
                    **{name.strip("_").lower(): value for name, value in zip(names, settings, strict=True)},
                    "forward_ms": forward,
                    "backward_ms": backward,
                    "total_ms": forward + backward,
                    "peak_gib": peak,
                }
            )
    finally:
        for name, value in zip(names, saved, strict=True):
            setattr(block_residual_read, name, value)
    return rows


def _print_row(row: dict) -> None:
    cells = " ".join(
        f"{name} {row[name]['forward_ms']:.3f}+{row[name]['backward_ms']:.3f} ms {row[name]['peak_gib']:.2f} GiB"
        for name in ARMS
        if name in row
    )
    print(
        f"P={row['positions']} N={row['slots']} Q={row['queries']}: {cells}, new {row['speed_over_eager']:.2f}x eager "
        f"({row['checkpointed_speed_over_eager']:.2f}x checkpointed), error {row['error']:.1e}",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--positions", type=int, action="append", help="positions of a row, repeatable")
    parser.add_argument(
        "--slots", type=int, action="append", help="finished blocks plus the partial state, repeatable"
    )
    parser.add_argument("--queries", type=int, action="append", help="queries of a row, repeatable")
    parser.add_argument("--repeats", type=int, default=15, help="timed calls per measurement")
    parser.add_argument("--no-sweep", action="store_true", help="skip the tile settings table")
    args = parser.parse_args()
    positions_list = tuple(args.positions or DEFAULT_POSITIONS)
    queries_list = tuple(args.queries or DEFAULT_SLOTS_BY_QUERIES)

    device = torch.device("cuda")
    apply_inkling2_patches()
    module = Inkling2BlockAttentionResidual(
        type("Config", (), {"hidden_size": HIDDEN, "_attn_implementation": "eager"})(), num_queries=1
    ).to(device)
    rows = []
    for queries in queries_list:
        for slots in args.slots or DEFAULT_SLOTS_BY_QUERIES.get(queries, DEFAULT_SLOTS_BY_QUERIES[1]):
            for positions in positions_list:
                row = _row(module, positions, slots, queries, args.repeats, device)
                rows.append(row)
                _print_row(row)
    sweep = [] if args.no_sweep else _sweep(module, args.repeats, device)
    for entry in sweep:
        print(f"sweep {entry}", flush=True)
    lead = next((row for row in rows if all(row[key] == value for key, value in LEAD_POINT.items())), None)
    one_query = [row for row in rows if row["queries"] == 1]
    summary = {
        "lead_speed_over_eager": lead["speed_over_eager"] if lead else None,
        "lead_checkpointed_speed_over_eager": lead["checkpointed_speed_over_eager"] if lead else None,
        "slowest_one_query_speed": min(row["speed_over_eager"] for row in one_query) if one_query else None,
        "slowest_one_query_checkpointed_speed": (
            min(row["checkpointed_speed_over_eager"] for row in one_query) if one_query else None
        ),
        "lead_deferred_speed_over_eager": lead.get("deferred_speed_over_eager") if lead else None,
        "worst_peak_over_eager": max(row["new"]["peak_gib"] - row["eager"]["peak_gib"] for row in rows),
    }
    print(
        "BLOCK_READ_BENCH "
        + json.dumps({"device": torch.cuda.get_device_name(device), "rows": rows, "sweep": sweep, "summary": summary})
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
