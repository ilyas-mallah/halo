#!/usr/bin/env python3
"""Fit check for the gpt-oss-20b-sft-ep8 head at every point the judged sweep resolves, on CPU.

Two predictors the code already ships price each point: the placement gate
(``halo.distributed.expert_parallel.placement.placement_memory_plan``, whose bound is the row's own line in the tokens
a rank trains plus the allocator's share of the card) admits or refuses the shape, and the checkpoint-plan predictor
(``halo.models.gradient_checkpointing_plan``) prices a recompute policy from one fully checkpointed step. Nothing here
runs a kernel: the inputs are the per-point peak allocated readings of the placement runs and the row's own measured
growth of peak against tokens per rank, and every assumption is named where it is made.

    .venv/bin/python scripts/benchmarks/gptoss_fit_check.py --perpoint <perpoint.json>

``--perpoint`` holds the runs ``gptoss-ep8-placement-p1-<stamp>`` (ten points, three repeats a side) as the kit's
``compare.py report --json`` writes them, under the key ``points``: ``key``, ``base_fits``, ``head_fits``,
``fit_problems``, ``base_peak_allocated_gib`` and ``head_peak_allocated_gib``. The sweep's ten shapes are the row's
six lengths at batch 1 and at the largest batch the base resolved on eight H200s, so a point's tokens a rank is
``seq * batch``.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

from halo.distributed.expert_parallel import placement
from halo.models.gradient_checkpointing_plan import StepMemory, plan_budget_bytes, predict_peak, resolve_policy

GIB = 1024**3
# The 8x H200 node's reported total, 143,771 MiB, the reading the repo's own device probe records and the placement
# gate test uses. The gate's limit is 95 percent of it, 133.38 GiB.
CARD = 143771 * 1024**2
VOCAB, HIDDEN, LAYERS = 201088, 2880, 24
# The row's judged sweep on eight H200s: every length at batch 1, and the largest batch the base's own search resolved
# (six probes, 1 2 4 8 6 5 at 4,096). 32,768 resolves to batch 1 and fits on neither side.
JUDGED_POINTS = (
    (1024, 1),
    (1024, 16),
    (2048, 1),
    (2048, 8),
    (4096, 1),
    (4096, 5),
    (8192, 1),
    (8192, 2),
    (16384, 1),
    (32768, 1),
)
# The placement run whose readings price the points: base is the stock contiguous layout with the scoped cross entropy,
# head is the same row with per-layer expert placement on. Neither carries the fused head or the gather, which is why
# the plane the fused head does not build is taken off below.
PLACEMENT_RUN = "gptoss-ep8-placement-p1-"


def plane_bytes(tokens: int) -> int:
    """What the fused head does not hold against the scoped cross entropy: the ``[rows, V]`` bf16 logits plane, less
    the fused head's own transient, one chunk of bf16 logits sized by the kernel's planner (``inc_factor =
    ceil(V / (8 * H))``, ``inc_factor`` rows a chunk, rounded up to a power of two and capped at the row count).

    The factor of 2 bytes a logit and nothing for the fp32 upcast is the head-level pair's own reading: at 16,384 rows
    the plane-and-scoped-CE arm peaked at 8.53 GiB and the fused kernel at 3.13 GiB, so the fused head returns 5.4 GiB
    against the 6.14 GiB plane less its 0.77 GiB chunk here (``gptoss-stack-mini-hf``, arms 03 and 04)."""
    chunk_rows = min(tokens, max(1024, 2 ** math.ceil(math.log2(math.ceil(tokens / 9)))))
    return (tokens - chunk_rows) * VOCAB * 2


def growth_giB(points: dict[tuple[int, int], dict]) -> float:
    """The row's measured growth of peak allocated against tokens a rank, in GiB a 1,024 tokens: a least-squares fit
    over the batch-1 points of the placement run's base side, which sit at 1,024, 2,048, 4,096, 8,192 and 16,384
    tokens and give one slope to within 1 percent. It carries the row's activations and the plane the base holds."""
    batch_one = [
        (width * rows, record["base_peak_allocated_gib"])
        for (width, rows), record in points.items()
        if rows == 1 and record["base_peak_allocated_gib"] is not None
    ]
    if len(batch_one) < 2:
        raise SystemExit("the per-point file holds too few batch-1 base peaks to fit the row's growth")
    mean_tokens = sum(tokens for tokens, _ in batch_one) / len(batch_one)
    mean_peak = sum(peak for _, peak in batch_one) / len(batch_one)
    covariance = sum((tokens - mean_tokens) * (peak - mean_peak) for tokens, peak in batch_one)
    variance = sum((tokens - mean_tokens) ** 2 for tokens, _ in batch_one)
    return covariance / variance * 1024


def layer_saved_giB(growth: float) -> float:
    """One layer's saved set net of its own input, in GiB a 1,024 tokens: the measured growth less the plane the base
    holds (2 bytes a token over 201,088 of them) over 24 layers, less the ``[rows, H]`` bf16 input a checkpoint
    keeps."""
    return (growth - VOCAB * 2 * 1024 / GIB) / LAYERS - HIDDEN * 2 * 1024 / GIB


def checkpointed_step(peak_giB: float, tokens: int, growth: float) -> StepMemory:
    """The reading a fully checkpointed step of this shape would leave, built from the measured uncheckpointed peak:
    every layer's saved set net of its input comes out, and :func:`predict_peak` adds back the layers a policy keeps
    (``peak + (24 - checkpointed) * recompute``, which is this peak again at no checkpointing). ``reserved_peak``
    stands at the peak, the plan's best case: the placement run's reserve ran up to 22 GiB above its allocated peak,
    and a real reading would lower :func:`plan_budget_bytes` by that ratio."""
    saved = layer_saved_giB(growth) * tokens / 1024
    input_bytes = HIDDEN * 2 * tokens
    fully_checkpointed = int((peak_giB - LAYERS * saved) * GIB)
    return StepMemory(
        peak=fully_checkpointed,
        head_phase_peak=fully_checkpointed,
        backward_peak=fully_checkpointed,
        layer_recompute_bytes=int(saved * GIB) + input_bytes,
        layer_input_bytes=input_bytes,
        reserved_peak=fully_checkpointed,
        non_torch_bytes=0,
    )


def _placement_points(runs: dict) -> list[dict]:
    """The placement run's per-point records, whatever stamp its key carries."""
    keys = [key for key in runs if key.startswith(PLACEMENT_RUN)]
    if len(keys) != 1:
        raise SystemExit(f"the per-point file holds {len(keys)} runs named {PLACEMENT_RUN}*, not one")
    return runs[keys[0]]["points"]


def _by_shape(points: list[dict]) -> dict[tuple[int, int], dict]:
    return {(int(record["key"].split("x")[0]), int(record["key"].split("x")[1])): record for record in points}


def _fit_label(record: dict | None, side: str) -> str:
    if record is None:
        return "not measured"
    if record[f"{side}_fits"]:
        return "yes, 3 of 3"
    for problem in record.get("fit_problems", ()):
        found = re.match(rf"the {side} fits in (\d+) of (\d+) repeats", problem)
        if found:
            return f"partial, {found.group(1)} of {found.group(2)}"
    return "no, 0 of 3"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--perpoint", required=True, help="the placement run's per-point fits, as compare.py writes them"
    )
    args = parser.parse_args()
    runs = json.loads(Path(args.perpoint).read_text())
    points = _by_shape(_placement_points(runs))
    growth = growth_giB(points)
    saved = layer_saved_giB(growth)
    print(f"row growth {growth:.2f} GiB a 1,024 tokens a rank; one layer's saved set {saved:.3f} GiB there")
    print()
    print(
        "| point | tokens a rank | base fit (measured) | head fit (measured, placement) "
        "| gate on the fused head | head path | head peak modeled GiB | under the 133.38 GiB line "
        "| plan rung | peak under that rung GiB | peak with every layer checkpointed GiB |"
    )
    print("|---|---:|---|---|---|---|---:|---|---:|---:|---:|")
    for width, rows in JUDGED_POINTS:
        tokens = width * rows
        record = points.get((width, rows))
        admitted, predicted, limit = placement.placement_memory_plan(width, rows, CARD, 0, 0, 0, fused_head=True)
        # Which measured side the fused head starts from: an admitted shape still runs placement, a refused one falls
        # back to the contiguous layout, so the gate's refusal is what picks the reading.
        start = None
        if record is not None:
            start = record["head_peak_allocated_gib"] if admitted else record["base_peak_allocated_gib"]
        modeled = None if start is None else start - plane_bytes(tokens) / GIB
        inside = "" if modeled is None else ("yes" if modeled < limit / GIB else "no")
        if modeled is None:
            rung = peak_under = every_layer = "n/a"
        else:
            step = checkpointed_step(modeled, tokens, growth)
            budget = plan_budget_bytes(step, CARD, ep_group_size=8)
            policy, rung_peak = resolve_policy(step, LAYERS, budget)
            rung = "off" if policy == 0 else f"k={policy}"
            peak_under = f"{rung_peak / GIB:.1f} of {budget / GIB:.1f}"
            every_layer = f"{predict_peak(step, LAYERS, 1) / GIB:.1f}"
        print(
            f"| {width}x{rows} | {tokens:,} | {_fit_label(record, 'base')} | {_fit_label(record, 'head')} "
            f"| {'admit' if admitted else 'refuse'} ({predicted / GIB:.1f} of {limit / GIB:.2f}) "
            f"| {'placement' if admitted else 'contiguous'} "
            f"| {'n/a' if modeled is None else f'{modeled:.1f}'} | {inside} "
            f"| {rung} | {peak_under} | {every_layer} |"
        )
    print()
    print("Modeled head peak: the measured side's peak allocated less the bf16 logits plane the fused head does not")
    print("build, plus nothing else. The base fit column is the void that decides a point: a side that fits in some")
    print("repeats only fails it (scripts/benchmarks/reference/judging.py:514-518), and a head that fails a point the")
    print("base fits fails it too (:591). The plan columns price the kit's own checkpoint policy from the measured")
    print("peak at that shape; its budget is the plan's 75 percent EP share of the device with nothing outside the")
    print("allocator, so a real reserve reading moves it down.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
