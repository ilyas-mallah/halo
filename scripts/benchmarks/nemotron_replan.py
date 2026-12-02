"""Which layers E7's greedy planner keeps on Lightning's 52 layers, per sweep point and device, from a table of kept
bytes and recompute time per layer kind. CPU only: it builds a ``StepMemory`` from the table and calls the planner.

    python scripts/benchmarks/nemotron_replan.py --table e12_keep      # E12's keep mode (default table)
    python scripts/benchmarks/nemotron_replan.py --table e12_recompute # E12's recompute mode
    python scripts/benchmarks/nemotron_replan.py --table h100_fused    # E6c's fused block, what E7c priced
    python scripts/benchmarks/nemotron_replan.py --table e7            # E7's table, the unfused scan
    python scripts/benchmarks/nemotron_replan.py --table kinds.json    # {"kib": {...}, "us_per_token": {...}}
    python scripts/benchmarks/nemotron_replan.py --static 30           # static GiB, 37.5 by default

The full-checkpointing step is a flat static plus slope times tokens, so the prediction is that plus the kept
layers' bytes, whichever backward window it is. The slope, the static bytes and the device budgets are the numbers
E7's report (reports/2026-12-01-halo-e7-checkpointing.md) derives them from. Only the 47.4 GiB fully checkpointed
peak at 8,192 tokens is measured, so ``--static`` moves the static figure and the slope the other way.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from halo.models.gradient_checkpointing_plan import (  # noqa: E402
    EP_BUDGET_FRACTION,
    StepMemory,
    kept_layer_bytes,
    predict_peak,
    resolve_kept_layers,
)

GIB = 2**30
KIB = 1024
HIDDEN = 2688
CONFIG = ROOT / "tests" / "common" / "nemotron_h_lightning_config.json"

# The twelve sweep points of nemotron-3.5-lightning-sft-ep8 (rows.yaml): the lengths at batch 1 and at the largest
# batch under the row's 49,152 token cap, as (sequence length, batch).
SWEEP = [(s, b) for s in (1024, 2048, 4096, 8192, 16384, 32768) for b in (1, 49152 // s)]
# Device memory the allocator sees, the memory outside it and the allocated to reserved ratio (E7's budget of about
# 49 GiB on an H100 and 172 GiB on a B300). The B300's 288 GB is its nominal size, about 268 GiB visible. The H200's
# 141 GB reports as 143,771 MiB, the way the H100's 80 GB reports as the 81,559 MiB above.
DEVICES = {"H100": 81559 * 2**20, "H200": 143771 * 2**20, "B300": int(268 * GIB)}
NON_TORCH = 4 * GIB
RESERVED_RATIO = 0.88
# Lightning's EP8 weights and optimizer state per GPU, and the fully checkpointed step above them per token (47.4 GiB
# peak at 8,192 tokens, agent-docs/models/nemotron-h.md), the numbers E7's report uses. Only that total is measured, so
# the static figure is a parameter: moving it moves the slope the other way and leaves the 8,192 token peak alone.
FULL_CKPT_GIB_AT_8192 = 47.4
DEFAULT_STATIC_GIB = 37.5
STATIC_GIB = DEFAULT_STATIC_GIB


def memory_split(static_gib: float) -> tuple[int, float]:
    """Static bytes and the fully checkpointed slope per token they imply, holding the measured 8,192 token peak."""
    static = int(static_gib * GIB)
    return static, (FULL_CKPT_GIB_AT_8192 * GIB - static) / 8192


STATIC, SLOPE = memory_split(DEFAULT_STATIC_GIB)

# Kept bytes per token (KiB) and recompute microseconds per token, by layer kind. e7: E7's report (3070 Ti, E1's scan,
# times from its recompute at 4,096 tokens). fused: the saved bytes of E6c's block, 93.6 KB, for Mamba.
#
# e12_recompute and e12_keep are E12's two modes, the integration choice (reports/2026-12-02-halo-headtohead.md): a
# Mamba layer's whole saved set is 38.63 and 68.88 KiB a token, less the 5.25 KiB layer input that checkpointing holds
# either way. So keeping a Mamba layer costs E6c's 86.2 down to 33.4 or 63.6 KiB a token. `saved_us_per_token` is what
# a kept layer stops paying, which is not quite its recompute: in recompute mode the backward still redoes the conv and
# the chunk states, about 0.04 us a token (0.36 ms a mixer at 8,192 tokens in the block timings, 0.6 ms at 16,384 in
# E12's profile). MoE and attention are E7c's H100 reading in both modes.
TABLES = {
    "e7": {
        "kib": {"mamba": 204.0, "moe": 160.0, "attention": 44.0},
        "us_per_token": {"mamba": 15.6e3 / 4096, "moe": 24.0e3 / 4096, "attention": 8.5e3 / 4096},
    },
    "fused": {
        "kib": {"mamba": 93.572e3 / 1024, "moe": 160.0, "attention": 44.0},
        "us_per_token": {"mamba": 15.6e3 / 4096, "moe": 24.0e3 / 4096, "attention": 8.5e3 / 4096},
    },
    # E6c's fused block as the H100 slice run measured it at 8192x6 (competition/notes/e7/h100-run1): kept bytes beyond
    # the layer input and recompute microseconds per token.
    "h100_fused": {
        "kib": {"mamba": 86.2, "moe": 137.1, "attention": 22.4},
        "us_per_token": {"mamba": 0.213, "moe": 0.50, "attention": 0.19},
    },
    # E2 + E8, the base E12 fused: 85.13 KiB whole less the input.
    "e2e8": {
        "kib": {"mamba": 85.13 - 5.25, "moe": 137.1, "attention": 22.4},
        "us_per_token": {"mamba": 0.213, "moe": 0.50, "attention": 0.19},
    },
    "e12_recompute": {
        "kib": {"mamba": 38.63 - 5.25, "moe": 137.1, "attention": 22.4},
        "us_per_token": {"mamba": 0.213, "moe": 0.50, "attention": 0.19},
        "saved_us_per_token": {"mamba": 0.213 - 0.04, "moe": 0.50, "attention": 0.19},
    },
    "e12_keep": {
        "kib": {"mamba": 68.88 - 5.25, "moe": 137.1, "attention": 22.4},
        "us_per_token": {"mamba": 0.213, "moe": 0.50, "attention": 0.19},
    },
}


def block_types() -> list[str]:
    return json.loads(CONFIG.read_text(encoding="utf-8"))["layers_block_type"]


def budget_bytes(device: str) -> int:
    return int((int(DEVICES[device] * EP_BUDGET_FRACTION) - NON_TORCH) * RESERVED_RATIO)


def table_reading(
    blocks: list[str], table: dict, tokens: int, static: int = STATIC, slope: float = SLOPE
) -> StepMemory:
    """The step a table describes at ``tokens``: flat windows at static plus slope, kept bytes per kind."""
    inputs = HIDDEN * 2 * tokens
    step = static + int(slope * tokens)
    kept = [int(table["kib"][kind] * KIB * tokens) for kind in blocks]
    return StepMemory(
        peak=step,
        head_phase_peak=step,
        layer_backward_peaks=tuple(step for _ in blocks),
        optimizer_peak=static,
        layer_recompute_bytes=tuple(k + inputs for k in kept),
        layer_recompute_us=tuple(int(table["us_per_token"][kind] * tokens) for kind in blocks),
        layer_input_bytes=inputs,
        reserved_peak=int(step / RESERVED_RATIO),
        non_torch_bytes=NON_TORCH,
        static_bytes=static,
        tokens=tokens,
    )


def replan(table: dict, device: str, seq: int, batch: int, slope: float = SLOPE, static: int = STATIC) -> dict:
    blocks = block_types()
    tokens = seq * batch
    reading = table_reading(blocks, table, tokens, static=static, slope=slope)
    budget = budget_bytes(device)
    kept, predicted = resolve_kept_layers(reading, budget, len(blocks))
    # What a kept layer stops paying; a mode that still recomputes part of the layer sets its own map.
    saved_table = table.get("saved_us_per_token", table["us_per_token"])
    saved_us = sum(saved_table[blocks[i]] * tokens for i in kept)
    return {
        "point": f"{seq}x{batch}",
        "tokens": tokens,
        "device": device,
        "budget_gib": budget / GIB,
        "full_ckpt_gib": predict_peak(reading, frozenset()) / GIB,
        "kept": sorted(kept),
        "kept_by_kind": {k: sum(blocks[i] == k for i in kept) for k in sorted(set(blocks))},
        "predicted_gib": predicted / GIB,
        "extra_gib": (predicted - predict_peak(reading, frozenset())) / GIB,
        "recompute_saved_ms": saved_us / 1000,
        "recompute_all_ms": sum(reading.layer_recompute_us) / 1000,
        "all_kept_gib": sum(kept_layer_bytes(reading, i) for i in range(len(blocks))) / GIB,
    }


def load_table(name: str) -> dict:
    return TABLES[name] if name in TABLES else json.loads(Path(name).read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--table", default="e12_keep")
    parser.add_argument(
        "--static",
        type=float,
        default=DEFAULT_STATIC_GIB,
        help="static GiB, the fully checkpointed anchor moves the slope",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    table = load_table(args.table)
    static, slope = memory_split(args.static)
    rows = [replan(table, dev, s, b, slope=slope, static=static) for dev in DEVICES for s, b in SWEEP]
    if args.json:
        print(json.dumps(rows, indent=1))
        return
    print("| Device | Point | Tokens | Budget GiB | Full ckpt GiB | Kept (mamba/moe/attn) | Predicted GiB |")
    print("|---|---|---:|---:|---:|---|---:|")
    for r in rows:
        k = r["kept_by_kind"]
        print(
            f"| {r['device']} | {r['point']} | {r['tokens']} | {r['budget_gib']:.1f} | {r['full_ckpt_gib']:.1f} | "
            f"{k['mamba']}/{k['moe']}/{k['attention']} | {r['predicted_gib']:.1f} |"
        )


if __name__ == "__main__":
    main()
