#!/usr/bin/env python
"""Time one Inkling 2 full attention layer, forward and backward, with its far keys on FlashAttention-3 against all keys
on FlexAttention, and print the length where the split starts to pay.

    python scripts/profiling/inkling2_far_attention_bench.py
    python scripts/profiling/inkling2_far_attention_bench.py --length 4096 --length 16384 --repeats 9

Each row is one layer of Inkling-2-Mini (24 heads over 8 KV heads of 128, relative extent 1,024, a sink per query) in
bf16 at one length and batch, the call the model makes (``inkling2_relative_flex_attention``) timed with CUDA events:

* ``flex``: every key on FlexAttention, the split off;
* ``split``: near keys on FlexAttention, far keys on FlashAttention-3, merged;
* ``near``: the FlexAttention call of the split layer alone, its window the sliding layers' and its sink rescale the
  sliding layers';
* ``far``: the far kernel's forward and backward over the ``length - extent`` rows;
* ``merge``: what ``split`` holds beyond ``near`` and ``far``, the fp32 passes and launches of the merge.

The last line, ``FAR_BENCH`` and a JSON object, carries the table and the crossover: the smallest benched length, in
extents, from which the split is faster than ``flex`` at every longer length by at least ``--margin``. It is the value
to give ``MIN_LENGTH_IN_EXTENTS`` in ``halo/models/attention/inkling2_far_attention.py``."""

from __future__ import annotations

import argparse
import json
import statistics

import torch

from halo.models.attention import inkling2_far_attention as far
from halo.models.attention import inkling2_relative_flex as flex_module

HEADS, KV_HEADS, WIDTH, EXTENT = 24, 8, 128, 1024
SCALE = WIDTH**-0.5
# (length, batch) of the table: one layer of every length at batch 1 and the kit's 4,096 point at batch 2.
DEFAULT_POINTS = ((2048, 1), (3072, 1), (4096, 1), (8192, 1), (16384, 1), (4096, 2))
_WARMUP = 2


def _inputs(batch: int, length: int, device: torch.device) -> dict[str, torch.Tensor]:
    generator = torch.Generator(device=device).manual_seed(length + batch)

    def randn(*shape):
        return torch.randn(*shape, device=device, dtype=torch.bfloat16, generator=generator)

    return {
        "query": randn(batch, HEADS, length, WIDTH),
        "key": randn(batch, KV_HEADS, length, WIDTH),
        "value": randn(batch, KV_HEADS, length, WIDTH),
        "relative": randn(batch, length, HEADS, EXTENT),
        "sinks": randn(batch, HEADS, length, 1),
        "grad_out": randn(batch, length, HEADS, WIDTH),
    }


def _layer_call(inputs: dict[str, torch.Tensor], sliding_window: int | None):
    """The model's attention call and its backward, the leaves made once so the timed region is the layer's own work."""
    leaves = {name: t.detach().clone().requires_grad_() for name, t in inputs.items() if name != "grad_out"}

    def call() -> None:
        for leaf in leaves.values():
            leaf.grad = None
        out, _ = flex_module.inkling2_relative_flex_attention(
            None,
            leaves["query"],
            leaves["key"],
            leaves["value"],
            None,
            SCALE,
            sliding_window=sliding_window,
            position_bias=leaves["relative"].transpose(1, 2),
            sinks=leaves["sinks"],
        )
        out.backward(inputs["grad_out"])

    return call


def _far_call(inputs: dict[str, torch.Tensor], kernel: far.FarKernel):
    """The far kernel's forward and backward alone, over the shifted views of one layer."""
    query = inputs["query"].transpose(1, 2)[:, EXTENT:]
    key = inputs["key"].transpose(1, 2)[:, : inputs["key"].shape[2] - EXTENT]
    value = inputs["value"].transpose(1, 2)[:, : inputs["value"].shape[2] - EXTENT]
    grad_out = inputs["grad_out"][:, EXTENT:]

    def call() -> None:
        out, lse = kernel.forward(query, key, value, SCALE)
        kernel.backward(grad_out, query, key, value, out, lse, SCALE)

    return call


def _measure(call, repeats: int) -> tuple[float, float]:
    """The median milliseconds of ``repeats`` calls after a warm-up, and the peak GiB the calls held above their start."""
    for _ in range(_WARMUP):
        call()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    times = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        call()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times), (torch.cuda.max_memory_allocated() - base) / 2**30


def _row(length: int, batch: int, kernel: far.FarKernel, repeats: int) -> dict:
    inputs = _inputs(batch, length, torch.device("cuda"))
    previous = far.MIN_LENGTH_IN_EXTENTS
    try:
        far.MIN_LENGTH_IN_EXTENTS = 10**9
        flex_ms, flex_gib = _measure(_layer_call(inputs, None), repeats)
        far.MIN_LENGTH_IN_EXTENTS = 0
        split_ms, split_gib = _measure(_layer_call(inputs, None), repeats)
    finally:
        far.MIN_LENGTH_IN_EXTENTS = previous
    # The near call of the split layer on its own: a sliding layer's window over the same inputs.
    near_ms, _ = _measure(_layer_call(inputs, EXTENT), repeats)
    far_ms, _ = _measure(_far_call(inputs, kernel), repeats)
    row = {
        "length": length,
        "batch": batch,
        "flex_ms": flex_ms,
        "split_ms": split_ms,
        "near_ms": near_ms,
        "far_ms": far_ms,
        "merge_ms": split_ms - near_ms - far_ms,
        "ratio": flex_ms / split_ms,
        "flex_peak_gib": flex_gib,
        "split_peak_gib": split_gib,
    }
    del inputs
    torch.cuda.empty_cache()
    return row


def crossover_extents(rows: list[dict], margin: float) -> int | None:
    """The smallest length in extents, among the batch 1 rows, from which every longer benched length has ``split``
    faster than ``flex`` by ``margin``; None when no length qualifies."""
    singles = sorted((r for r in rows if r["batch"] == 1), key=lambda r: r["length"])
    winning = None
    for row in reversed(singles):
        if row["split_ms"] > row["flex_ms"] * (1 - margin):
            break
        winning = row["length"]
    return None if winning is None else -(-winning // EXTENT)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--length",
        type=int,
        action="append",
        help="a length to time at batch 1, once per length (default 2048, 3072, 4096, 8192, 16384, plus 4096 at batch 2)",
    )
    parser.add_argument("--repeats", type=int, default=7, help="timed calls per measurement")
    parser.add_argument("--margin", type=float, default=0.03, help="the share of flex's time the split must save")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("This bench times CUDA kernels: run it on a GPU machine.")
        return 1
    device = torch.device(f"cuda:{torch.cuda.current_device()}")
    major = torch.cuda.get_device_capability(device)[0]
    kernel = far.resolve_far_kernel(major)
    if kernel is None:
        print(f"No far kernel on {torch.cuda.get_device_name(device)} (SM{major}0): the split cannot run here.")
        return 1
    points = tuple((n, 1) for n in args.length) if args.length else DEFAULT_POINTS
    print(
        f"{torch.cuda.get_device_name(device)} (SM{major}0), {kernel.name}, {HEADS}/{KV_HEADS} heads of {WIDTH}, extent {EXTENT}"
    )
    print(f"{'length':>7} {'batch':>5} {'flex ms':>9} {'split ms':>9} {'ratio':>6} {'near ms':>9} {'far ms':>8} {'merge ms':>9} {'flex GiB':>9} {'split GiB':>10}")  # fmt: skip
    rows = []
    for length, batch in points:
        row = _row(length, batch, kernel, args.repeats)
        rows.append(row)
        print(
            f"{row['length']:>7} {row['batch']:>5} {row['flex_ms']:>9.3f} {row['split_ms']:>9.3f} {row['ratio']:>6.2f} "
            f"{row['near_ms']:>9.3f} {row['far_ms']:>8.3f} {row['merge_ms']:>9.3f} {row['flex_peak_gib']:>9.2f} "
            f"{row['split_peak_gib']:>10.2f}",
            flush=True,
        )
    crossover = crossover_extents(rows, args.margin)
    print(
        f"MIN_LENGTH_IN_EXTENTS = {crossover}"
        if crossover is not None
        else "no benched length clears the margin: leave the split off"
    )
    print("FAR_BENCH " + json.dumps({"device": torch.cuda.get_device_name(device), "rows": rows, "crossover_extents": crossover, "margin": args.margin}))  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
