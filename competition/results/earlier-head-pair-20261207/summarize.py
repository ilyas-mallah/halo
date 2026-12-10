#!/usr/bin/env python3
"""Recompute the numbers of README.md from the three recording.json files next to this script (no repository imports)."""
import json
import pathlib

here = pathlib.Path(__file__).parent
runs = {name: json.loads((here / f"{name}-recording.json").read_text()) for name in ("base", "head", "head-liger-norm")}
base_mean = None
for name, rec in runs.items():
    losses = rec["losses"]
    mean = sum(losses[1:]) / len(losses[1:])  # the kit's window: steps 2 to 100
    base_mean = mean if base_mean is None else base_mean
    floor = 0.005 * abs(base_mean)
    print(
        f"{name:16s} samples/s/GPU {rec['samples_per_second_per_gpu']:.4f}  step {8 / rec['samples_per_second_per_gpu']:.3f} s  "
        f"peak allocated {rec['peak_mem_allocated_gib']:.2f} GiB  step 1 loss {losses[0]:.6f}  "
        f"loss_mean {mean:.6f}  gap {mean - base_mean:+.6f} = {abs(mean - base_mean) / floor * 100:.0f} percent of the floor {floor:.6f}"
    )
rate = {name: rec["samples_per_second_per_gpu"] for name, rec in runs.items()}
print(f"head / base {rate['head'] / rate['base']:.3f}x   liger-norm head / base {rate['head-liger-norm'] / rate['base']:.3f}x"
      f"   native norm / liger norm {rate['head'] / rate['head-liger-norm']:.3f}x")
