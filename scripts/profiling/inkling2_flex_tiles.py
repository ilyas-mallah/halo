#!/usr/bin/env python
"""Sweep Inkling 2's FlexAttention backward tiles per attention signature and print the table entry to paste.

`halo/models/attention/inkling2_relative_flex.py` pins one backward tiling for every signature and every device. The
tiles a signature wants depend on its head count, head width, relative extent and the device's shared memory, so this
sweeps them where they are measured: one process, one signature at a time, forward and backward timed together against
the pinned tiles as the baseline. The winner is printed as the `(major, _WarmupCall(...)): {...},` line the module's
`_MEASURED_KERNEL_OPTIONS` table takes, which the load-time warm-up then compiles and a device that cannot hold it
demotes to the pinned tiles.

CUDA only: the block mask the model builds, the bias and the sink planes are all measured at their model shapes.

    python scripts/profiling/inkling2_flex_tiles.py                        # Mini's two signatures at 4,096 tokens
    python scripts/profiling/inkling2_flex_tiles.py --extent 1024 --extent 32768 --length 8192
"""

from __future__ import annotations

import argparse
import itertools

import torch
from torch.nn.attention.flex_attention import AuxRequest, flex_attention
from triton.runtime.errors import OutOfResources

# The model's own score_mod and block mask, not copies of them: the sweep times what a step runs.
from halo.models.attention.inkling2_relative_flex import (
    _PINNED_KERNEL_OPTIONS,
    _relative_score_mod,
    _row_block_masks,
)

# The tiles a sweep may choose between: what the pinned dict holds, the inductor defaults, and the steps between. A
# pair the kernel's own static assertions refuse (``BLOCK_N1 % BLOCK_M1``, ``BLOCK_M2 % BLOCK_N2``) is skipped.
_BLOCKS = (32, 64, 128)
_STAGES = (1, 3, 4)
_WARPS = (4, 8)

# Forward and backward of one arm, after a warm-up of the same, warmed and timed exactly as a step runs them.
_WARMUP = 2
_REPEATS = 5


def _candidates() -> list[dict[str, int]]:
    """Every tiling the sweep times, the pinned one first so the baseline's own number is in the same list."""
    grid = (
        {"BLOCK_M1": m1, "BLOCK_N1": n1, "BLOCK_M2": n1, "BLOCK_N2": m1, "num_stages": stages, "num_warps": warps}
        for m1, n1, stages, warps in itertools.product(_BLOCKS, _BLOCKS, _STAGES, _WARPS)
        if n1 % m1 == 0
    )
    return [dict(_PINNED_KERNEL_OPTIONS), *(tiles for tiles in grid if tiles != _PINNED_KERNEL_OPTIONS)]


def _planes(heads: int, kv_heads: int, head_dim: int, extent: int, length: int, device: torch.device, dtype):
    """One row's query, key and value at ``length``, their relative logits in the compact layout the patch emits, and
    the sink column, all requiring grad so the backward is timed with the forward."""
    zeros = lambda *shape: torch.zeros(shape, device=device, dtype=dtype, requires_grad=True)  # noqa: E731
    query = zeros(1, heads, length, head_dim)
    key = zeros(1, kv_heads, length, head_dim)
    value = zeros(1, kv_heads, length, head_dim)
    position_bias = zeros(1, length, heads, extent).transpose(1, 2)
    sinks = zeros(1, heads, length, 1)
    return query, key, value, position_bias, sinks


def _step(query, key, value, position_bias, sinks, block_mask, scale: float, tiles: dict[str, int]) -> None:
    out, _ = flex_attention(
        query,
        key,
        value,
        score_mod=_relative_score_mod(position_bias),
        block_mask=block_mask,
        scale=scale,
        enable_gqa=query.shape[1] != key.shape[1],
        return_aux=AuxRequest(lse=True),
        kernel_options=tiles,
    )
    out.sum().backward()


def _milliseconds(arm, warmup: int, repeats: int) -> float:
    """The median of ``repeats`` forward-and-backward pairs on one arm, in milliseconds."""
    for _ in range(warmup):
        arm()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        arm()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return sorted(times)[len(times) // 2]


def _sweep(heads: int, kv_heads: int, head_dim: int, extent: int, length: int, device, dtype) -> dict | None:
    """The fastest tiling that compiles for this signature, or None when only the pinned one did."""
    query, key, value, position_bias, sinks = _planes(heads, kv_heads, head_dim, extent, length, device, dtype)
    scale = head_dim**-0.5
    # The mask the model builds for a single document, at the length being timed.
    (block_mask,) = _row_block_masks(torch.arange(length, device=device).unsqueeze(0), None, None, 1, length)
    best: tuple[float, dict[str, int]] | None = None
    for tiles in _candidates():
        try:
            millis = _milliseconds(
                lambda tiles=tiles: _step(query, key, value, position_bias, sinks, block_mask, scale, tiles),
                _WARMUP,
                _REPEATS,
            )
        except OutOfResources as refusal:
            print(f"  {tiles} refused: {refusal}")
            continue
        print(f"  {millis:8.3f} ms  {tiles}")
        if best is None or millis < best[0]:
            best = (millis, tiles)
    if best is None or best[1] == _PINNED_KERNEL_OPTIONS:
        return None
    return best[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--heads", type=int, default=24, help="query heads of the signature (Inkling-2-Mini: 24)")
    parser.add_argument("--kv-heads", type=int, default=8, help="key and value heads (Mini: 8)")
    parser.add_argument("--head-dim", type=int, default=128, help="head width (Mini: 128)")
    parser.add_argument(
        "--extent",
        type=int,
        action="append",
        help="a relative extent to sweep, once per signature: Mini's sliding layer is 1024. Default: 1024 and 32768",
    )
    parser.add_argument("--length", type=int, default=4096, help="row length to time at (default 4096, one H200 step)")
    parser.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16"), help="the row's dtype")
    parser.add_argument("--repeats", type=int, default=_REPEATS, help="timed pairs per arm")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("This sweep times CUDA kernels: run it on a GPU machine.")
        return 1
    device = torch.device(f"cuda:{torch.cuda.current_device()}")
    dtype = getattr(torch, args.dtype)
    major = torch.cuda.get_device_capability(device)[0]
    length = max(args.length, 129)  # past one FlexAttention tile, so the block layout is not a special case
    scaling = args.head_dim**-0.5
    print(f"{torch.cuda.get_device_name(device)} (major {major}), {length} tokens, {args.dtype}")
    for extent in args.extent or (1024, 32768):
        signature = f"_WarmupCall({args.heads}, {args.kv_heads}, {args.head_dim}, {extent}, {scaling!r})"
        print(f"\n{signature}: pinned {_PINNED_KERNEL_OPTIONS}")
        winner = _sweep(args.heads, args.kv_heads, args.head_dim, extent, length, device, dtype)
        if winner is None:
            print("  the pinned tiles win: no entry for this signature")
        else:
            # The line to paste into `_MEASURED_KERNEL_OPTIONS`.
            print(f"\n    ({major}, {signature}): {winner},")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
