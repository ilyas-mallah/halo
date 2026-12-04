"""One fp32 sum-of-squares read over gradient shards from all eligible clip buckets."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_TILE = 8192


@triton.jit(do_not_specialize=["num_shards"])
def _grad_norm_partials(
    fp32_base,
    bf16_base,
    table,
    partials,
    num_shards,
    LEVELS: tl.constexpr,
    BLOCK: tl.constexpr,
    MIXED: tl.constexpr,
    BF16_ONLY: tl.constexpr,
    SCALED: tl.constexpr,
):
    tile = tl.program_id(0)
    shard = 0
    for level in tl.static_range(LEVELS - 1, -1, -1):  # pyright: ignore[reportGeneralTypeIssues]
        probe = tl.minimum(shard + (1 << level), num_shards - 1)
        shard = tl.where(tl.load(table + probe) <= tile, probe, shard)
    first = tl.load(table + shard)
    size = tl.load(table + num_shards + shard)
    offset = tl.load(table + 2 * num_shards + shard)
    lane = (tile - first) * BLOCK + tl.arange(0, BLOCK)
    if BF16_ONLY or (MIXED and tl.load(table + 3 * num_shards + shard)):
        values = tl.load(bf16_base + offset + lane, lane < size, other=0.0).to(tl.float32)
    else:
        values = tl.load(fp32_base + offset + lane, lane < size, other=0.0)
    if SCALED:
        divisor = tl.load(table + 4 * num_shards + shard).to(tl.float32)
        values = values * tl.div_rn(1.0, divisor)
    tl.store(partials + tile, tl.sum(values * values, axis=0))


def _norm_plan(
    buckets: dict[str, list[torch.Tensor]],
    divisors: dict[str, int],
) -> tuple[dict[torch.dtype, torch.Tensor], torch.Tensor, dict[str, range]]:
    bases: dict[torch.dtype, torch.Tensor] = {}
    starts, sizes, offsets, bf16, tile_divisors = [], [], [], [], []
    ranges = {}
    tiles = 0
    for name, shards in buckets.items():
        first = tiles
        divisor = divisors.get(name, 1)
        for shard in shards:
            if not shard.numel():
                continue
            base = bases.setdefault(shard.dtype, shard)
            starts.append(tiles)
            sizes.append(shard.numel())
            offsets.append((shard.data_ptr() - base.data_ptr()) // base.element_size())
            bf16.append(int(shard.dtype == torch.bfloat16))
            tile_divisors.append(divisor)
            tiles += (shard.numel() + _TILE - 1) // _TILE
        ranges[name] = range(first, tiles)
    return bases, torch.tensor([starts, sizes, offsets, bf16, tile_divisors], dtype=torch.int64), ranges


def fused_grad_norm_buckets(
    buckets: dict[str, list[torch.Tensor]],
    *,
    device: torch.device,
    divisors: dict[str, int] | None = None,
) -> dict[str, torch.Tensor]:
    """Fuse the memory-intensive read. The caller retains its usual reductions for other bucket layouts."""
    eligible = {
        name: shards
        for name, shards in buckets.items()
        if any(shard.numel() for shard in shards)
        and all(
            shard.device == device
            and shard.is_cuda
            and shard.dtype in (torch.float32, torch.bfloat16)
            and shard.is_contiguous()
            for shard in shards
        )
    }
    if not eligible:
        return {}

    bases, table, ranges = _norm_plan(eligible, divisors or {})
    count = table.shape[1]
    partials = torch.empty(next(reversed(ranges.values())).stop, device=device, dtype=torch.float32)
    table = table.pin_memory().to(device, non_blocking=True)
    unused = next(iter(bases.values()))
    _grad_norm_partials[(partials.numel(),)](
        bases.get(torch.float32, unused),
        bases.get(torch.bfloat16, unused),
        table,
        partials,
        count,
        (count - 1).bit_length(),
        _TILE,
        len(bases) == 2,
        torch.float32 not in bases,
        bool(divisors),
        num_warps=8,  # pyright: ignore[reportCallIssue]
    )
    return {name: partials[span.start : span.stop].sum() for name, span in ranges.items()}
