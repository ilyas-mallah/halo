"""The grouped grad-norm launch read against per-shard torch sums: the shard table (a shard can sit before the launch's
base, or off the 16-byte boundary), the program arithmetic either side of a block and a program, and a group past one
launch's width. Runs on whatever device Triton runs, on CPU with ``TRITON_INTERPRET=1`` set before Triton is imported.
"""

import math

import torch

from halo.kernels.grad_norm import (
    _BLOCK_SIZE,
    _BLOCKS_PER_PROGRAM,
    MAX_SHARDS_PER_LAUNCH,
    _launch_chunks,
    _launch_plan,
    _shards_norm_sq,
)

_PER_PROGRAM = _BLOCK_SIZE * _BLOCKS_PER_PROGRAM
# Element counts per case: an empty shard (its launch takes none), a sub-block one, a block and a program boundary
# either side, a shard of three programs, and more shards than one launch takes.
CASE = (
    (torch.bfloat16, True, (0, 1, 1023, 1024, 1025, _PER_PROGRAM - 1, _PER_PROGRAM, _PER_PROGRAM + 1)),
    (torch.bfloat16, False, (1025, 4099, _PER_PROGRAM + 7)),
    (torch.float32, True, (1024, 4096, 3 * _PER_PROGRAM + 3)),
    (torch.float32, False, (_BLOCK_SIZE, 2 * _BLOCK_SIZE + 5)),
    (torch.bfloat16, True, (8,) * (MAX_SHARDS_PER_LAUNCH.value + 45)),
)
# The comparison is fp32 against a float64 sum over the programs a group splits into.
_TOLERANCE = 1e-5


def _packed(counts, dtype, aligned: bool, device: str) -> list[torch.Tensor]:
    """``counts`` as views of one buffer, placed back to front so every shard but the one the launch is based on sits
    before that base (a negative offset), on the 16-byte boundary or with the base one element past it, which is what
    ``aligned`` decides: the hint is about the offsets against the base, so skewing them all together would not
    tell."""
    element_size = torch.empty((), dtype=dtype).element_size()
    boundary = 16 // element_size
    buffer = torch.randn(sum(counts) + boundary * (len(counts) + 1))
    buffer = buffer.to(dtype=dtype, device=device)
    views: list[torch.Tensor | None] = [None] * len(counts)
    cursor = 0
    for index in reversed(range(len(counts))):
        cursor = -(-cursor // boundary) * boundary + (0 if aligned or index else 1)
        views[index] = buffer.narrow(0, cursor, counts[index])
        cursor += counts[index]
    return views


def _offset_hints(shards: list[torch.Tensor]) -> set[bool]:
    """The hint each dtype group's launch is keyed by, as :func:`_launch_plan` decides it."""
    return {_launch_plan(chunk).offset_aligned for chunk in _launch_chunks(shards)}


def grouped_norm_mismatches(device: str = "cpu") -> list[str]:
    """Every case whose grouped launch differs from its shards' float64 sum of squares, and whether one launch took
    shards at both offset hints, since a comparison of one hint against itself would be blind."""
    findings, hints = [], set()
    for dtype, aligned, counts in CASE:
        shards = _packed(counts, dtype, aligned, device)
        hints |= _offset_hints(shards)
        got = float(_shards_norm_sq(shards))
        want = sum(float(shard.double().pow(2).sum()) for shard in shards if shard.numel())
        if not math.isclose(got, want, rel_tol=_TOLERANCE, abs_tol=0.0):
            findings.append(f"{dtype} {len(counts)} shards ({'aligned' if aligned else 'unaligned'}): {got} != {want}")
    if hints != {True, False}:
        findings.append("no launch took an unaligned table: the offset hint is untested")
    return findings
