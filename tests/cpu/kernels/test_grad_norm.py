#!/usr/bin/env python
"""The grouped grad-norm launch: its shard table, the reduction itself under Triton's interpreter, and the load widths
the offset hint buys, compiled for Hopper. The interpreted comparison runs in a fresh process, since
``TRITON_INTERPRET`` is read at kernel definition."""

import collections
import re

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels.grad_norm import (
    _BLOCK_SIZE,
    _BLOCKS_PER_PROGRAM,
    _ROW_FIRST_PROGRAM,
    _ROW_NUMEL,
    _ROW_OFFSET,
    MAX_SHARDS_PER_LAUNCH,
    _grad_norm_sq_kernel,
    _launch_chunks,
    _launch_plan,
    grouped_grad_norm_sq,
)
from tests.common.repo import probe_findings

_MARKER = "GROUPED_NORM_MISMATCHES:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.grad_norm_reference import grouped_norm_mismatches
print({_MARKER!r} + "|".join(grouped_norm_mismatches("cpu")))
"""
_ALIGNMENT = 16
_GLOBAL_LOAD = re.compile(r"^\s+(?:@%p\d+\s+)?(ld\.global[\w.]*)\s", re.M)
_FLOAT_OP = re.compile(r"^\s+(?:fma|mul|add)\.f32\s", re.M)
# The launch's own table reads are not its shard reads.
_TABLE_LOADS = frozenset({"ld.global.b64", "ld.global.v2.b64", "ld.global.v4.b64", "ld.global.b32", "ld.global.b8"})
_PER_PROGRAM = _BLOCK_SIZE * _BLOCKS_PER_PROGRAM


def _plan(counts, dtype=torch.bfloat16):
    """A shard table over one buffer's views, one element between consecutive shards."""
    buffer = torch.zeros(sum(counts) + len(counts), dtype=dtype)
    shards, starts, start = [], [], 0
    for count in counts:
        shards.append(buffer.narrow(0, start, count))
        starts.append(start)
        start += count + 1
    (chunk,) = _launch_chunks(shards)
    return _launch_plan(chunk), starts


def test_the_table_addresses_every_shard_and_counts_its_programs():
    counts = [0, 1, _BLOCK_SIZE, _PER_PROGRAM, _PER_PROGRAM + 1, 3 * _PER_PROGRAM + 7]

    plan, starts = _plan(counts)
    rows = plan.index.tolist()

    live = [(count, start) for count, start in zip(counts, starts, strict=True) if count]
    programs = [-(-count // _PER_PROGRAM) for count, _ in live]
    assert plan.programs == sum(programs)
    assert rows[_ROW_FIRST_PROGRAM.value] == [sum(programs[:i]) for i in range(len(live))]
    assert rows[_ROW_NUMEL.value] == [count for count, _ in live]
    # The empty shard owns no row, and every offset is relative to the launch's first shard.
    assert rows[_ROW_OFFSET.value] == [start - live[0][1] for _, start in live]


def test_a_group_past_the_launch_width_is_cut_into_launches():
    shards = [torch.zeros(8, dtype=torch.bfloat16) for _ in range(MAX_SHARDS_PER_LAUNCH.value + 45)]

    chunks = _launch_chunks(shards)

    assert [len(chunk) for chunk in chunks] == [MAX_SHARDS_PER_LAUNCH.value, 45]
    assert sum(shard.numel() for chunk in chunks for shard in chunk) == 8 * len(shards)


def test_one_launch_takes_one_dtype():
    """A launch's base pointer takes one dtype, so a mixed set is two launches, whatever the order of the shards."""
    bf16 = torch.zeros(64, dtype=torch.bfloat16)
    fp32 = torch.zeros(32, dtype=torch.float32)

    chunks = _launch_chunks([bf16, fp32, bf16.narrow(0, 8, 16)])

    assert [len(chunk) for chunk in chunks] == [2, 1]
    assert {chunk[0].dtype for chunk in chunks} == {torch.bfloat16, torch.float32}


def test_the_offset_hint_is_a_launch_specialization():
    """A shard is aligned against the launch's first, so one shard is aligned whatever its address, and 16 bytes of
    bf16 is eight elements and of fp32 four."""
    buffer = torch.zeros(8192, dtype=torch.bfloat16)

    def aligned(first_view, second_view):
        (chunk,) = _launch_chunks([first_view, second_view])
        return _launch_plan(chunk).offset_aligned

    assert aligned(buffer.narrow(0, 64, 1024), buffer.narrow(0, 1088, 1024))
    assert not aligned(buffer.narrow(0, 64, 1024), buffer.narrow(0, 1089, 1024))
    floats = buffer.view(torch.float32)
    assert aligned(floats.narrow(0, 32, 512), floats.narrow(0, 544, 512))
    assert not aligned(floats.narrow(0, 32, 512), floats.narrow(0, 546, 512))


@pytest.mark.parametrize(
    "shards",
    [
        [torch.zeros(8, 2, dtype=torch.bfloat16).t()],
        [torch.zeros(8, dtype=torch.int64)],
        [torch.zeros(8, dtype=torch.bfloat16), torch.zeros(8, dtype=torch.int64)],
    ],
    ids=["non_contiguous", "integer", "one_integer_beside_a_float"],
)
def test_shards_one_launch_cannot_read_fall_back_to_the_per_shard_norm(monkeypatch, shards):
    """A strided or integer shard is the caller's per-tensor reduction's business, so the grouped path declines it."""
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))

    assert grouped_grad_norm_sq(shards) is None


def test_cpu_shards_take_the_caller_s_per_tensor_path():
    """The interpreted comparison drives the kernel directly; the dispatch itself declines anything off a GPU."""
    assert grouped_grad_norm_sq([torch.zeros(8, dtype=torch.bfloat16)]) is None


def _compiled(offset_aligned: bool) -> str:
    """The kernel's PTX for sm_90, the arch the row this lever was measured for runs."""
    arch = 90
    names = _grad_norm_sq_kernel.arg_names
    source = ASTSource(
        fn=_grad_norm_sq_kernel,
        signature={
            "shards": "*bf16",
            "index_table": "*i64",
            "partials": "*fp32",
            "num_shards": "i32",
            **dict.fromkeys(("OFFSET_ALIGNED", "BLOCKS_PER_PROGRAM", "BLOCK_SIZE"), "constexpr"),
        },
        constexprs={
            "OFFSET_ALIGNED": offset_aligned,
            "BLOCKS_PER_PROGRAM": _BLOCKS_PER_PROGRAM,
            "BLOCK_SIZE": _BLOCK_SIZE,
        },
        # The launcher marks each pointer 16-divisible, as a cache-aligned allocation and its table are.
        attrs={
            (names.index(pointer),): [["tt.divisibility", 16]] for pointer in ("shards", "index_table", "partials")
        },
    )
    asm = triton.compile(source, target=GPUTarget("cuda", arch, 32), options={"num_warps": 4}).asm
    # With a GPU visible, a compile that drops the target builds for that GPU instead of raising.
    assert f'ttg.target = "cuda:{arch}"' in asm["ttgir"]
    return asm["ptx"]


def _shard_loads(ptx: str) -> collections.Counter:
    return collections.Counter(op for op in _GLOBAL_LOAD.findall(ptx) if op not in _TABLE_LOADS)


def _widest_load(loads: collections.Counter) -> int:
    """The widest shard read a program compiles to, in bytes: ``ld.global.v8.b16`` is 16, a bare ``ld.global.b16`` 2."""
    widths = []
    for op in loads:
        match = re.fullmatch(r"ld\.global(?:\.v(\d+))?\.([biuf])(\d+)", op)
        assert match, op
        lanes, _, bits = match.groups()
        widths.append((int(lanes) if lanes else 1) * int(bits) // 8)
    return max(widths)


def test_the_offset_hint_widens_the_shard_loads_and_leaves_the_arithmetic_alone():
    """The hint tells the compiler every shard starts on the 16-byte boundary; the sum of squares does not read it."""
    aligned, unaligned = _compiled(True), _compiled(False)

    assert _widest_load(_shard_loads(aligned)) == _ALIGNMENT
    assert _widest_load(_shard_loads(unaligned)) < _ALIGNMENT
    assert len(_FLOAT_OP.findall(aligned)) == len(_FLOAT_OP.findall(unaligned)) > 0


def test_the_grouped_norm_matches_the_per_shard_sum_interpreted():
    assert probe_findings(_PROBE, _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
