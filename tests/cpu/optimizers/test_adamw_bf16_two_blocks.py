#!/usr/bin/env python
"""The two blocks one iteration of the fused AdamWBF16 kernel runs: the schedule that keeps both in flight, and the
block a range of odd length leaves past the tensor. The interpreter case runs in a fresh process, since
``TRITON_INTERPRET`` is read at kernel definition."""

import pytest

from halo.optimizers.adamw_bf16 import (
    _ADAM_MAX_REGISTERS,
    _BLOCKS_PER_PROGRAM,
    _MAX_TENSORS_PER_LAUNCH,
    _adam_bf16_sr_kernel,
)
from halo.optimizers.stochastic_rounding import SR_BLOCK_SIZE
from tests.common.repo import probe_findings
from tests.cpu.optimizers.test_adamw_bf16_fused_launch import (
    _GLOBAL_ACCESS,
    _TABLE_LOADS,
    _TARGETS,
    _compiled_asm,
)

_ODD_TAIL_MARKER = "ADAMW_ODD_TAIL_MISMATCHES:"
_ODD_TAIL_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.adamw_bf16_reference import odd_tail_mismatches
print({_ODD_TAIL_MARKER!r} + "|".join(odd_tail_mismatches()))
"""
# The launch most of a Qwen3-4B parameter list takes: bf16, a grad scale, every tensor and count 16-divisible, no skip.
_SIGNATURE = {
    "p_base": "*bf16",
    "grad_base": "*bf16",
    "ea_base": "*bf16",
    "easq_base": "*bf16",
    "index_table": "*i64",
    "hparam_table": "*fp32",
    "num_tensors": "i32",
    "grad_scale_ptr": "*fp32",
    "skip_ptr": "*i1",
    **dict.fromkeys(
        (
            "HAS_GRAD_SCALE",
            "HAS_SKIP",
            "NUMEL_DIVISIBLE",
            "P_ALIGNED",
            "GRAD_ALIGNED",
            "EA_ALIGNED",
            "EASQ_ALIGNED",
            "TABLE_SIZE",
            "BLOCKS_PER_PROGRAM",
            "BLOCK_SIZE",
        ),
        "constexpr",
    ),
}
_DIVISIBLE = (
    "p_base",
    "grad_base",
    "ea_base",
    "easq_base",
    "index_table",
    "hparam_table",
    "grad_scale_ptr",
)
# The block loop's own element accesses, in the order the body issues them.
_LOADS_PER_ITERATION = 4 + 4
_STORES_PER_ITERATION = 3 + 3


def _compiled(target):
    return _compiled_asm(
        _adam_bf16_sr_kernel,
        target,
        _SIGNATURE,
        {
            "HAS_GRAD_SCALE": True,
            "HAS_SKIP": False,
            "NUMEL_DIVISIBLE": True,
            "P_ALIGNED": True,
            "GRAD_ALIGNED": True,
            "EA_ALIGNED": True,
            "EASQ_ALIGNED": True,
            "TABLE_SIZE": _MAX_TENSORS_PER_LAUNCH,
            "BLOCKS_PER_PROGRAM": _BLOCKS_PER_PROGRAM,
            "BLOCK_SIZE": SR_BLOCK_SIZE,
        },
        _DIVISIBLE,
        maxnreg=_ADAM_MAX_REGISTERS,
    )


def test_the_iteration_issues_both_blocks_loads_before_it_stores_anything():
    """The pair buys its latency only if the second block's four loads are asked for before the first block's
    arithmetic. The table reads run once ahead of the loop and are not part of it."""
    for target in _TARGETS:
        body = [op for op in _GLOBAL_ACCESS.findall(_compiled(target)["ptx"]) if op not in _TABLE_LOADS]
        loads = [op for op in body if op.startswith("ld.")]
        stores = [op for op in body if op.startswith("st.")]
        assert len(loads) == _LOADS_PER_ITERATION, f"sm{target.arch} issues {len(loads)} element loads an iteration"
        assert len(stores) == _STORES_PER_ITERATION, (
            f"sm{target.arch} issues {len(stores)} element stores an iteration"
        )
        assert not any(op.startswith("st.") for op in body[:_LOADS_PER_ITERATION]), (
            f"sm{target.arch} stores before the iteration has loaded both blocks: {body}"
        )
        assert body[_LOADS_PER_ITERATION:] == stores, f"sm{target.arch} interleaves loads after a store: {body}"


def test_a_range_of_an_odd_number_of_blocks_matches_the_oracle_interpreted():
    """One block past a full program, on a block boundary and partial, so the last iteration's second block is past
    ``n_elements`` and must retire through its own mask."""
    assert probe_findings(_ODD_TAIL_PROBE, _ODD_TAIL_MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
