#!/usr/bin/env python
"""Inkling 2's fused block attention residual under Triton's interpreter on CPU (``tests/common/block_residual_reference.py``):
the forward and all three gradients against the eager fp32 chain at the GPU test's shapes, so a backward the eager CPU
fallback hides (the CPU suite runs upstream's chain) fails before a GPU job. A control proves the comparison catches a
dropped mean shift, and an ``ASTSource``/``GPUTarget`` compile check catches the Triton compile errors the interpreter
does not, without a GPU."""

import pytest
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import block_residual
from tests.common.block_residual_reference import SHAPES
from tests.common.repo import probe_findings

_MARKER = "BLOCK_RESIDUAL_INTERPRETED:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.block_residual_reference import {check}
print({marker!r} + "|".join({check}({args})))
"""
_IDS = ["x".join(str(part) for part in shape) for shape in SHAPES]
# The fused kernel reads bf16 states and an fp32 query; every other buffer the module allocates is fp32.
_POINTERS = {
    "blocks_ptr": "*bf16",
    "partial_ptr": "*bf16",
    "dblocks_ptr": "*bf16",
    "dpartial_ptr": "*bf16",
    "query_ptr": "*fp32",
    "out_ptr": "*fp32",
    "rstd_ptr": "*fp32",
    "weights_ptr": "*fp32",
    "grad_ptr": "*fp32",
    "dscores_ptr": "*fp32",
    "dquery_ptr": "*fp32",
    "partials_ptr": "*fp32",
}
_TARGETS = tuple(GPUTarget("cuda", arch, 32) for arch in (90, 100, 103))


@pytest.mark.parametrize(("positions", "blocks", "hidden", "num_queries"), SHAPES, ids=_IDS)
def test_the_forward_matches_the_eager_chain(positions, blocks, hidden, num_queries):
    probe = _PROBE.format(
        check="forward_findings", marker=_MARKER, args=f"{positions}, {blocks}, {hidden}, {num_queries}"
    )
    assert probe_findings(probe, _MARKER) == []


@pytest.mark.parametrize(("positions", "blocks", "hidden", "num_queries"), SHAPES, ids=_IDS)
def test_the_gradients_match_the_eager_chain(positions, blocks, hidden, num_queries):
    probe = _PROBE.format(
        check="gradient_findings", marker=_MARKER, args=f"{positions}, {blocks}, {hidden}, {num_queries}"
    )
    assert probe_findings(probe, _MARKER) == []


@pytest.mark.parametrize(("slots", "tile"), [(1, 1), (2, 2), (3, 4), (5, 8), (8, 8), (9, 16), (16, 16)])
def test_the_slot_tile_is_the_power_of_two_over_the_call_s_slots(slots, tile):
    assert block_residual._slot_tile(slots - 1) == tile
    assert tile <= block_residual._MAX_SLOTS


@pytest.mark.parametrize("slots", [2, 3, 5, 9, 16])
def test_a_right_sized_slot_tile_matches_the_full_tile(slots):
    """Forward and the three gradients at the call's own tile against the old 16 slots, ``_FP32`` bound."""
    probe = _PROBE.format(check="slot_tile_findings", marker=_MARKER, args=str(slots - 1))
    assert probe_findings(probe, _MARKER) == []


def test_the_query_gradient_keeps_small_contributions_when_large_terms_cancel():
    probe = _PROBE.format(check="query_accumulation_findings", marker=_MARKER, args="")
    assert probe_findings(probe, _MARKER) == []


def test_the_query_gradient_stays_inside_its_buffers_at_a_partial_last_chunk():
    probe = _PROBE.format(check="query_bounds_findings", marker=_MARKER, args="")
    assert probe_findings(probe, _MARKER) == []


def test_the_query_gradient_holds_the_fp32_bound_over_a_whole_sequence():
    probe = _PROBE.format(check="query_summation_findings", marker=_MARKER, args="")
    assert probe_findings(probe, _MARKER) == []


def test_the_query_gradient_spreads_positions_over_programs():
    """The launch arithmetic alone: one program per chunk of positions. The numerical shapes past one chunk are what
    catch a program that walks the whole sequence."""
    positions = 4096
    grid = block_residual._query_grid(positions, 128, 1)
    assert grid[0] * grid[1] * grid[2] >= 128, grid
    assert grid[2] * block_residual._QUERY_CHUNK >= positions


def test_the_query_gradient_stages_nothing_when_one_chunk_holds_the_sequence():
    probe = _PROBE.format(check="query_single_stage_findings", marker=_MARKER, args="")
    assert probe_findings(probe, _MARKER) == []


def test_the_comparison_catches_a_backward_that_drops_the_mean_shift():
    probe = _PROBE.format(check="control_findings", marker=_MARKER, args="")
    findings = probe_findings(probe, _MARKER)
    assert sorted(finding.split(": ")[1].split(" differs")[0] for finding in findings) == [
        "block gradient",
        "partial gradient",
    ], findings


def _signature(kernel, constexprs: dict, floats: tuple[str, ...]) -> dict:
    signature = {}
    for name in kernel.arg_names:
        if name in constexprs:
            signature[name] = "constexpr"
        elif name in _POINTERS:
            signature[name] = _POINTERS[name]
        elif name in floats:
            signature[name] = "fp32"
        else:
            signature[name] = "i32"
    return signature


@pytest.mark.parametrize("slot_tile", [8, block_residual._MAX_SLOTS])
@pytest.mark.parametrize("target", _TARGETS, ids=lambda target: f"sm_{target.arch}")
def test_the_kernels_compile_for_every_target(target, slot_tile):
    block_hidden = 128
    shared = {
        "BLOCK_HIDDEN": block_hidden,
        "BLOCK_SLOTS": slot_tile,
        "BLOCK_QUERIES": block_residual._MAX_QUERIES,
    }
    kernels = (
        (block_residual._block_residual_fwd_kernel, shared, ("scale", "eps")),
        (block_residual._block_residual_bwd_kernel, shared, ("scale", "eps")),
        (
            block_residual._block_residual_dquery_partial_kernel,
            {
                "BLOCK_HIDDEN": block_hidden,
                "BLOCK_SLOTS": slot_tile,
                "QUERY_CHUNK": block_residual._QUERY_CHUNK,
            },
            ("scale",),
        ),
        (
            block_residual._block_residual_dquery_reduce_kernel,
            {"BLOCK_HIDDEN": block_hidden, "BLOCK_CHUNKS": block_residual._QUERY_REDUCE_BLOCK},
            (),
        ),
    )
    for kernel, constexprs, floats in kernels:
        signature = _signature(kernel, constexprs, floats)
        asm = triton.compile(ASTSource(fn=kernel, signature=signature, constexprs=constexprs), target=target).asm
        assert f'ttg.target = "cuda:{target.arch}"' in asm["ttgir"], (
            f"{kernel.__name__} not compiled for sm_{target.arch}"
        )
        if kernel is block_residual._block_residual_bwd_kernel:
            assert "inputPrecision = tf32" not in asm["ttgir"], f"TF32 state gradient on sm_{target.arch}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
