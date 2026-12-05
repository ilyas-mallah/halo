#!/usr/bin/env python
"""Inkling 2's few-query block residual read under Triton's interpreter on CPU (``tests/common/block_residual_read_reference.py``):
the forward and all three gradients against the eager chain in fp64, the closed form's degenerate case, a position
count that fills no backward group, determinism of the query gradient, and a control that proves the comparison catches
a backward missing the norm's mean shift. An ``ASTSource``/``GPUTarget`` compile check catches the Triton compile errors
the interpreter does not, without a GPU."""

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import block_residual_read
from tests.common.block_residual_read_reference import SHAPES
from tests.common.repo import probe_findings

_MARKER = "BLOCK_RESIDUAL_READ_INTERPRETED:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from halo.kernels import block_residual_read
block_residual_read._DEFERRED_REDUCTION = {defer}
block_residual_read._BACKWARD_TOKENS = {tokens}
from tests.common.block_residual_read_reference import {check}
print({marker!r} + "|".join({check}({args})))
"""
_IDS = ["x".join(str(part) for part in shape) for shape in SHAPES]
_POINTERS = {
    "blocks_ptr": "*bf16",
    "partial_ptr": "*fp32",
    "dblocks_ptr": "*bf16",
    "dpartial_ptr": "*fp32",
    "query_ptr": "*fp32",
    "out_ptr": "*fp32",
    "rstd_ptr": "*fp32",
    "weights_ptr": "*fp32",
    "dots_ptr": "*fp32",
    "grad_ptr": "*fp32",
    "dquery_partials_ptr": "*fp32",
}
_TARGETS = tuple(GPUTarget("cuda", arch, 32) for arch in (90, 100, 103))


def _findings(
    check: str, args: str = "", defer: bool = False, tokens: int = block_residual_read._BACKWARD_TOKENS
) -> list[str]:
    probe = _PROBE.format(check=check, marker=_MARKER, args=args, defer=defer, tokens=tokens)
    return probe_findings(probe, _MARKER)


@pytest.mark.parametrize(("positions", "blocks", "hidden", "queries"), SHAPES, ids=_IDS)
def test_the_forward_matches_the_eager_chain(positions, blocks, hidden, queries):
    assert _findings("forward_findings", f"{positions}, {blocks}, {hidden}, {queries}") == []


@pytest.mark.parametrize(("positions", "blocks", "hidden", "queries"), SHAPES, ids=_IDS)
def test_the_gradients_match_the_eager_chain(positions, blocks, hidden, queries):
    assert _findings("gradient_findings", f"{positions}, {blocks}, {hidden}, {queries}") == []


_DEFERRED_SHAPES = [shape for shape in SHAPES if shape[3] == 1] + [(5, 3, 64, 3)]


@pytest.mark.parametrize(
    ("positions", "blocks", "hidden", "queries"),
    _DEFERRED_SHAPES,
    ids=["x".join(str(part) for part in shape) for shape in _DEFERRED_SHAPES],
)
def test_the_deferred_reduction_matches_the_eager_chain(positions, blocks, hidden, queries):
    """One query reads reduce once after the feature loop; three queries ignore the setting."""
    args = f"{positions}, {blocks}, {hidden}, {queries}"
    assert _findings("forward_findings", args, defer=True) == []
    assert _findings("gradient_findings", args, defer=True) == []


@pytest.mark.parametrize(("positions", "blocks", "hidden", "queries"), [(5, 4, 64, 1), (7, 8, 128, 1), (5, 3, 64, 3)])
def test_two_tokens_in_one_backward_program_match_the_eager_chain(positions, blocks, hidden, queries):
    """The setting the sweep also reads: a backward program holding two tokens, at counts that fill no group."""
    args = f"{positions}, {blocks}, {hidden}, {queries}"
    assert _findings("gradient_findings", args, tokens=2) == []


def test_two_tokens_in_one_backward_program_stay_inside_their_buffers():
    assert _findings("tail_findings", tokens=2) == []


def test_bf16_and_mixed_dtype_states_keep_the_bounds_and_the_leaf_dtypes():
    assert _findings("low_precision_findings") == []


def test_one_slot_is_the_norms_backward_alone():
    assert _findings("single_slot_findings") == []


def test_a_position_count_that_fills_no_group_stays_inside_its_buffers():
    assert _findings("tail_findings") == []


def test_the_query_gradient_is_the_same_on_a_second_run():
    assert _findings("repeat_findings") == []


def test_a_one_row_query_returns_its_gradient_in_its_own_shape():
    assert _findings("one_row_query_findings") == []


def test_the_comparison_catches_a_backward_that_drops_the_mean_shift():
    findings = _findings("control_findings")
    assert sorted(finding.split(": ")[1].split(" differs")[0] for finding in findings) == [
        "block gradient",
        "partial gradient",
    ], findings


@pytest.mark.parametrize(
    ("tokens", "slots_pad", "queries", "hidden", "tile"),
    [
        (1, 8, 1, 2304, 256),
        (1, 16, 1, 2304, 256),
        (2, 8, 1, 2304, 256),
        (2, 16, 1, 2304, 128),
        (4, 8, 1, 2304, 128),
        (1, 8, 4, 2304, 128),
        (1, 16, 4, 2304, 64),
        (1, 8, 3, 2304, 128),
        (1, 1, 1, 32, 32),
    ],
)
def test_the_feature_tile_keeps_a_programs_product_at_its_budget(tokens, slots_pad, queries, hidden, tile):
    assert block_residual_read._hidden_tile(tokens, slots_pad, queries, hidden) == tile


@pytest.mark.parametrize(("tiles", "unroll"), [(9, 3), (18, 3), (36, 3), (8, 2), (7, 1), (1, 1), (2, 2)])
def test_the_tile_loop_unrolls_by_a_divisor_of_its_trip_count(tiles, unroll):
    assert block_residual_read._unroll(tiles) == unroll


@pytest.mark.parametrize(
    ("query_shape", "blocks", "supported"),
    [((2304,), 8, True), ((4, 2304), 8, True), ((3, 2304), 1, True), ((5, 2304), 1, False), ((2304,), 16, False)],
    ids=["one_row", "four_queries", "three_queries", "five_queries", "sixteen_blocks"],
)
def test_the_shape_gate_takes_one_row_queries_and_refuses_what_the_tiles_cannot_hold(query_shape, blocks, supported):
    states = torch.empty(2, blocks, 2304)
    partial = torch.empty(2, 2304)
    assert (block_residual_read.read_shape_message(states, partial, torch.empty(query_shape)) is None) is supported


def _tiling(tile: int) -> dict:
    tiles = triton.cdiv(2304, tile)
    return {"BLOCK_HIDDEN": tile, "TILES": tiles, "UNROLL": block_residual_read._unroll(tiles)}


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


@pytest.mark.parametrize("target", _TARGETS, ids=lambda target: f"sm_{target.arch}")
@pytest.mark.parametrize(
    ("queries", "slots_pad", "defer"),
    [(1, 8, False), (1, 16, False), (4, 8, False), (3, 4, False), (1, 8, True), (1, 16, True)],
)
def test_the_kernels_compile_for_every_target(target, queries, slots_pad, defer):
    shared = {
        "HIDDEN": 2304,
        "BLOCK_SLOTS": slots_pad,
        "QUERIES": queries,
        "BLOCK_QUERIES": triton.next_power_of_2(queries),
        "DEFER": defer,
    }
    forward_tile = block_residual_read._hidden_tile(block_residual_read._FORWARD_TOKENS, slots_pad, queries, 2304)
    backward_tile = block_residual_read._hidden_tile(block_residual_read._BACKWARD_TOKENS, slots_pad, queries, 2304)
    kernels = (
        (
            block_residual_read._block_residual_read_fwd_kernel,
            {**_tiling(forward_tile), **shared, "TOKENS": block_residual_read._FORWARD_TOKENS},
            ("scale", "eps"),
        ),
        (
            block_residual_read._block_residual_read_bwd_kernel,
            {
                **shared,
                **_tiling(backward_tile),
                "TOKENS": block_residual_read._BACKWARD_TOKENS,
                "NEEDS_QUERY_GRAD": True,
            },
            ("scale",),
        ),
    )
    for kernel, constexprs, floats in kernels:
        signature = _signature(kernel, constexprs, floats)
        options = {"num_warps": block_residual_read._NUM_WARPS}
        asm = triton.compile(
            ASTSource(fn=kernel, signature=signature, constexprs=constexprs), target=target, options=options
        ).asm
        assert f'ttg.target = "cuda:{target.arch}"' in asm["ttgir"], (
            f"{kernel.__name__} not compiled for sm_{target.arch}"
        )
        assert "inputPrecision = tf32" not in asm["ttgir"], f"TF32 reduction in {kernel.__name__} on sm_{target.arch}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
