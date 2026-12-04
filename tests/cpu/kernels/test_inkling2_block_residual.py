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


def test_the_comparison_catches_a_backward_that_drops_the_mean_shift():
    probe = _PROBE.format(check="control_findings", marker=_MARKER, args="")
    findings = probe_findings(probe, _MARKER)
    assert sorted(finding.split(": ")[1].split(" differs")[0] for finding in findings) == [
        "block gradient",
        "partial gradient",
    ], findings


def test_the_backward_reductions_keep_full_fp32_precision():
    """The two query-direction reductions that feed the block and partial gradients must stay full fp32. Triton lowers a
    broadcast multiply plus ``tl.sum`` over that axis to a tensor-core ``tt.dot`` at the default tf32 precision, which
    drops the block and partial gradients to about 3e-4 relative error against the fp32 tolerance of 1e-6. The reductions
    reduce over the last axis after a transpose so they stay elementwise, and this asserts the compiled backward carries
    no tf32 dot. It fails on the buggy source and passes after the fix, without a GPU."""
    shared = {
        "BLOCK_HIDDEN": 128,
        "BLOCK_SLOTS": block_residual._MAX_SLOTS,
        "BLOCK_QUERIES": block_residual._MAX_QUERIES,
    }
    signature = _signature(block_residual._block_residual_bwd_kernel, shared, ("scale", "eps"))
    target = GPUTarget("cuda", 90, 32)
    ttgir = triton.compile(
        ASTSource(fn=block_residual._block_residual_bwd_kernel, signature=signature, constexprs=shared),
        target=target,
    ).asm["ttgir"]
    assert "inputPrecision = tf32" not in ttgir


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
def test_the_kernels_compile_for_every_target(target):
    block_hidden = 128
    shared = {
        "BLOCK_HIDDEN": block_hidden,
        "BLOCK_SLOTS": block_residual._MAX_SLOTS,
        "BLOCK_QUERIES": block_residual._MAX_QUERIES,
    }
    kernels = (
        (block_residual._block_residual_fwd_kernel, shared, ("scale", "eps")),
        (block_residual._block_residual_bwd_kernel, shared, ("scale", "eps")),
        (
            block_residual._block_residual_dquery_kernel,
            {"BLOCK_HIDDEN": block_hidden, "BLOCK_SLOTS": block_residual._MAX_SLOTS},
            ("scale",),
        ),
    )
    for kernel, constexprs, floats in kernels:
        signature = _signature(kernel, constexprs, floats)
        asm = triton.compile(ASTSource(fn=kernel, signature=signature, constexprs=constexprs), target=target).asm
        assert f'ttg.target = "cuda:{target.arch}"' in asm["ttgir"], (
            f"{kernel.__name__} not compiled for sm_{target.arch}"
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
