#!/usr/bin/env python
"""Inkling 2's fused short convolutions under Triton's interpreter on CPU
(``tests/common/short_convolution_reference.py``): forward and every gradient against the eager packed-row chain, a
packed row against its documents read alone, and a control proving the comparison catches a chain that keeps the taps
crossing a document and one without the residual."""

import pytest

from tests.common.repo import probe_findings

_MARKER = "SHORT_CONVOLUTION_INTERPRETED:"
_PROBE = """\
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from tests.common.short_convolution_reference import {check}
print({marker!r} + "|".join({check}({args})))
"""
# Every case holds a document of one token, one of two (both shorter than the window), one of the window's own width
# and the rest of the row, so a window crosses a document boundary and one starts just after a window.
_STATIC_CASES = (
    (26, 33, 4, "float32", False),
    (26, 33, 4, "float32", True),
    (13, 32, 2, "float32", False),
    (26, 128, 3, "float16", False),
    (26, 33, 4, "bfloat16", True),
)
_DYNAMIC_CASES = (
    (18, 64, 4, 4, "float32", True),
    (18, 64, 4, 4, "bfloat16", False),
    (12, 48, 3, 2, "float32", False),
)


def _run(check: str, args: str = "") -> list[str]:
    return probe_findings(_PROBE.format(check=check, marker=_MARKER, args=args), _MARKER)


@pytest.mark.parametrize(("length", "width", "kernel_size", "dtype", "padding"), _STATIC_CASES)
def test_the_fused_short_convolution_matches_the_eager_chain(length, width, kernel_size, dtype, padding):
    """A packed row's forward, input gradient and weight gradient against the chain that subtracts the taps that cross
    a document, at the dtype's bound."""
    assert _run("static_findings", f"{length}, {width}, {kernel_size}, torch.{dtype}, {padding}") == []


@pytest.mark.parametrize(("length", "width", "heads", "kernel_size", "dtype", "padding"), _DYNAMIC_CASES)
def test_the_fused_dynamic_short_convolution_matches_the_eager_chain(
    length, width, heads, kernel_size, dtype, padding
):
    """The dynamic variant's forward and three gradients: the input's, the static plane's and the per-token plane's."""
    assert _run("dynamic_findings", f"{length}, {width}, {heads}, {kernel_size}, torch.{dtype}, {padding}") == []


def test_a_packed_row_equals_its_documents_read_alone():
    """The strongest statement of the window rule: each document's tokens come out as that document's own row, in the
    forward and in the input and weight gradients, with the removal reading nothing but the positions."""
    assert _run("packed_findings") == []


def test_both_load_time_warmups_run_the_kernels_they_compile():
    """The warm-ups the load runs before a step, at the judged dtype: each one compiles the forward and every backward
    kernel once. A warm-up that raises is a model that never loads, which no forward-only case can show."""
    assert _run("warmup_findings") == []


def test_the_comparison_catches_the_leaking_taps_and_the_missing_residual():
    findings = _run("control_findings")
    assert sorted(finding.split(": ")[1].split(" differs")[0] for finding in findings) == [
        "forward with the leaking taps",
        "forward without the residual",
    ], findings


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
