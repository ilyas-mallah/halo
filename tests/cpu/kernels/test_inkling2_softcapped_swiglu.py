#!/usr/bin/env python
"""Inkling 2's fused softcapped SwiGLU under Triton's interpreter on CPU (``tests/common/softcapped_swiglu_reference.py``):
forward and both gradients against the eager fp32 chain, and the exact fp64 body against the eager chain in the linear
region. A control proves the comparison catches a dropped softcap chain rule. The packed form (the MoE's
``cat([gate, up], -1)`` layout, build A) is bit-identical to the unpacked kernel, with a swapped-halves control."""

import pytest

from tests.common.repo import probe_findings
from tests.common.softcapped_swiglu_reference import SHAPES

_MARKER = "SOFTCAPPED_SWIGLU_INTERPRETED:"
_PROBE = """\
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.softcapped_swiglu_reference import {check}
print({marker!r} + "|".join({check}({args})))
"""
_IDS = ["x".join(str(part) for part in shape) for shape in SHAPES]


@pytest.mark.parametrize(("rows", "width"), SHAPES, ids=_IDS)
def test_the_fused_swiglu_matches_the_eager_chain(rows, width):
    probe = _PROBE.format(check="swiglu_findings", marker=_MARKER, args=f"{rows}, {width}")
    assert probe_findings(probe, _MARKER) == []


def test_the_exact_body_matches_the_eager_chain_in_fp64():
    probe = _PROBE.format(check="exact_findings", marker=_MARKER, args="")
    assert probe_findings(probe, _MARKER) == []


def test_the_comparison_catches_a_backward_that_drops_a_softcap():
    probe = _PROBE.format(check="control_findings", marker=_MARKER, args="")
    findings = probe_findings(probe, _MARKER)
    assert sorted(finding.split(": ")[1].split(" differs")[0] for finding in findings) == [
        "gate gradient",
        "up gradient",
    ], findings


@pytest.mark.parametrize(("rows", "width"), SHAPES, ids=_IDS)
def test_the_packed_swiglu_is_bit_identical_to_the_unpacked_kernel(rows, width):
    probe = _PROBE.format(check="packed_findings", marker=_MARKER, args=f"{rows}, {width}")
    assert probe_findings(probe, _MARKER) == []


def test_the_packed_comparison_catches_swapped_halves():
    probe = _PROBE.format(check="packed_control_findings", marker=_MARKER, args="")
    findings = probe_findings(probe, _MARKER)
    assert [finding.split(": ")[1].split(" differs")[0] for finding in findings] == ["forward"], findings


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
