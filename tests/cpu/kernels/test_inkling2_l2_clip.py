#!/usr/bin/env python
"""Inkling 2's fused L2 clip under Triton's interpreter on CPU (``tests/common/l2_clip_reference.py``): forward and both
gradients against the eager fp32 chain at the GPU test's shapes, so a backward the eager CPU fallback hides (the CPU
suite runs upstream's chain) fails before a GPU job. A control proves the comparison catches a dropped chain rule."""

import pytest

from tests.common.l2_clip_reference import SHAPES
from tests.common.repo import probe_findings

_MARKER = "L2_CLIP_INTERPRETED:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.l2_clip_reference import {check}
print({marker!r} + "|".join({check}({args})))
"""
_IDS = ["x".join(str(part) for part in shape) for shape in SHAPES]


@pytest.mark.parametrize(("tokens", "heads", "dim"), SHAPES, ids=_IDS)
def test_the_unscaled_clip_matches_the_eager_chain(tokens, heads, dim):
    probe = _PROBE.format(check="unscaled_findings", marker=_MARKER, args=f"{tokens}, {heads}, {dim}")
    assert probe_findings(probe, _MARKER) == []


@pytest.mark.parametrize(("tokens", "heads", "dim"), SHAPES, ids=_IDS)
def test_the_scaled_clip_matches_the_eager_chain_through_the_scale(tokens, heads, dim):
    probe = _PROBE.format(check="scaled_findings", marker=_MARKER, args=f"{tokens}, {heads}, {dim}")
    assert probe_findings(probe, _MARKER) == []


def test_the_comparison_catches_a_backward_that_drops_the_scale():
    probe = _PROBE.format(check="control_findings", marker=_MARKER, args="")
    findings = probe_findings(probe, _MARKER)
    assert sorted(finding.split(": ")[1].split(" differs")[0] for finding in findings) == [
        "input gradient",
        "scale gradient",
    ], findings


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
