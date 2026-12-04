#!/usr/bin/env python
"""Inkling 2's fused gated output under Triton's interpreter on CPU (``tests/common/gated_output_reference.py``): the
forward and both gradients against the eager fp32 gate, in fp32 and bf16. A control proves the comparison catches a
backward that drops the sigmoid's ``(1 - sigmoid)`` factor."""

import pytest

from tests.common.gated_output_reference import DTYPES, SHAPES
from tests.common.repo import probe_findings

_MARKER = "GATED_OUTPUT_INTERPRETED:"
_PROBE = """\
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.gated_output_reference import {check}
print({marker!r} + "|".join({check}({args})))
"""
_IDS = [f"{rows}x{width}-{dtype}" for rows, width in SHAPES for dtype in DTYPES]


@pytest.mark.parametrize(("rows", "width", "dtype"), [(r, w, d) for r, w in SHAPES for d in DTYPES], ids=_IDS)
def test_the_fused_gated_output_matches_the_eager_chain(rows, width, dtype):
    probe = _PROBE.format(check="gated_output_findings", marker=_MARKER, args=f"{rows}, {width}, '{dtype}'")
    assert probe_findings(probe, _MARKER) == []


def test_the_comparison_catches_a_backward_that_drops_the_sigmoid_factor():
    probe = _PROBE.format(check="control_findings", marker=_MARKER, args="")
    findings = probe_findings(probe, _MARKER)
    assert [finding.split(": ")[1].split(" differs")[0] for finding in findings] == ["gate gradient"], findings


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
