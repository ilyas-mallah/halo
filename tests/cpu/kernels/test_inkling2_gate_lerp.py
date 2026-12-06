#!/usr/bin/env python
"""Inkling-2-Mini's fused gate lerp under Triton's interpreter on CPU (``tests/common/gate_lerp_reference.py``): forward
and four gradients against the eager fp32 mix, and the exact fp64 body against the eager mix. A control proves the
comparison catches a dropped ``(1 - forget)`` factor and a dropped sign. The strided-message launch (build B1) is
bit-identical to the contiguous one, with a wrong-pass control."""

import pytest

from tests.common.gate_lerp_reference import SHAPES
from tests.common.repo import probe_findings

_MARKER = "GATE_LERP_INTERPRETED:"
_PROBE = """\
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.gate_lerp_reference import {check}
print({marker!r} + "|".join({check}({args})))
"""
_IDS = ["x".join(str(part) for part in shape) for shape in SHAPES]


@pytest.mark.parametrize(("rows", "width"), SHAPES, ids=_IDS)
def test_the_fused_gate_lerp_matches_the_eager_mix(rows, width):
    probe = _PROBE.format(check="gate_lerp_findings", marker=_MARKER, args=f"{rows}, {width}")
    assert probe_findings(probe, _MARKER) == []


def test_the_exact_body_matches_the_eager_mix_in_fp64():
    probe = _PROBE.format(check="exact_findings", marker=_MARKER, args="")
    assert probe_findings(probe, _MARKER) == []


def test_the_comparison_catches_a_backward_that_drops_a_factor_and_a_sign():
    probe = _PROBE.format(check="control_findings", marker=_MARKER, args="")
    findings = probe_findings(probe, _MARKER)
    assert sorted(finding.split(": ")[1].split(" differs")[0] for finding in findings) == [
        "forget gradient",
        "hidden gradient",
    ], findings


@pytest.mark.parametrize(("rows", "width"), SHAPES, ids=_IDS)
def test_the_strided_message_is_bit_identical_to_the_contiguous_one(rows, width):
    probe = _PROBE.format(check="strided_findings", marker=_MARKER, args=f"{rows}, {width}")
    assert probe_findings(probe, _MARKER) == []


def test_the_batched_strided_message_is_bit_identical_to_the_contiguous_one():
    probe = _PROBE.format(check="strided3d_findings", marker=_MARKER, args="")
    assert probe_findings(probe, _MARKER) == []


def test_the_strided_comparison_catches_the_wrong_pass():
    probe = _PROBE.format(check="strided_control_findings", marker=_MARKER, args="")
    findings = probe_findings(probe, _MARKER)
    assert [finding.split(": ")[1].split(" differs")[0] for finding in findings] == ["forward"], findings


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
