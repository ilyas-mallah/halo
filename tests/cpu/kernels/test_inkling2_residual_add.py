#!/usr/bin/env python
"""Inkling 2's fused residual adds under Triton's interpreter on CPU (``tests/common/residual_add_reference.py``): the
fp32 sum and the fp32-then-cast sum, each forward and both gradients against the eager chain, in fp32 and bf16. A
control proves the comparison catches an add backward that drops one input's gradient."""

import pytest

from tests.common.residual_add_reference import DTYPES, SHAPES
from tests.common.repo import probe_findings

_MARKER = "RESIDUAL_ADD_INTERPRETED:"
_PROBE = """\
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.residual_add_reference import {check}
print({marker!r} + "|".join({check}({args})))
"""
_IDS = [f"{rows}x{width}-{dtype}" for rows, width in SHAPES for dtype in DTYPES]


def _run(check: str, rows: int, width: int, dtype: str) -> list[str]:
    probe = _PROBE.format(check=check, marker=_MARKER, args=f"{rows}, {width}, '{dtype}'")
    return probe_findings(probe, _MARKER)


@pytest.mark.parametrize(("rows", "width", "dtype"), [(r, w, d) for r, w in SHAPES for d in DTYPES], ids=_IDS)
def test_the_fused_fp32_sum_matches_the_eager_chain(rows, width, dtype):
    assert _run("residual_add_findings", rows, width, dtype) == []


@pytest.mark.parametrize(("rows", "width", "dtype"), [(r, w, d) for r, w in SHAPES for d in DTYPES], ids=_IDS)
def test_the_fused_downcast_sum_matches_the_eager_chain(rows, width, dtype):
    assert _run("residual_downcast_findings", rows, width, dtype) == []


def test_the_comparison_catches_an_add_backward_that_drops_a_gradient():
    probe = _PROBE.format(check="control_findings", marker=_MARKER, args="")
    findings = probe_findings(probe, _MARKER)
    assert [finding.split(": ")[1].split(" differs")[0] for finding in findings] == ["a gradient"], findings


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
