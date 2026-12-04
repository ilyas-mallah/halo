#!/usr/bin/env python
"""Inkling 2's fused sink rescale under Triton's interpreter on CPU (``tests/common/sink_rescale_reference.py``): the
token-major forward and both gradients against the eager chain, in fp32 and bf16, with the row shape's padding held to a
zero gradient. A control proves the comparison catches a backward that drops the share factor or the incoming
gradient."""

import pytest

from tests.common.repo import probe_findings
from tests.common.sink_rescale_reference import DTYPES, SHAPES

_MARKER = "SINK_RESCALE_INTERPRETED:"
_PROBE = """\
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.sink_rescale_reference import {check}
print({marker!r} + "|".join({check}({args})))
"""
_IDS = [f"{b}x{h}x{q}of{l}x{d}-{dtype}" for b, h, q, l, d in SHAPES for dtype in DTYPES]


@pytest.mark.parametrize(
    ("batch", "heads", "q_len", "length", "dim", "dtype"), [(*shape, d) for shape in SHAPES for d in DTYPES], ids=_IDS
)
def test_the_fused_sink_rescale_matches_the_eager_chain(batch, heads, q_len, length, dim, dtype):
    args = f"{batch}, {heads}, {q_len}, {length}, {dim}, '{dtype}'"
    probe = _PROBE.format(check="sink_rescale_findings", marker=_MARKER, args=args)
    assert probe_findings(probe, _MARKER) == []


def test_the_comparison_catches_a_backward_that_drops_the_share_and_the_incoming_gradient():
    probe = _PROBE.format(check="control_findings", marker=_MARKER, args="")
    findings = probe_findings(probe, _MARKER)
    assert [finding.split(": ")[1].split(" differs")[0] for finding in findings] == [
        "row gradient",
        "share gradient",
    ], findings


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
