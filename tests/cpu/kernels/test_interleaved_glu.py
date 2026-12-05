#!/usr/bin/env python
"""The fused GLU kernels over the interleaved ``[gate, up]`` preactivation of the quack expert path: the strided launch
is the contiguous launch, bit for bit, forward and backward."""

import pytest

from tests.common.repo import probe_findings

_MARKER = "INTERLEAVED_GLU_FINDINGS:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.interleaved_glu_reference import interleaved_mismatches
print({marker!r} + "|".join(interleaved_mismatches()))
"""


def test_the_column_stride_two_launch_is_the_contiguous_launch():
    assert probe_findings(_PROBE.format(marker=_MARKER), _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
