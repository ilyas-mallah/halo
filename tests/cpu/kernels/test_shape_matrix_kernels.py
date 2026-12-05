"""The stack's Triton kernels at row counts off every tile and program boundary (one row, a few, a ragged tile, a
thousand), in a fresh interpreter, each against torch."""

import pytest

from tests.common.repo import probe_findings

_MARKER = "SHAPE_MATRIX_KERNEL_MISMATCHES:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.shape_matrix_kernels import interpreted_findings
print({_MARKER!r} + "|".join(interpreted_findings()))
"""


def test_the_casts_the_cross_entropy_and_the_fused_norm_agree_with_torch_at_every_row_count():
    assert probe_findings(_PROBE, _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
