#!/usr/bin/env python
"""The GLU plus down projection whose activation is recomputed in backward, against the stock pair that saves it: the
output and every gradient bit for bit, over fp64, fp32 and bf16 on the eager combine, and over fp32 and bf16 on the
Triton kernels, which run under the interpreter in a fresh process."""

import pytest

from tests.common.repo import probe_findings

_MARKER = "GLU_DOWN_RECOMPUTE_FINDINGS:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.glu_down_recompute_reference import {check}
print({marker!r} + "|".join({check}()))
"""


@pytest.mark.parametrize("check", ("eager_mismatches", "kernel_mismatches", "saved_bytes_findings"))
def test_the_recomputed_activation_changes_no_bit_and_saves_one_activation_less(check):
    """``saved_bytes_findings`` holds the saving to exactly the activation's bytes, bias folded or not."""
    assert probe_findings(_PROBE.format(check=check, marker=_MARKER), _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
