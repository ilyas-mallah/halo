"""The stack's kernels at the hidden point row counts: the Triton kernels in a fresh interpreter, and the clip's
coefficient on the gradients an empty window and a non finite one leave."""

import pytest
import torch

from halo.trainers.parallelism.grad_clipping import clip_coefficient
from tests.common.repo import probe_findings

_MARKER = "HIDDEN_POINT_KERNEL_MISMATCHES:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.hidden_point_kernels import interpreted_findings
print({_MARKER!r} + "|".join(interpreted_findings()))
"""


def test_the_loss_the_fused_norm_and_the_optimizer_hold_at_every_hidden_point_row_count():
    assert probe_findings(_PROBE, _MARKER) == []


@pytest.mark.parametrize(
    ("norm", "expected"), [(0.0, 1.0), (0.5, 1.0), (4.0, 0.25), (float("nan"), 1.0), (float("inf"), 0.0)]
)
def test_the_clip_coefficient_is_finite_for_an_empty_window_and_a_non_finite_norm(norm, expected):
    """An all ignored window leaves a zero gradient and a zero norm: the coefficient is 1, not 1 / 0. A NaN norm leaves
    the gradients as they are for the step skip to read, and an infinite one scales them to zero."""
    coefficient = clip_coefficient(1.0, torch.tensor(norm))
    assert torch.isfinite(coefficient) and float(coefficient) == pytest.approx(expected, rel=1e-5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
