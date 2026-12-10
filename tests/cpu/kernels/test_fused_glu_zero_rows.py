#!/usr/bin/env python
"""A rank that receives no routed token reaches the GLU and the permute kernels with zero rows. They must hand back
empty tensors of the right shape and dtype, forward and backward, without a launch: one failed hidden point voids a
result, and a 1 to 3 token input leaves most of 8 EP ranks with nothing."""

import pytest
import torch

from halo.kernels import fused_glu
from halo.kernels.fused_glu import GluCombine
from tests.common.repo import probe_findings

WIDTHS = (64, 2880)
EXPERTS = 4
_MARKER = "ZERO_ROW_FINDINGS:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.fused_glu_zero_rows import zero_row_findings
print({marker!r} + "|".join(zero_row_findings()))
"""


class _Launches:
    """In place of a Triton kernel: records each launch and writes nothing."""

    def __init__(self) -> None:
        self.grids: list[tuple[int, ...]] = []

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.grids.append(tuple(grid))


@pytest.fixture
def launches(monkeypatch) -> _Launches:
    recorded = _Launches()
    monkeypatch.setattr(fused_glu, "_glu_fwd_kernel", recorded)
    monkeypatch.setattr(fused_glu, "_glu_bwd_kernel", recorded)
    return recorded


def _halves(rows: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    return tuple(torch.randn(rows, width).to(torch.bfloat16).requires_grad_() for _ in range(2))


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("with_bias", (False, True))
def test_the_glu_launches_no_kernel_at_zero_rows(launches, width, with_bias):
    gate, up = _halves(0, width)
    biases = [torch.randn(EXPERTS, width).to(torch.bfloat16).requires_grad_() for _ in range(2)]
    extra = (*biases, torch.empty(0, dtype=torch.long)) if with_bias else ()
    out = fused_glu._FusedGLU.apply(gate, up, GluCombine.gptoss(1.702, 7.0), *extra)
    assert (out.shape, out.dtype) == ((0, width), torch.bfloat16)
    out.backward(torch.empty_like(out))
    assert gate.grad.shape == up.grad.shape == (0, width)
    if with_bias:
        assert all(torch.count_nonzero(bias.grad) == 0 and bias.grad.shape == (EXPERTS, width) for bias in biases)
    assert launches.grids == []


@pytest.mark.parametrize("width", WIDTHS)
def test_the_packed_glu_launches_no_kernel_at_zero_rows(launches, width):
    gate_up = torch.randn(0, 2 * width).to(torch.bfloat16).requires_grad_()
    out = fused_glu._FusedPackedGLU.apply(gate_up, GluCombine.gptoss(1.702, 7.0))
    assert (out.shape, out.dtype) == ((0, width), torch.bfloat16)
    out.backward(torch.empty_like(out))
    assert gate_up.grad.shape == (0, 2 * width)
    assert launches.grids == []


def test_the_glu_still_launches_at_one_row(launches):
    """The zero-row return must not swallow a real row: one row, forward and backward, is two launches."""
    gate, up = _halves(1, 64)
    out = fused_glu._FusedGLU.apply(gate, up, GluCombine.gptoss(1.702, 7.0))
    out.backward(torch.zeros_like(out))
    assert len(launches.grids) == 2


def test_the_kernels_and_the_expert_biases_at_zero_rows_run_under_the_interpreter():
    """The real kernels, not stubs, at 0, 1 and 3 rows against the eager combine, empty comparisons included (the GPU
    probe's own empty-tensor ``max()`` is what first read as a GLU raise)."""
    assert probe_findings(_PROBE.format(marker=_MARKER), _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
