"""The bf16 cross-entropy's parity with the fp32 path it replaces (Triton's interpreter, fresh process), and the Liger
release its kernel is forked from."""

import importlib.metadata
from types import SimpleNamespace

import pytest
import torch

from halo.kernels.bf16_cross_entropy import LIGER_FORKED_FROM, _FoldedCrossEntropy
from tests.common.repo import probe_findings

_MARKER = "BF16_CROSS_ENTROPY_MISMATCHES:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.bf16_cross_entropy_reference import interpreted_findings
print({_MARKER!r} + "|".join(interpreted_findings()))
"""


def test_the_bf16_plane_and_the_folded_scale_reproduce_the_fp32_path():
    """Both arms of the kernel, in a fresh interpreter: the per-row losses of a bf16 plane against its fp32 upcast,
    bit for bit; the folded gradient against the fp32 gradient times the same scalar, bit for bit; ignored rows zero in
    both; the values against Liger's plain cross-entropy arithmetic in float64 and against torch's own fp32
    cross-entropy, within two fp32 ulps on the loss and one on the stored plane; the logits left alone and the
    gradient in a plane of its own, the caller's scalar applied and skipped where declared; the token-accuracy count
    against torch's argmax, ties included; and no host read on the step."""
    assert probe_findings(_PROBE, _MARKER) == []


def test_the_fork_names_the_liger_release_it_was_read_from():
    """The kernel is a fork, so a Liger bump has to be re-read rather than inherited: this fails first."""
    assert importlib.metadata.version("liger-kernel") == LIGER_FORKED_FROM, (
        "re-read halo/kernels/bf16_cross_entropy.py against the installed liger_kernel/ops/cross_entropy.py, then set "
        "LIGER_FORKED_FROM to the release it now matches"
    )


def test_a_per_row_gradient_is_refused_rather_than_folded():
    """The plane holds one scalar's worth of scale, so a per-row upstream weight cannot land in it."""
    plane = torch.zeros(2, 4)
    ctx = SimpleNamespace(saved_tensors=(plane,), unit_upstream_scale=True)
    # The second gradient is the accuracy count's, which forward marks non-differentiable and no caller fills.
    assert _FoldedCrossEntropy.backward(ctx, torch.ones(()), None) == (plane, None, None, None, None, None, None)
    with pytest.raises(RuntimeError, match="one scalar from above"):
        _FoldedCrossEntropy.backward(ctx, torch.ones(2), None)


def test_the_callers_scalar_is_applied_unless_the_caller_declared_it_unit():
    """The scalar HF hands down is applied by default, and only a caller that proved it is ``1.0`` skips the pass over
    the plane. Same saved plane, two ctx states, so the difference is the declaration and nothing else."""
    plane = torch.full((2, 4), 3.0)
    applied = _FoldedCrossEntropy.backward(
        SimpleNamespace(saved_tensors=(plane,), unit_upstream_scale=False), torch.tensor(2.5)
    )
    assert torch.equal(applied[0], plane * 2.5)
    skipped = _FoldedCrossEntropy.backward(
        SimpleNamespace(saved_tensors=(plane,), unit_upstream_scale=True), torch.tensor(1.0)
    )
    # The declaration is not the skip: on a unit scalar the applied plane is the same values, bit for bit, so a caller
    # that declares it wrongly gets the gradient its false promise describes rather than a slightly different one.
    assert skipped[0] is plane
    applied_unit = _FoldedCrossEntropy.backward(
        SimpleNamespace(saved_tensors=(plane,), unit_upstream_scale=False), torch.tensor(1.0)
    )
    assert torch.equal(applied_unit[0], skipped[0])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
