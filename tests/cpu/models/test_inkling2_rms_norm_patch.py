"""Inkling 2's fused RMS norm: the patch reaches both modeling modules (Inkling 2 and its looped copy), keeps the
eager forward on CPU bit-identical to upstream, and gates the fused kernel to CUDA. The Triton kernel's own forward and
backward against upstream are proven on GPU (``tests/gpu/kernels/test_inkling2_rms_norm.py``); CPU can only hold the
dispatch and the eager fallback, which is what the CPU tier runs."""

import importlib.util

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels.rms_norm import supports_fused_rms_norm
from halo.models.families.inkling2 import apply_inkling2_patches

_HIDDEN = 48
_EPS = 1e-5


def _pristine_forwards(module):
    """The RMS norm forwards transformers ships, off a second execution of the module: patching replaces the imported
    class's forward process-wide, so an earlier test in the session may have installed ours."""
    spec = importlib.util.find_spec(module.__name__)
    pristine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pristine)
    return pristine


@pytest.mark.parametrize(
    ("modeling", "weighted_name", "unweighted_name"),
    [
        (inkling2_modeling, "Inkling2RMSNorm", "Inkling2UnweightedRMSNorm"),
        (inkling2_loop_modeling, "Inkling2LoopRMSNorm", "Inkling2LoopUnweightedRMSNorm"),
    ],
    ids=["inkling2", "inkling2_loop"],
)
def test_the_patch_reaches_both_norms_of_each_module(modeling, weighted_name, unweighted_name):
    apply_inkling2_patches()
    pristine = _pristine_forwards(modeling)
    assert getattr(modeling, weighted_name).forward is not getattr(pristine, weighted_name).forward
    assert getattr(modeling, unweighted_name).forward is not getattr(pristine, unweighted_name).forward


def test_supports_fused_rms_norm_holds_cuda_only():
    assert not supports_fused_rms_norm(torch.zeros(1, 8))
    assert not supports_fused_rms_norm(torch.zeros(1, 8, dtype=torch.bfloat16))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_the_weighted_eager_fallback_is_bitwise(dtype):
    pristine = _pristine_forwards(inkling2_modeling)
    upstream = pristine.Inkling2RMSNorm.forward
    reference = inkling2_modeling.Inkling2RMSNorm(_HIDDEN, _EPS)
    patched = inkling2_modeling.Inkling2RMSNorm(_HIDDEN, _EPS)
    with torch.no_grad():
        reference.weight.copy_(torch.randn(_HIDDEN, generator=torch.Generator().manual_seed(1)) * 0.2)
        patched.weight.copy_(reference.weight)
    reference = reference.to(dtype)
    patched = patched.to(dtype)
    x = torch.randn(3, 5, _HIDDEN, generator=torch.Generator().manual_seed(2)).to(dtype)
    assert torch.equal(patched(x), upstream(reference, x))


def test_the_unweighted_eager_fallback_is_bitwise():
    pristine = _pristine_forwards(inkling2_loop_modeling)
    upstream = pristine.Inkling2LoopUnweightedRMSNorm.forward
    module = inkling2_loop_modeling.Inkling2LoopUnweightedRMSNorm(eps=_EPS)
    for dtype in (torch.float32, torch.bfloat16):
        x = torch.randn(2, 7, _HIDDEN, generator=torch.Generator().manual_seed(3)).to(dtype)
        assert torch.equal(module(x), upstream(module, x))


def test_apply_is_idempotent():
    apply_inkling2_patches()
    installed = inkling2_modeling.Inkling2RMSNorm.forward
    apply_inkling2_patches()
    assert inkling2_modeling.Inkling2RMSNorm.forward is installed


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
