"""The fused-loss backward patch (``halo/model_loading/liger/cross_entropy.py``): Liger's backward tests
``torch.equal(grad_output, torch.tensor(1.0))``, an upload that blocks the host until the queue drains, and
``_scale_gradients_on_device`` always multiplies on the device instead. The scale kernel runs on CPU tensors under
``TRITON_INTERPRET=1``, which has to be set before triton is imported, so the comparison against Liger's own function
runs in a child process."""

import inspect
import os
import subprocess
import sys
import textwrap

import pytest
from liger_kernel.ops import fused_linear_cross_entropy as liger_flce_ops

from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.cross_entropy import patch_fused_linear_cross_entropy_backward

_COMPARE_AGAINST_LIGER = textwrap.dedent(
    """
    import torch
    from liger_kernel.ops import fused_linear_cross_entropy as ops
    from halo.model_loading.liger.cross_entropy import _scale_gradients_on_device

    liger_backward = ops.fused_linear_cross_entropy_backward
    torch.manual_seed(0)
    for dtype in (torch.bfloat16, torch.float32):
        for value in (1.0, 0.5, 0.3, 1 / 3, -2.0, 0.0, 3.0e-3):
            for with_bias in (False, True):
                parts = (torch.randn(6, 40).to(dtype), torch.randn(50, 40).to(dtype))
                parts += (torch.randn(50).to(dtype) if with_bias else None,)
                grad_output = torch.tensor(value, dtype=torch.float32)
                expected = liger_backward(grad_output, *(None if p is None else p.clone() for p in parts))
                actual = _scale_gradients_on_device(grad_output, *(None if p is None else p.clone() for p in parts))
                bits = torch.int16 if dtype == torch.bfloat16 else torch.int32
                for want, got in zip(expected, actual):
                    assert (want is None) == (got is None)
                    if want is not None:
                        assert want.dtype == got.dtype
                        assert torch.equal(want.view(bits), got.view(bits)), (dtype, value, with_bias)
    print("bitwise equal to Liger's backward")
    """
)


def test_scaling_is_bitwise_equal_to_liger_backward_for_unit_and_other_gradients():
    result = subprocess.run(
        [sys.executable, "-c", _COMPARE_AGAINST_LIGER],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "bitwise equal" in result.stdout


def test_patch_replaces_the_backward_liger_calls_and_keeps_its_signature():
    original = liger_flce_ops.fused_linear_cross_entropy_backward
    try:
        patch_fused_linear_cross_entropy_backward()
        patch_fused_linear_cross_entropy_backward()
        assert liger_flce_ops.fused_linear_cross_entropy_backward is cross_entropy._scale_gradients_on_device
        names = list(inspect.signature(cross_entropy._scale_gradients_on_device).parameters)
        assert names == ["grad_output", "grad_input", "grad_weight", "grad_bias"]
    finally:
        liger_flce_ops.fused_linear_cross_entropy_backward = original


def test_liger_backward_keeps_the_signature_the_patch_replaces():
    """Fails when a Liger release changes the function this patch stands in for."""
    original = liger_flce_ops.fused_linear_cross_entropy_backward
    if original is cross_entropy._scale_gradients_on_device:
        pytest.skip("already patched by an earlier test in this process")
    assert list(inspect.signature(original).parameters) == ["grad_output", "grad_input", "grad_weight", "grad_bias"]


def test_building_the_fused_forward_installs_the_patch():
    original = liger_flce_ops.fused_linear_cross_entropy_backward
    try:
        liger_flce_ops.fused_linear_cross_entropy_backward = original
        cross_entropy.build_lce_forward()
        assert liger_flce_ops.fused_linear_cross_entropy_backward is cross_entropy._scale_gradients_on_device
    finally:
        liger_flce_ops.fused_linear_cross_entropy_backward = original


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
