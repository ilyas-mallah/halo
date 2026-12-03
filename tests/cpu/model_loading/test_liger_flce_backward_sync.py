"""The fused-loss backward patch (``halo/model_loading/liger/cross_entropy.py``): Liger's backward tests
``torch.equal(grad_output, torch.tensor(1.0))``, an upload that blocks the host until the queue drains, and
``_scale_gradients_on_device`` always multiplies on the device instead. Triton's interpreter cannot run Liger's scale
kernel here, so a torch emulation of it stands in on both sides and the launches are compared: the stock function and
the patch must launch the same kernel the same way at every ``grad_output`` but 1.0, which stock skips and the patch
multiplies by. ``tests/gpu/kernels/test_liger_flce_backward_no_sync.py`` runs the real kernel."""

import inspect

import pytest
import torch
from liger_kernel.ops import fused_linear_cross_entropy as liger_flce_ops

from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.cross_entropy import patch_fused_linear_cross_entropy_backward

_ARGUMENTS = ["grad_output", "grad_input", "grad_weight", "grad_bias"]
# Read at collection, before any test builds a fused forward and installs the patch.
_LIGER_BACKWARD = liger_flce_ops.fused_linear_cross_entropy_backward


class _EmulatedScaleKernel:
    """``element_mul_kernel[grid](x, stride, grad_output, n_cols, BLOCK_SIZE=, num_warps=)`` on torch tensors: each
    program scales one row in fp32 and stores it back in the tensor's dtype."""

    def __init__(self):
        self.launches = []

    def __getitem__(self, grid):
        def launch(x, stride, grad_output, n_cols, *, BLOCK_SIZE, num_warps):
            self.launches.append((grid, stride, n_cols, BLOCK_SIZE, num_warps))
            flat = x.view(-1)
            for row in range(grid[0]):
                span = flat[row * stride : row * stride + n_cols]
                span.copy_((span.float() * grad_output.float()).to(x.dtype))

        return launch


@pytest.fixture
def emulated_kernel(monkeypatch):
    kernel = _EmulatedScaleKernel()
    monkeypatch.setattr(cross_entropy, "element_mul_kernel", kernel)
    monkeypatch.setattr(liger_flce_ops, "element_mul_kernel", kernel)
    return kernel


def _gradients(dtype: torch.dtype, with_bias: bool):
    torch.manual_seed(0)
    parts = [torch.randn(6, 40).to(dtype), torch.randn(50, 40).to(dtype), torch.randn(50).to(dtype)]
    parts[0].view(-1)[:3] = torch.tensor([0.0, -0.0, torch.finfo(dtype).tiny], dtype=dtype)
    return parts if with_bias else parts[:2] + [None]


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.view(torch.int16 if tensor.dtype == torch.bfloat16 else torch.int32)


def _clone(parts):
    return [None if part is None else part.clone() for part in parts]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("value", [0.5, 0.3, 1 / 1024, -2.0, 0.0])
def test_same_launches_and_gradients_as_liger_for_a_scaled_gradient(emulated_kernel, dtype, with_bias, value):
    grad_output = torch.tensor(value, dtype=torch.float32)
    parts = _gradients(dtype, with_bias)

    stock = _LIGER_BACKWARD(grad_output, *_clone(parts))
    stock_launches, emulated_kernel.launches = emulated_kernel.launches, []
    patched = cross_entropy._scale_gradients_on_device(grad_output, *_clone(parts))

    assert emulated_kernel.launches == stock_launches
    assert len(stock_launches) == 2 + with_bias
    for want, got in zip(stock, patched, strict=True):
        assert (want is None) == (got is None)
        if want is not None:
            assert torch.equal(_bits(want), _bits(got))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("with_bias", [False, True])
def test_unit_gradient_leaves_every_gradient_bitwise_unchanged(emulated_kernel, dtype, with_bias):
    parts = _gradients(dtype, with_bias)
    stock = _LIGER_BACKWARD(torch.tensor(1.0), *_clone(parts))
    assert emulated_kernel.launches == []  # stock's shortcut
    patched = cross_entropy._scale_gradients_on_device(torch.tensor(1.0), *_clone(parts))
    assert len(emulated_kernel.launches) == 2 + with_bias
    for original, want, got in zip(parts, stock, patched, strict=True):
        assert (original is None) == (got is None)
        if original is not None:
            assert torch.equal(_bits(original), _bits(want))
            assert torch.equal(_bits(original), _bits(got))


def test_the_patch_stands_in_for_a_function_of_the_same_signature():
    """Fails when a Liger release changes the function this patch replaces."""
    assert list(inspect.signature(_LIGER_BACKWARD).parameters) == _ARGUMENTS
    assert list(inspect.signature(cross_entropy._scale_gradients_on_device).parameters) == _ARGUMENTS


def test_patch_replaces_the_backward_liger_calls_and_is_idempotent(monkeypatch):
    monkeypatch.setattr(liger_flce_ops, "fused_linear_cross_entropy_backward", _LIGER_BACKWARD)
    patch_fused_linear_cross_entropy_backward()
    patch_fused_linear_cross_entropy_backward()
    assert liger_flce_ops.fused_linear_cross_entropy_backward is cross_entropy._scale_gradients_on_device


def test_building_the_fused_forward_installs_the_patch(monkeypatch):
    monkeypatch.setattr(liger_flce_ops, "fused_linear_cross_entropy_backward", object())
    cross_entropy.build_lce_forward()
    assert liger_flce_ops.fused_linear_cross_entropy_backward is cross_entropy._scale_gradients_on_device


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
