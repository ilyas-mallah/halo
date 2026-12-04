"""Parity for the RMSNorm weight gradient across all leading dimensions."""

import pytest
import torch

from halo.kernels.rms_norm import _weight_gradient


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [(1, 7, 17), (3, 5, 17), (3, 1371, 17)])
def test_weight_gradient_sums_every_normalized_row(shape, dtype):
    rng = torch.Generator().manual_seed(7)
    x = torch.randn(shape, generator=rng, dtype=dtype)
    grad_out = torch.randn(shape, generator=rng, dtype=dtype)
    weight = torch.randn(shape[-1], generator=rng, dtype=dtype).requires_grad_()
    rstd = torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + 1e-5)
    reference = (x.float() * rstd * weight.float()).to(dtype)
    (expected,) = torch.autograd.grad(reference, weight, grad_out)
    actual = _weight_gradient(grad_out, x, rstd.flatten(), weight)
    torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
