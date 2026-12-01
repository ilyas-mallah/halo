"""ReLU squared with the same forward and backward rounding as the two PyTorch operators."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from transformers.activations import ReLUSquaredActivation


@triton.jit(do_not_specialize=["n"])
def _relu_squared_kernel(
    x_ptr, dy_ptr, out_ptr, n, BACKWARD: tl.constexpr, CAST_SQUARE: tl.constexpr, BLOCK: tl.constexpr
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + i, mask=i < n, other=0).to(tl.float32)
    if BACKWARD:
        dy = tl.load(dy_ptr + i, mask=i < n, other=0).to(tl.float32)
        slope = x * 2.0
        if not CAST_SQUARE:
            slope = slope.to(x_ptr.dtype.element_ty).to(tl.float32)
        out = tl.where(x <= 0, 0.0, slope * dy)
    else:
        y = tl.where(x <= 0, 0.0, x)
        out = y * y
    tl.store(out_ptr + i, out, mask=i < n)


class _ReLUSquared(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, cast_square: bool):
        ctx.save_for_backward(x)
        ctx.cast_square = cast_square
        out = torch.empty_like(x, dtype=torch.float32 if cast_square else x.dtype)
        _relu_squared_kernel[(triton.cdiv(x.numel(), 1024),)](
            x, x, out, x.numel(), BACKWARD=False, CAST_SQUARE=cast_square, BLOCK=1024
        )
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (x,) = ctx.saved_tensors
        dx = torch.empty_like(x)
        _relu_squared_kernel[(triton.cdiv(x.numel(), 1024),)](
            x, dy.contiguous(), dx, x.numel(), BACKWARD=True, CAST_SQUARE=ctx.cast_square, BLOCK=1024
        )
        return dx, None


class FusedReLUSquared(ReLUSquaredActivation):
    """Use one launch per direction on contiguous CUDA tensors."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and x.numel() and x.is_contiguous() and x.dtype in (torch.float16, torch.bfloat16, torch.float32):
            return _ReLUSquared.apply(x, x.dtype != torch.float32 and torch.is_autocast_enabled("cuda"))
        return super().forward(x)
