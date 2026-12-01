"""ReLU squared with the same forward and backward rounding as the two PyTorch operators."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import torch
import triton
import triton.language as tl
from transformers.activations import ReLUSquaredActivation


# Eight warps per 1024 elements reach the HBM copy rate on H100, four warps run at 0.4 of it.
_WARPS = 8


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
        launch = cast(Callable[..., None], _relu_squared_kernel[(triton.cdiv(x.numel(), 1024),)])
        launch(x, x, out, x.numel(), BACKWARD=False, CAST_SQUARE=cast_square, BLOCK=1024, num_warps=_WARPS)
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (x,) = ctx.saved_tensors
        dx = torch.empty_like(x)
        launch = cast(Callable[..., None], _relu_squared_kernel[(triton.cdiv(x.numel(), 1024),)])
        launch(
            x, dy.contiguous(), dx, x.numel(), BACKWARD=True, CAST_SQUARE=ctx.cast_square, BLOCK=1024, num_warps=_WARPS
        )
        return dx, None


class FusedReLUSquared(ReLUSquaredActivation):
    """Use one launch per direction on contiguous CUDA tensors."""

    def __init__(self, *, warm_backward: bool = False) -> None:
        super().__init__()
        self._warm_backward = warm_backward
        self._warmed: set[tuple[torch.device, torch.dtype, bool]] = set()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and x.numel() and x.is_contiguous() and x.dtype in (torch.float16, torch.bfloat16, torch.float32):
            cast_square = x.dtype != torch.float32 and torch.is_autocast_enabled("cuda")
            if self._warm_backward:
                self._warm(x, cast_square)
            return _ReLUSquared.apply(x, cast_square)
        return super().forward(x)

    def _warm(self, x: torch.Tensor, cast_square: bool) -> None:
        key = (x.device, x.dtype, cast_square)
        if key in self._warmed:
            return
        # A reentrant checkpoint can reach the shared expert first with gradients disabled.
        with (
            torch.inference_mode(False),
            torch.enable_grad(),
            torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
        ):
            probe = torch.zeros(1024, device=x.device, dtype=x.dtype, requires_grad=True)
            torch.autograd.grad(_ReLUSquared.apply(probe, cast_square).sum(), probe)
        self._warmed.add(key)
