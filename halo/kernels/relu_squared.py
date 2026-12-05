"""ReLU squared in one launch per direction. The forward rounds as the two PyTorch operators do and returns the input's
dtype under autocast too; the backward reads the saved output, which the next projection saves anyway, so the
activation holds no tensor of its own: ``d/dx relu(x)^2 = 2 sqrt(relu(x)^2)``."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import torch
import triton
import triton.language as tl
from transformers.activations import ReLUSquaredActivation

from halo.kernels.triton_launch import install_cached_launch

# Eight warps per 1024 elements reach the HBM copy rate on H100, four warps run at 0.4 of it.
_WARPS = 8


@install_cached_launch
@triton.jit(do_not_specialize=["n"])
def _relu_squared_kernel(
    x_ptr,
    dy_ptr,
    out_ptr,
    n,
    BACKWARD: tl.constexpr,
    CAST_SQUARE: tl.constexpr,
    BLOCK: tl.constexpr,
    FROM_OUTPUT: tl.constexpr = False,
):
    """``FROM_OUTPUT`` reads the forward's output at ``x_ptr`` in the backward instead of its input."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + i, mask=i < n, other=0).to(tl.float32)
    if BACKWARD:
        dy = tl.load(dy_ptr + i, mask=i < n, other=0).to(tl.float32)
        if FROM_OUTPUT:
            out = tl.where(x <= 0, 0.0, 2.0 * tl.sqrt(x) * dy)
        else:
            slope = x * 2.0
            if not CAST_SQUARE:
                slope = slope.to(x_ptr.dtype.element_ty).to(tl.float32)
            out = tl.where(x <= 0, 0.0, slope * dy)
    else:
        y = tl.where(x <= 0, 0.0, x)
        out = y * y
    tl.store(out_ptr + i, out, mask=i < n)


def _launch(x: torch.Tensor, dy: torch.Tensor, out: torch.Tensor, *, backward: bool) -> None:
    launch = cast(Callable[..., None], _relu_squared_kernel[(triton.cdiv(x.numel(), 1024),)])
    launch(x, dy, out, x.numel(), BACKWARD=backward, CAST_SQUARE=False, BLOCK=1024, FROM_OUTPUT=True, num_warps=_WARPS)


class _ReLUSquared(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor):
        # The backward reads the saved output: fp16 squares to inf from 256 up and its gradient is inf, so the
        # output-only save is a bf16 contract; every other dtype runs the eager operators.
        assert x.dtype is torch.bfloat16, f"the output-only relu squared save is bf16 only, got {x.dtype}"
        out = torch.empty_like(x)
        _launch(x, x, out, backward=False)
        ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (out,) = ctx.saved_tensors
        dx = torch.empty_like(out)
        _launch(out, dy.contiguous(), dx, backward=True)
        return dx


class FusedReLUSquared(ReLUSquaredActivation):
    """One launch per direction on contiguous bf16 CUDA tensors. Under autocast the output keeps the input's dtype,
    where eager's square returns fp32 that the next projection casts back. bf16 only: fp16 squares to inf from 256
    up and the backward reads that saved output, so fp16 and every other dtype run the eager operators.

    The output-only save's slope is wrong where the square leaves bf16 (below 2**-67 it underflows to zero, from
    2**64 up it overflows to inf), where eager's forward makes the same 0 or inf. The loss slice's relu2 inputs
    measure 2e-9 to 6.75 over the gate's 200 steps, 12 and 18 orders inside those edges, and a guard would read a
    range back per call, so the window stays documented rather than guarded."""

    def __init__(self, *, warm_backward: bool = False) -> None:
        super().__init__()
        self._warm_backward = warm_backward
        self._warmed: set[tuple[torch.device, torch.dtype]] = set()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and x.numel() and x.is_contiguous() and x.dtype is torch.bfloat16:
            if self._warm_backward:
                self._warm(x)
            return _ReLUSquared.apply(x)
        return super().forward(x)

    def _warm(self, x: torch.Tensor) -> None:
        key = (x.device, x.dtype)
        if key in self._warmed:
            return
        # A reentrant checkpoint can reach the shared expert first with gradients disabled.
        with (
            torch.inference_mode(False),
            torch.enable_grad(),
            torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
        ):
            probe = torch.zeros(1024, device=x.device, dtype=x.dtype, requires_grad=True)
            torch.autograd.grad(_ReLUSquared.apply(probe).sum(), probe)
        self._warmed.add(key)
