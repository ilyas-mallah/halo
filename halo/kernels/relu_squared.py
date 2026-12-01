"""``relu(x)^2`` (Nemotron-H's ``relu2``) as one Triton pass each way. The backward reads the saved output, which the
next projection saves anyway, so the activation keeps no tensor of its own: ``d/dx relu(x)^2 = 2 sqrt(relu(x)^2)``."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import nn
from transformers.activations import ReLUSquaredActivation

_BLOCK = 4096


# ``n`` changes with every receive; specialized, each class of it would compile its own binary mid-step.
@triton.jit(do_not_specialize=["n"])
def _relu_squared_fwd_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.maximum(tl.load(x_ptr + offs, mask=mask).to(tl.float32), 0.0)
    tl.store(out_ptr + offs, x * x, mask=mask)


@triton.jit(do_not_specialize=["n"])
def _relu_squared_bwd_kernel(out_ptr, grad_out_ptr, grad_x_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    out = tl.load(out_ptr + offs, mask=mask).to(tl.float32)
    grad_out = tl.load(grad_out_ptr + offs, mask=mask).to(tl.float32)
    tl.store(grad_x_ptr + offs, 2.0 * tl.sqrt(out) * grad_out, mask=mask)


class _ReluSquared(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        if x.is_cuda:
            out = torch.empty_like(x)
            _relu_squared_fwd_kernel[(triton.cdiv(x.numel(), _BLOCK),)](x, out, x.numel(), BLOCK=_BLOCK)
        else:
            out = torch.relu(x).square()
        ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> torch.Tensor:
        (out,) = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        if not out.is_cuda:
            return (2 * out.float().sqrt() * grad_out.float()).to(out.dtype)
        grad_x = torch.empty_like(out)
        _relu_squared_bwd_kernel[(triton.cdiv(out.numel(), _BLOCK),)](out, grad_out, grad_x, out.numel(), BLOCK=_BLOCK)
        return grad_x


def relu_squared(x: torch.Tensor) -> torch.Tensor:
    """``relu(x)^2`` in ``x``'s dtype, computed in fp32, whatever autocast is active."""
    return _ReluSquared.apply(x)


class ReluSquared(nn.Module):
    """:func:`relu_squared` as the module a family's ``act_fn`` holds."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return relu_squared(x)


def is_relu_squared_activation(act_fn: object) -> bool:
    """The class ``ACT2FN["relu2"]`` builds; a subclass may override its forward, so it does not count."""
    return type(act_fn) is ReLUSquaredActivation
