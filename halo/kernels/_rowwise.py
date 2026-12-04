"""Launch geometry and differentiation for rowwise Triton kernels."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

import torch
import triton
from torch.autograd.function import once_differentiable


def row_block(width: int) -> int:
    return min(512, cast(int, triton.next_power_of_2(width)))


def row_grid(rows: int, width: int) -> tuple[tuple[int, int], int]:
    block = row_block(width)
    return (rows, cast(int, triton.cdiv(width, block))), block


def validate_same_shape(first: torch.Tensor, *others: torch.Tensor) -> None:
    for tensor in others:
        if tensor.shape != first.shape:
            raise ValueError(f"rowwise input shape {tuple(tensor.shape)} does not match {tuple(first.shape)}")


@dataclass(frozen=True)
class RowwiseSpec:
    forward: Any
    backward: Any
    reduction: tuple[bool, ...] = ()  # Compile-time flags for kernels that save row statistics.
    backward_scalars: bool = True
    save_inputs: bool = True
    like_input: int = 0
    grad_dtype: torch.dtype | None = None
    finish: Callable[..., tuple[torch.Tensor, torch.Tensor | None]] | None = None

    def launch(self, x: torch.Tensor) -> tuple[tuple[int, ...], int, int]:
        width = x.shape[-1]
        rows = x.numel() // width
        if self.reduction:
            return (rows,), row_block(width), width
        grid, block = row_grid(rows, width)
        return grid, block, width


class Rowwise(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, spec: RowwiseSpec, scalars: tuple[int | float, ...], out_dtype: torch.dtype | None, *inputs: torch.Tensor
    ) -> torch.Tensor:
        tensors = tuple(t.contiguous() for t in inputs)
        x = tensors[0]
        grid, block, width = spec.launch(x)
        out = torch.empty_like(tensors[spec.like_input], dtype=out_dtype)
        saved = tensors
        if spec.reduction:
            parameter = tensors[-1]
            stats = torch.empty(grid[0], device=x.device, dtype=torch.float32)
            spec.forward[grid](x, parameter, out, stats, width, *scalars, *spec.reduction, BLOCK=block)
            saved = (*tensors, stats)
        else:
            spec.forward[grid](*tensors, out, width, *scalars, BLOCK=block)
        ctx.save_for_backward(*(saved if spec.save_inputs else ()))
        ctx.spec, ctx.scalars = spec, scalars
        ctx.input_dtypes = tuple(t.dtype for t in tensors)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        spec = ctx.spec
        grad_out = grad_out.contiguous()
        grid, block, width = spec.launch(grad_out)
        saved = ctx.saved_tensors
        scalars = ctx.scalars if spec.backward_scalars else ()
        if spec.reduction:
            x, parameter, stats = saved[0], saved[-2], saved[-1]
            dx = torch.empty_like(x, dtype=spec.grad_dtype)
            spec.backward[grid](grad_out, x, parameter, stats, dx, width, *scalars, *spec.reduction, BLOCK=block)
            grads = (dx,)
            if spec.finish is not None:
                grads = spec.finish(grad_out, x, parameter, stats, dx, ctx.needs_input_grad[-1])
        else:
            grads = tuple(torch.empty_like(grad_out, dtype=dtype) for dtype in ctx.input_dtypes)
            spec.backward[grid](grad_out, *saved, *grads, width, *scalars, BLOCK=block)
        return None, None, None, *grads
