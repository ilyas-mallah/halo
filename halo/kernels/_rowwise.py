"""Launch geometry and differentiation for rowwise Triton kernels."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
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
    # One ``[rows, 2 * width]`` input whose halves are read in place and whose gradient is one packed buffer.
    packed_halves: bool = False
    # Launch options riding every kernel this spec runs: ``enable_fp_fusion=False`` (TR-41) keeps Triton from
    # contracting ``a * b + c`` into one fma where eager rounds twice, so the kernel matches eager's rounding.
    launch_options: Mapping[str, Any] = field(default_factory=dict)

    def launch(self, x: torch.Tensor) -> tuple[tuple[int, ...], int, int]:
        width = x.shape[-1]
        if self.packed_halves:
            if width % 2:
                raise ValueError(f"packed rowwise input width {width} has no two halves")
            width //= 2
            rows = x.numel() // (2 * width)
        else:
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
        if spec.packed_halves:
            out = torch.empty((*x.shape[:-1], width), device=x.device, dtype=out_dtype or x.dtype)
        else:
            out = torch.empty_like(tensors[spec.like_input], dtype=out_dtype)
        saved = tensors
        if spec.reduction:
            parameter = tensors[-1]
            stats = torch.empty(grid[0], device=x.device, dtype=torch.float32)
            spec.forward[grid](x, parameter, out, stats, width, *scalars, *spec.reduction, BLOCK=block, **spec.launch_options)
            saved = (*tensors, stats)
        else:
            spec.forward[grid](*tensors, out, width, *scalars, BLOCK=block, **spec.launch_options)
        ctx.save_for_backward(*(saved if spec.save_inputs else ()))
        ctx.spec, ctx.scalars = spec, scalars
        ctx.input_dtypes = tuple(t.dtype for t in tensors)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        spec = ctx.spec
        grad_out = grad_out.contiguous()
        saved = ctx.saved_tensors
        scalars = ctx.scalars if spec.backward_scalars else ()
        if spec.packed_halves:
            (x,) = saved
            width = grad_out.shape[-1]
            rows = grad_out.numel() // width
            grid, block = row_grid(rows, width)
            grad = torch.empty_like(x)
            spec.backward[grid](grad_out, x, grad, width, *scalars, BLOCK=block, **spec.launch_options)
            return None, None, None, grad
        grid, block, width = spec.launch(grad_out)
        if spec.reduction:
            x, parameter, stats = saved[0], saved[-2], saved[-1]
            dx = torch.empty_like(x, dtype=spec.grad_dtype)
            spec.backward[grid](grad_out, x, parameter, stats, dx, width, *scalars, *spec.reduction, BLOCK=block)
            grads = (dx,)
            if spec.finish is not None:
                grads = spec.finish(grad_out, x, parameter, stats, dx, ctx.needs_input_grad[-1])
        else:
            grads = tuple(torch.empty_like(grad_out, dtype=dtype) for dtype in ctx.input_dtypes)
            spec.backward[grid](grad_out, *saved, *grads, width, *scalars, BLOCK=block, **spec.launch_options)
        return None, None, None, *grads
