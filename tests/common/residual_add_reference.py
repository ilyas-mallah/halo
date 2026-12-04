"""Forward and gradient parity for Inkling 2's residual adds under the Triton interpreter and on CUDA."""

from __future__ import annotations

from functools import partial

import torch

from halo.kernels.residual_add import fused_residual_add, fused_residual_downcast
from tests.common.numerics import fro_rel_err

# The GPU test's fp32 bound: the sum is exact in fp32 apart from the add's rounding.
_FP32 = 1e-6
# bf16: the gradients store back into bf16 leaves, so a rounding boundary moves a value in at most a few columns.
_BF16 = 2e-2
# (rows, width): 16 and 7 are single column blocks; 1024 and 2304 span a masked tail.
SHAPES = ((7, 16), (128, 1024), (128, 2304), (128, 7))
DTYPES = ("fp32", "bf16")


def _dtype(name: str) -> torch.dtype:
    return torch.float32 if name == "fp32" else torch.bfloat16


def _bound(name: str) -> float:
    return _FP32 if name == "fp32" else _BF16


def _inputs(
    rows: int, width: int, dtype: torch.dtype, seed: int, device: torch.device | str
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randn(rows, width, generator=gen, dtype=dtype, device=device),
        torch.randn(rows, width, generator=gen, dtype=dtype, device=device),
    )


def _grad(rows: int, width: int, dtype: torch.dtype, device: torch.device | str) -> torch.Tensor:
    return torch.randn(
        rows, width, generator=torch.Generator(device=device).manual_seed(3), dtype=dtype, device=device
    )


def _eager_add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a.float() + b.float()


def _eager_downcast(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a + b).to(b.dtype)


def _differences(label: str, bound: float, pairs: tuple[tuple[str, torch.Tensor, torch.Tensor], ...]) -> list[str]:
    return [
        f"{label}: {name} differs from the eager chain by {error:.2e} (bound {bound:.0e})"
        for name, actual, reference in pairs
        if not (error := fro_rel_err(actual, reference)) <= bound
    ]


def _forward_and_gradients(
    a: torch.Tensor, b: torch.Tensor, grad: torch.Tensor, fused, eager
) -> tuple[torch.Tensor, ...]:
    a, b = a.requires_grad_(True), b.requires_grad_(True)
    out = fused(a, b)
    out.backward(grad)

    ref_a = a.detach().clone().requires_grad_(True)
    ref_b = b.detach().clone().requires_grad_(True)
    ref_out = eager(ref_a, ref_b)
    ref_out.backward(grad)
    return out, ref_out, a.grad, ref_a.grad, b.grad, ref_b.grad


def residual_add_findings(rows: int, width: int, dtype_name: str, device: torch.device | str = "cpu") -> list[str]:
    """Empty when the fused fp32 sum's forward and both gradients match the eager chain within the bound."""
    dtype, bound = _dtype(dtype_name), _bound(dtype_name)
    a, b = _inputs(rows, width, dtype, 0, device)
    grad = _grad(rows, width, torch.float32, device)
    out, ref_out, ga, gra, gb, grb = _forward_and_gradients(a, b, grad, fused_residual_add, _eager_add)
    return _differences(
        f"residual_add {dtype_name} {rows}x{width}",
        bound,
        (("forward", out, ref_out), ("a gradient", ga, gra), ("b gradient", gb, grb)),
    )


def residual_downcast_findings(
    rows: int, width: int, dtype_name: str, device: torch.device | str = "cpu"
) -> list[str]:
    """Empty when the fused fp32-then-cast sum's forward and both gradients match the eager chain within the bound."""
    dtype, bound = _dtype(dtype_name), _bound(dtype_name)
    a, _ = _inputs(rows, width, torch.float32, 0, device)
    _, b = _inputs(rows, width, dtype, 0, device)
    grad = _grad(rows, width, dtype, device)
    fused = partial(fused_residual_downcast, dtype=dtype)
    out, ref_out, ga, gra, gb, grb = _forward_and_gradients(a, b, grad, fused, _eager_downcast)
    return _differences(
        f"residual_downcast {dtype_name} {rows}x{width}",
        bound,
        (("forward", out, ref_out), ("residual gradient", ga, gra), ("hidden gradient", gb, grb)),
    )


def control_findings() -> list[str]:
    """The comparison on an add backward that drops the first input's gradient; it must be caught."""
    rows, width = SHAPES[2]
    device = torch.device("cpu")
    a, _ = _inputs(rows, width, torch.float32, 2, device)
    dout = _grad(rows, width, torch.float32, device)
    da_wrong = torch.zeros_like(dout)  # the correct chain rule carries the whole dout through to a
    da = dout.to(a.dtype)
    return _differences("control", 1e-13, (("a gradient", da_wrong, da),))
