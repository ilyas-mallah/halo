"""Forward and gradient parity for Inkling 2's gated output projection under the Triton interpreter and on CUDA."""

from __future__ import annotations

import torch

from halo.kernels.gated_output import fused_gated_output
from tests.common.numerics import fro_rel_err

# The GPU test's fp32 bound: the sigmoid and the multiply are exact in fp32 apart from the function's rounding.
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
    attn = torch.randn(rows, width, generator=gen, dtype=dtype, device=device)
    gate = torch.randn(rows, width, generator=gen, dtype=dtype, device=device)
    # Row 0 saturates the sigmoid, row 1 keeps it near its half, row 2 holds zeros in both inputs.
    gate[0] *= 8.0
    gate[1] *= 0.01
    gate[2] = 0
    attn[2] = 0
    return attn, gate


def _grad(rows: int, width: int, dtype: torch.dtype, device: torch.device | str) -> torch.Tensor:
    return torch.randn(
        rows, width, generator=torch.Generator(device=device).manual_seed(3), dtype=dtype, device=device
    )


def _eager(attn: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return (attn.float() * torch.sigmoid(gate.float())).to(attn.dtype)


def _differences(label: str, bound: float, pairs: tuple[tuple[str, torch.Tensor, torch.Tensor], ...]) -> list[str]:
    return [
        f"{label}: {name} differs from the eager chain by {error:.2e} (bound {bound:.0e})"
        for name, actual, reference in pairs
        if not (error := fro_rel_err(actual, reference)) <= bound
    ]


def gated_output_findings(rows: int, width: int, dtype_name: str, device: torch.device | str = "cpu") -> list[str]:
    """Empty when the fused gated output's forward and both gradients match the eager chain within the bound."""
    dtype, bound = _dtype(dtype_name), _bound(dtype_name)
    attn, gate = _inputs(rows, width, dtype, 0, device)
    attn, gate = attn.requires_grad_(True), gate.requires_grad_(True)
    grad = _grad(rows, width, dtype, device)
    out = fused_gated_output(attn, gate)
    out.backward(grad)

    ref_attn = attn.detach().clone().requires_grad_(True)
    ref_gate = gate.detach().clone().requires_grad_(True)
    reference = _eager(ref_attn, ref_gate)
    reference.backward(grad)
    return _differences(
        f"gated_output {dtype_name} {rows}x{width}",
        bound,
        (
            ("forward", out, reference),
            ("attn gradient", attn.grad, ref_attn.grad),
            ("gate gradient", gate.grad, ref_gate.grad),
        ),
    )


def control_findings() -> list[str]:
    """The comparison on a backward that drops the sigmoid's ``(1 - sigmoid)`` factor; it must be caught."""
    rows, width = SHAPES[2]
    device = torch.device("cpu")
    attn, gate = _inputs(rows, width, torch.float64, 2, device)
    dout = _grad(rows, width, torch.float64, device)
    sigmoid = torch.sigmoid(gate)
    dgate_wrong = dout * attn * sigmoid  # the correct chain rule has an extra (1 - sigmoid) factor
    dgate = dout * attn * sigmoid * (1 - sigmoid)
    return _differences("control", 1e-13, (("gate gradient", dgate_wrong, dgate),))
