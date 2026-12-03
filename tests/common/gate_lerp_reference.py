"""Inkling-2-Mini's fused gate lerp under Triton's interpreter on CPU: forward and four gradients against the eager fp32
mix the GPU test also holds it to. Imported only by a process that set ``TRITON_INTERPRET=1`` before
``halo.kernels.gate_lerp``."""

from __future__ import annotations

import torch

from halo.kernels.gate_lerp import fused_gate_lerp
from tests.common.numerics import fro_rel_err

# The GPU test's fp32 bound: the mix is exact in fp32 apart from the add/multiply rounding order.
_FP32 = 1e-6
# Row counts and widths the interpreter runs quickly: 2304 spans five column blocks with a masked tail, 16 and 7 one.
SHAPES = ((7, 16), (128, 1024), (128, 2304), (128, 7))


def _inputs(rows: int, width: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    forget = torch.randn(rows, width, generator=gen)
    gain = torch.randn(rows, width, generator=gen)
    hidden = torch.randn(rows, width, generator=gen)
    message = torch.randn(rows, width, generator=gen)
    # Row 0 saturates the gates (forget near 1, gain large); row 1 stays near zero; row 2 is all zero.
    forget[0] *= 8.0
    gain[0] *= 8.0
    forget[1] *= 0.01
    gain[1] *= 0.01
    forget[2] = 0
    gain[2] = 0
    return forget, gain, hidden, message


def _grad(rows: int, width: int) -> torch.Tensor:
    return torch.randn(rows, width, generator=torch.Generator().manual_seed(3))


def _eager(forget: torch.Tensor, gain: torch.Tensor, hidden: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    return (1.0 - forget) * hidden + gain * message


def _differences(label: str, pairs: tuple[tuple[str, torch.Tensor, torch.Tensor], ...]) -> list[str]:
    return [
        f"{label}: {name} differs from the eager chain by {error:.2e} (bound {_FP32:.0e})"
        for name, actual, reference in pairs
        if (error := fro_rel_err(actual, reference)) > _FP32
    ]


def gate_lerp_findings(rows: int, width: int) -> list[str]:
    """Empty when the fused gate lerp's forward and four gradients match the eager mix within ``_FP32``."""
    forget, gain, hidden, message = _inputs(rows, width, 0)
    forget, gain = forget.requires_grad_(True), gain.requires_grad_(True)
    hidden, message = hidden.requires_grad_(True), message.requires_grad_(True)
    grad = _grad(rows, width)
    out = fused_gate_lerp(forget, gain, hidden, message)
    out.backward(grad)

    reference_forget = forget.detach().clone().requires_grad_(True)
    reference_gain = gain.detach().clone().requires_grad_(True)
    reference_hidden = hidden.detach().clone().requires_grad_(True)
    reference_message = message.detach().clone().requires_grad_(True)
    reference = _eager(reference_forget, reference_gain, reference_hidden, reference_message)
    reference.backward(grad)
    return _differences(
        f"gate_lerp {rows}x{width}",
        (
            ("forward", out, reference),
            ("forget gradient", forget.grad, reference_forget.grad),
            ("gain gradient", gain.grad, reference_gain.grad),
            ("hidden gradient", hidden.grad, reference_hidden.grad),
            ("message gradient", message.grad, reference_message.grad),
        ),
    )


def _kernel_math(
    forget: torch.Tensor, gain: torch.Tensor, hidden: torch.Tensor, message: torch.Tensor, dout: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The kernel body in fp64: the mix and its four chain rules, written with the kernel's product order."""
    forget, gain, hidden, message, dout = (
        forget.double(),
        gain.double(),
        hidden.double(),
        message.double(),
        dout.double(),
    )
    out = (1.0 - forget) * hidden + gain * message
    dforget = -hidden * dout
    dgain = message * dout
    dhidden = (1.0 - forget) * dout
    dmessage = gain * dout
    return out, dforget, dgain, dhidden, dmessage


def exact_findings() -> list[str]:
    """Empty when the kernel body in fp64 matches the eager mix through all four gradients."""
    rows, width = SHAPES[2]
    gen = torch.Generator().manual_seed(4)
    forget = torch.randn(rows, width, generator=gen, dtype=torch.float64)
    gain = torch.randn(rows, width, generator=gen, dtype=torch.float64)
    hidden = torch.randn(rows, width, generator=gen, dtype=torch.float64)
    message = torch.randn(rows, width, generator=gen, dtype=torch.float64)
    dout = torch.randn(rows, width, generator=gen, dtype=torch.float64)
    out, dforget, dgain, dhidden, dmessage = _kernel_math(forget, gain, hidden, message, dout)

    eager_forget, eager_gain = forget.clone().requires_grad_(True), gain.clone().requires_grad_(True)
    eager_hidden, eager_message = hidden.clone().requires_grad_(True), message.clone().requires_grad_(True)
    eager_out = _eager(eager_forget, eager_gain, eager_hidden, eager_message)
    (eager_out * dout).sum().backward()
    findings: list[str] = []
    for name, actual, reference in (
        ("forward", out, eager_out),
        ("forget gradient", dforget, eager_forget.grad),
        ("gain gradient", dgain, eager_gain.grad),
        ("hidden gradient", dhidden, eager_hidden.grad),
        ("message gradient", dmessage, eager_message.grad),
    ):
        if (error := fro_rel_err(actual, reference)) > 1e-13:
            findings.append(f"exact: {name} differs from the eager chain by {error:.2e} (bound 1e-13)")
    return findings


def control_findings() -> list[str]:
    """The comparison on gradients that drop the ``(1 - forget)`` factor and the sign; each is caught."""
    rows, width = SHAPES[2]
    forget, gain, hidden, message = (t.double() for t in _inputs(rows, width, 2))
    dout = _grad(rows, width).double()
    _, dforget, dgain, dhidden, _ = _kernel_math(forget, gain, hidden, message, dout)
    dforget_wrong = hidden * dout  # dropped the sign on -hidden
    dhidden_wrong = forget * dout  # used forget instead of 1 - forget
    return _differences(
        "control",
        (("forget gradient", dforget_wrong, dforget), ("hidden gradient", dhidden_wrong, dhidden)),
    )
