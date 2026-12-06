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


def _bitwise_differences(label: str, pairs: tuple[tuple[str, torch.Tensor, torch.Tensor], ...]) -> list[str]:
    return [
        f"{label}: {name} differs between the strided and contiguous launches by {fro_rel_err(actual, reference):.2e} (must be 0)"
        for name, actual, reference in pairs
        if not torch.equal(actual, reference)
    ]


def _strided_inputs(rows: int, width: int, seed: int) -> tuple:
    gen = torch.Generator().manual_seed(seed)
    forget = torch.randn(rows, width, generator=gen)
    gain = torch.randn(rows, width, generator=gen)
    hidden = torch.randn(rows, width, generator=gen)
    passes = torch.randn(rows, 4, width, generator=gen)
    grad = _grad(rows, width)
    return forget, gain, hidden, passes, grad


def strided_findings(rows: int, width: int) -> list[str]:
    """Empty when the strided-message launch is bit-identical to the contiguous one on the same values (build B1):
    the message as one picked pass of a ``[rows, 4, width]`` buffer against its ``.contiguous()`` copy, forward and
    all four gradients."""
    forget, gain, hidden, passes, grad = _strided_inputs(rows, width, 6)
    strided = tuple(t.clone().requires_grad_(True) for t in (forget, gain, hidden))
    strided_passes = passes.clone().requires_grad_(True)
    out_strided = fused_gate_lerp(*strided, strided_passes[:, 1, :])
    out_strided.backward(grad)

    copies = tuple(t.clone().requires_grad_(True) for t in (forget, gain, hidden))
    copy_message = passes[:, 1, :].contiguous().requires_grad_(True)
    out_copy = fused_gate_lerp(*copies, copy_message)
    out_copy.backward(grad)

    return _bitwise_differences(
        f"strided gate_lerp {rows}x{width}",
        (
            ("forward", out_strided, out_copy),
            ("forget gradient", strided[0].grad, copies[0].grad),
            ("gain gradient", strided[1].grad, copies[1].grad),
            ("hidden gradient", strided[2].grad, copies[2].grad),
            ("message gradient", strided_passes.grad[:, 1, :], copy_message.grad),
        ),
    )


def strided3d_findings() -> list[str]:
    """The batched case the decoder runs: the pass's message buffer is ``[batch, rows, 4, width]`` and the picked
    message keeps the batch axis, so the flattened rows ride one uniform stride across both leading axes."""
    batch, rows, width = 2, 5, 16
    gen = torch.Generator().manual_seed(7)
    forget = torch.randn(batch, rows, width, generator=gen)
    gain = torch.randn(batch, rows, width, generator=gen)
    hidden = torch.randn(batch, rows, width, generator=gen)
    passes = torch.randn(batch, rows, 4, width, generator=gen)
    grad = torch.randn(batch, rows, width, generator=torch.Generator().manual_seed(3))

    strided = tuple(t.clone().requires_grad_(True) for t in (forget, gain, hidden))
    strided_passes = passes.clone().requires_grad_(True)
    out_strided = fused_gate_lerp(*strided, strided_passes[:, :, 1, :])
    out_strided.backward(grad)

    copies = tuple(t.clone().requires_grad_(True) for t in (forget, gain, hidden))
    copy_message = passes[:, :, 1, :].contiguous().requires_grad_(True)
    out_copy = fused_gate_lerp(*copies, copy_message)
    out_copy.backward(grad)

    return _bitwise_differences(
        f"strided gate_lerp {batch}x{rows}x{width}",
        (
            ("forward", out_strided, out_copy),
            ("forget gradient", strided[0].grad, copies[0].grad),
            ("gain gradient", strided[1].grad, copies[1].grad),
            ("hidden gradient", strided[2].grad, copies[2].grad),
            ("message gradient", strided_passes.grad[:, :, 1, :], copy_message.grad),
        ),
    )


def strided_control_findings() -> list[str]:
    """The strided comparison on the wrong pass of the buffer; it is caught, so a kernel that read the picked pass's
    neighbors cannot pass."""
    rows, width = SHAPES[0]
    forget, gain, hidden, passes, _ = _strided_inputs(rows, width, 6)
    wrong = fused_gate_lerp(forget, gain, hidden, passes[:, 2, :])
    right = fused_gate_lerp(forget, gain, hidden, passes[:, 1, :].contiguous())
    return _bitwise_differences("strided control", (("forward", wrong, right),))
