"""Inkling 2's fused softcapped SwiGLU under Triton's interpreter on CPU: forward and both gradients against the eager
fp32 chain the GPU test also holds it to. Imported only by a process that set ``TRITON_INTERPRET=1`` before
``halo.kernels.softcapped_swiglu``."""

from __future__ import annotations

import torch

from halo.kernels.softcapped_swiglu import fused_softcapped_swiglu, fused_softcapped_swiglu_packed
from tests.common.numerics import fro_rel_err

# The GPU test's fp32 bound: the only differences are tanh's rounding and the product order.
_FP32 = 1e-6
# The release's softcaps.
_GATE_SOFTCAP = 4.0
_UP_SOFTCAP = 25.0
# Row counts and widths the interpreter runs quickly: 2304 spans five column blocks with a masked tail, 16 and 7 one.
SHAPES = ((7, 16), (128, 1024), (128, 2304), (128, 7))


def _inputs(rows: int, width: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    gate = torch.randn(rows, width, generator=gen)
    up = torch.randn(rows, width, generator=gen)
    # Row 0 saturates both softcaps and the sigmoid; row 1 stays well inside the linear region.
    gate[0] *= 40.0
    up[0] *= 250.0
    gate[1] *= 0.1
    up[1] *= 0.1
    return gate, up


def _grad(rows: int, width: int) -> torch.Tensor:
    return torch.randn(rows, width, generator=torch.Generator().manual_seed(3))


def _eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    input_dtype = gate.dtype
    gate, up = gate.float(), up.float()
    return (
        torch.tanh(gate / _GATE_SOFTCAP)
        * _GATE_SOFTCAP
        * torch.sigmoid(gate)
        * torch.tanh(up / _UP_SOFTCAP)
        * _UP_SOFTCAP
    ).to(input_dtype)


def _differences(label: str, pairs: tuple[tuple[str, torch.Tensor, torch.Tensor], ...]) -> list[str]:
    return [
        f"{label}: {name} differs from the eager chain by {error:.2e} (bound {_FP32:.0e})"
        for name, actual, reference in pairs
        if (error := fro_rel_err(actual, reference)) > _FP32
    ]


def swiglu_findings(rows: int, width: int) -> list[str]:
    """Empty when the fused softcapped SwiGLU's forward and both gradients match the eager chain within ``_FP32``."""
    gate, up = _inputs(rows, width, 0)
    gate, up = gate.requires_grad_(True), up.requires_grad_(True)
    grad = _grad(rows, width)
    out = fused_softcapped_swiglu(gate, up, _GATE_SOFTCAP, _UP_SOFTCAP)
    out.backward(grad)

    reference_gate = gate.detach().clone().requires_grad_(True)
    reference_up = up.detach().clone().requires_grad_(True)
    reference = _eager(reference_gate, reference_up)
    reference.backward(grad)
    return _differences(
        f"swiglu {rows}x{width}",
        (
            ("forward", out, reference),
            ("gate gradient", gate.grad, reference_gate.grad),
            ("up gradient", up.grad, reference_up.grad),
        ),
    )


def _kernel_math(
    gate: torch.Tensor, up: torch.Tensor, dout: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The kernel body in fp64, deliberately written with the clamped tanh the kernel uses rather than the eager form."""
    gate, up, dout = gate.double(), up.double(), dout.double()

    def _tanh(x: torch.Tensor) -> torch.Tensor:
        x = x.clamp(min=-9.0, max=9.0)
        e2 = (2.0 * x).exp()
        return (e2 - 1.0) / (e2 + 1.0)

    gate_tanh = _tanh(gate / _GATE_SOFTCAP)
    up_tanh = _tanh(up / _UP_SOFTCAP)
    softcapped_gate = gate_tanh * _GATE_SOFTCAP
    softcapped_up = up_tanh * _UP_SOFTCAP
    sigmoid_gate = torch.sigmoid(gate)
    out = softcapped_gate * sigmoid_gate * softcapped_up
    dgate = (
        dout * softcapped_up * sigmoid_gate * ((1.0 - gate_tanh * gate_tanh) + softcapped_gate * (1.0 - sigmoid_gate))
    )
    dup = dout * softcapped_gate * sigmoid_gate * (1.0 - up_tanh * up_tanh)
    return out, dgate, dup


def exact_findings() -> list[str]:
    """Empty when the kernel body in fp64 matches the eager chain through both gradients inside the linear region."""
    rows, width = SHAPES[2]
    gen = torch.Generator().manual_seed(4)
    gate = torch.randn(rows, width, generator=gen, dtype=torch.float64) * 4.0
    up = torch.randn(rows, width, generator=gen, dtype=torch.float64) * 25.0
    dout = torch.randn(rows, width, generator=gen, dtype=torch.float64)
    out, dgate, dup = _kernel_math(gate, up, dout)

    def _softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
        return torch.tanh(x / cap) * cap

    eager_out = _softcap(gate, _GATE_SOFTCAP) * torch.sigmoid(gate) * _softcap(up, _UP_SOFTCAP)
    eager_gate, eager_up = gate.clone().requires_grad_(True), up.clone().requires_grad_(True)
    (
        _softcap(eager_gate, _GATE_SOFTCAP) * torch.sigmoid(eager_gate) * _softcap(eager_up, _UP_SOFTCAP) * dout
    ).sum().backward()
    findings: list[str] = []
    for name, actual, reference in (
        ("forward", out, eager_out),
        ("gate gradient", dgate, eager_gate.grad),
        ("up gradient", dup, eager_up.grad),
    ):
        if (error := fro_rel_err(actual, reference)) > 1e-13:
            findings.append(f"exact: {name} differs from the eager chain by {error:.2e} (bound 1e-13)")
    return findings


def control_findings() -> list[str]:
    """The comparison on gradients that drop each softcap's chain rule (the ``1 - tanh^2`` factor); each is caught."""
    rows, width = SHAPES[2]
    gate, up = (t.double() for t in _inputs(rows, width, 2))
    dout = _grad(rows, width).double()
    _, dgate, dup = _kernel_math(gate, up, dout)
    gate_tanh = torch.tanh(gate / _GATE_SOFTCAP)
    up_tanh = torch.tanh(up / _UP_SOFTCAP)
    softcapped_gate = gate_tanh * _GATE_SOFTCAP
    softcapped_up = up_tanh * _UP_SOFTCAP
    sigmoid_gate = torch.sigmoid(gate)
    dgate_wrong = dout * softcapped_up * sigmoid_gate * (softcapped_gate * (1.0 - sigmoid_gate))
    dup_wrong = dout * softcapped_gate * sigmoid_gate
    return _differences("control", (("gate gradient", dgate_wrong, dgate), ("up gradient", dup_wrong, dup)))


def _packed_differences(label: str, pairs: tuple[tuple[str, torch.Tensor, torch.Tensor], ...]) -> list[str]:
    return [
        f"{label}: {name} differs between the packed and unpacked kernels by {fro_rel_err(actual, reference):.2e} (must be 0)"
        for name, actual, reference in pairs
        if not torch.equal(actual, reference)
    ]


def packed_findings(rows: int, width: int) -> list[str]:
    """Empty when the packed kernel is bit-identical to the unpacked kernel on the same values, forward and backward.

    The production MoE stores ``cat([gate, up], -1)``; the unpacked kernel reads the two chunk views of that buffer, so
    ``torch.cat`` of the two leaf gradients is the exact backward the chunk views' autograd performs."""
    gate, up = _inputs(rows, width, 1)
    packed = torch.cat((gate, up), dim=-1).detach().clone().requires_grad_(True)
    out_packed = fused_softcapped_swiglu_packed(packed, _GATE_SOFTCAP, _UP_SOFTCAP)
    grad = _grad(rows, width)
    out_packed.backward(grad)

    gate_leaf = gate.clone().requires_grad_(True)
    up_leaf = up.clone().requires_grad_(True)
    out_views = fused_softcapped_swiglu(gate_leaf, up_leaf, _GATE_SOFTCAP, _UP_SOFTCAP)
    out_views.backward(grad)
    return _packed_differences(
        f"packed swiglu {rows}x{width}",
        (
            ("forward", out_packed, out_views),
            ("packed gradient", packed.grad, torch.cat((gate_leaf.grad, up_leaf.grad), dim=-1)),
        ),
    )


def packed_control_findings() -> list[str]:
    """The packed comparison on inputs with the two halves swapped; SwiGLU is not symmetric, so it is caught."""
    rows, width = SHAPES[0]
    gate, up = _inputs(rows, width, 5)
    swapped = torch.cat((up, gate), dim=-1).requires_grad_(True)
    out_swapped = fused_softcapped_swiglu_packed(swapped, _GATE_SOFTCAP, _UP_SOFTCAP)
    out = fused_softcapped_swiglu(
        gate.clone().requires_grad_(True), up.clone().requires_grad_(True), _GATE_SOFTCAP, _UP_SOFTCAP
    )
    return _packed_differences("packed control", (("forward", out_swapped, out),))
