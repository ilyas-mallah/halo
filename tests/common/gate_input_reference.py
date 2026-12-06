"""Inkling-2-Mini's fused gate input under Triton's interpreter on CPU: the forward and the two gradients against the
eager chain upstream runs (two unweighted norms, the concatenation on the last axis, the cast into the projection's
dtype) that the GPU test also holds the kernel to. Imported only by a process that set ``TRITON_INTERPRET=1`` before
``halo.kernels.gate_input``.
"""

from __future__ import annotations

import torch

from halo.kernels.gate_input import fused_message_gate_input
from tests.common.numerics import fro_rel_err, max_abs_rel_err

_EPS = 1e-6
# The fp32 output's bound, where the cast is exact and the only difference is the fp32 sum-of-squares order.
_FP32 = 1e-6
# The interpreter stores an fp32 value into a bf16 tensor by truncating toward zero, where Triton's CUDA backend rounds
# to nearest even, so a CPU comparison at a narrowed dtype is bounded by that truncation: eight bf16 ulps of the peak.
_BF16_ULPS = 8.0
# Row counts and widths the interpreter runs quickly: 2304 spans five column chunks with a masked tail, 16 and 7 one.
SHAPES = ((7, 16), (64, 1024), (64, 2304), (32, 7))


def _inputs(rows: int, width: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    hidden_states = torch.randn(rows, width, generator=gen)
    message = torch.randn(rows, width, generator=gen)
    # Row 0 saturates the norm (a large scale), row 1 is near zero, row 2 is all zero.
    hidden_states[0] *= 64.0
    message[0] *= 64.0
    hidden_states[1] *= 0.01
    message[1] *= 0.01
    hidden_states[2] = 0
    message[2] = 0
    return hidden_states, message


def _eager(hidden_states: torch.Tensor, message: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Upstream's chain: ``cat([norm(hidden), norm(message)], -1)`` in fp32, then the cast into the projection's dtype."""

    def norm(x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + _EPS)

    return torch.cat([norm(hidden_states), norm(message)], dim=-1).to(out_dtype)


def _differences(label: str, pairs: tuple[tuple[str, torch.Tensor, torch.Tensor], ...], bound: float) -> list[str]:
    """The pairs that miss ``bound``; a non-finite result is one of them, since a comparison against it is not a pass."""
    findings = [
        f"{label}: {name} is not finite where the eager chain is"
        for name, actual, _ in pairs
        if not torch.isfinite(actual).all()
    ]
    return findings + [
        f"{label}: {name} differs from the eager chain by {error:.2e} (bound {bound:.0e})"
        for name, actual, reference in pairs
        if torch.isfinite(actual).all() and (error := fro_rel_err(actual, reference)) > bound
    ]


def _findings(rows: int, width: int, out_dtype: torch.dtype, bound: float) -> list[str]:
    hidden_states, message = _inputs(rows, width, 0)
    grad_hidden = hidden_states.detach().clone().requires_grad_(True)
    grad_message = message.detach().clone().requires_grad_(True)
    grad = torch.randn(rows, 2 * width, generator=torch.Generator().manual_seed(3)).to(out_dtype)
    out = fused_message_gate_input(grad_hidden, grad_message, _EPS, out_dtype)
    out.backward(grad)

    reference_hidden = hidden_states.detach().clone().requires_grad_(True)
    reference_message = message.detach().clone().requires_grad_(True)
    reference = _eager(reference_hidden, reference_message, out_dtype)
    reference.backward(grad)
    return _differences(
        f"gate_input {rows}x{width}x{str(out_dtype).removeprefix('torch.')}",
        (
            ("forward", out, reference),
            ("hidden gradient", grad_hidden.grad, reference_hidden.grad),
            ("message gradient", grad_message.grad, reference_message.grad),
        ),
        bound,
    )


def gate_input_findings(rows: int, width: int) -> list[str]:
    """Empty when the fused gate input and its two gradients match the eager chain within ``_FP32`` at fp32 output."""
    return _findings(rows, width, torch.float32, _FP32)


def bf16_findings(rows: int, width: int) -> list[str]:
    """Empty when the narrowed output keeps every element inside the interpreter's truncation of the eager value. The
    GPU parity step holds bf16 to one ulp, where the backend rounds as torch does."""
    hidden_states, message = _inputs(rows, width, 1)
    out = fused_message_gate_input(hidden_states, message, _EPS, torch.bfloat16)
    reference = _eager(hidden_states, message, torch.bfloat16)
    bound = _BF16_ULPS * 2.0**-8
    findings: list[str] = []
    if out.dtype is not torch.bfloat16 or out.shape != (rows, 2 * width):
        findings.append(f"bf16: forward came back as {out.dtype} {tuple(out.shape)}")
    error = max_abs_rel_err(out, reference)
    if error > bound:
        findings.append(f"bf16: forward differs from the eager chain by {error:.2e} of the peak (bound {bound:.2e})")
    return findings


def exact_findings() -> list[str]:
    """The kernel's own arithmetic in fp64, against the eager chain in fp64: no dtype rounding is left to explain a
    difference, so this holds the two halves' reciprocal roots, their slots and the derivative's closed form."""
    rows, width = SHAPES[2]
    gen = torch.Generator().manual_seed(4)
    hidden_states = torch.randn(rows, width, generator=gen, dtype=torch.float64)
    message = torch.randn(rows, width, generator=gen, dtype=torch.float64)
    dout = torch.randn(rows, 2 * width, generator=gen, dtype=torch.float64)

    def norm(x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + _EPS)

    kernel_rstd_hidden = torch.rsqrt(hidden_states.square().mean(-1) + _EPS)
    kernel_rstd_message = torch.rsqrt(message.square().mean(-1) + _EPS)
    grad_hidden, grad_message = dout[:, :width], dout[:, width:]
    # The kernel's body, written with its own product order: ``rstd * grad - x * rstd^3 * mean(grad * x)``.
    kernel_dhidden = grad_hidden * kernel_rstd_hidden[:, None] - hidden_states * (
        kernel_rstd_hidden[:, None] ** 3 * (grad_hidden * hidden_states).sum(-1, keepdim=True) / width
    )
    kernel_dmessage = grad_message * kernel_rstd_message[:, None] - message * (
        kernel_rstd_message[:, None] ** 3 * (grad_message * message).sum(-1, keepdim=True) / width
    )

    eager_hidden = hidden_states.clone().requires_grad_(True)
    eager_message = message.clone().requires_grad_(True)
    eager_out = _eager(eager_hidden, eager_message, torch.float64)
    (eager_out * dout).sum().backward()
    return _differences(
        "exact",
        (
            ("forward", torch.cat([norm(hidden_states), norm(message)], dim=-1), eager_out),
            ("hidden gradient", kernel_dhidden, eager_hidden.grad),
            ("message gradient", kernel_dmessage, eager_message.grad),
        ),
        1e-13,
    )


def control_findings() -> list[str]:
    """The comparison on a chain that drops ``eps`` and on one that writes both halves with the hidden state's
    reciprocal root; each is caught, so a kernel that did either cannot pass."""
    rows, width = SHAPES[0]
    hidden_states, message = (t.double() for t in _inputs(rows, width, 2))
    reference = _eager(hidden_states, message, torch.float64)
    no_eps = torch.cat(
        [
            hidden_states * torch.rsqrt(hidden_states.square().mean(-1, keepdim=True)),
            message * torch.rsqrt(message.square().mean(-1, keepdim=True)),
        ],
        dim=-1,
    )
    one_rstd = torch.rsqrt(hidden_states.square().mean(-1, keepdim=True) + _EPS)
    shared_rstd = torch.cat([hidden_states * one_rstd, message * one_rstd], dim=-1)
    return _differences(
        "control",
        (
            ("forward without eps", no_eps, reference),
            ("forward sharing one reciprocal root", shared_rstd, reference),
        ),
        _FP32,
    )


def _bitwise_differences(label: str, pairs: tuple[tuple[str, torch.Tensor, torch.Tensor], ...]) -> list[str]:
    return [
        f"{label}: {name} differs between the strided and contiguous launches by {fro_rel_err(actual, reference):.2e} (must be 0)"
        for name, actual, reference in pairs
        if not torch.equal(actual, reference)
    ]


def strided_findings(rows: int, width: int) -> list[str]:
    """Empty when the strided-message launch is bit-identical to the contiguous one on the same values (build B1):
    the message as one picked pass of a ``[rows, 4, width]`` buffer against its ``.contiguous()`` copy, forward and
    both gradients."""
    gen = torch.Generator().manual_seed(6)
    hidden_states = torch.randn(rows, width, generator=gen)
    passes = torch.randn(rows, 4, width, generator=gen)
    grad = torch.randn(rows, 2 * width, generator=torch.Generator().manual_seed(3))

    strided_hidden = hidden_states.clone().requires_grad_(True)
    strided_passes = passes.clone().requires_grad_(True)
    out_strided = fused_message_gate_input(strided_hidden, strided_passes[:, 2, :], _EPS, torch.float32)
    out_strided.backward(grad)

    copy_hidden = hidden_states.clone().requires_grad_(True)
    copy_message = passes[:, 2, :].contiguous().requires_grad_(True)
    out_copy = fused_message_gate_input(copy_hidden, copy_message, _EPS, torch.float32)
    out_copy.backward(grad)

    return _bitwise_differences(
        f"strided gate_input {rows}x{width}",
        (
            ("forward", out_strided, out_copy),
            ("hidden gradient", strided_hidden.grad, copy_hidden.grad),
            ("message gradient", strided_passes.grad[:, 2, :], copy_message.grad),
        ),
    )


def strided3d_findings() -> list[str]:
    """The batched case the decoder runs: the pass's message buffer is ``[batch, rows, 4, width]`` and the picked
    message keeps the batch axis, so the flattened rows ride one uniform stride across both leading axes."""
    batch, rows, width = 2, 5, 16
    gen = torch.Generator().manual_seed(7)
    hidden_states = torch.randn(batch, rows, width, generator=gen)
    passes = torch.randn(batch, rows, 4, width, generator=gen)
    grad = torch.randn(batch, rows, 2 * width, generator=torch.Generator().manual_seed(3))

    strided_hidden = hidden_states.clone().requires_grad_(True)
    strided_passes = passes.clone().requires_grad_(True)
    out_strided = fused_message_gate_input(strided_hidden, strided_passes[:, :, 2, :], _EPS, torch.float32)
    out_strided.backward(grad)

    copy_hidden = hidden_states.clone().requires_grad_(True)
    copy_message = passes[:, :, 2, :].contiguous().requires_grad_(True)
    out_copy = fused_message_gate_input(copy_hidden, copy_message, _EPS, torch.float32)
    out_copy.backward(grad)

    return _bitwise_differences(
        f"strided gate_input {batch}x{rows}x{width}",
        (
            ("forward", out_strided, out_copy),
            ("hidden gradient", strided_hidden.grad, copy_hidden.grad),
            ("message gradient", strided_passes.grad[:, :, 2, :], copy_message.grad),
        ),
    )


def strided_control_findings() -> list[str]:
    """The strided comparison on the wrong pass of the buffer; it is caught, so a kernel that read the picked pass's
    neighbors cannot pass."""
    rows, width = SHAPES[0]
    gen = torch.Generator().manual_seed(6)
    hidden_states = torch.randn(rows, width, generator=gen)
    passes = torch.randn(rows, 4, width, generator=gen)
    wrong = fused_message_gate_input(hidden_states, passes[:, 0, :], _EPS, torch.float32)
    right = fused_message_gate_input(hidden_states, passes[:, 2, :].contiguous(), _EPS, torch.float32)
    return _bitwise_differences("strided control", (("forward", wrong, right),))
