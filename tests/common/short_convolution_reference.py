"""Inkling 2's fused short convolutions under Triton's interpreter on CPU: forward and every gradient against the
eager chain the repo's patch runs on a packed row, and a fp64 row against the same documents read alone. Imported only
by a process that set ``TRITON_INTERPRET=1`` before ``halo.kernels.short_convolution``.

The reference reads the document of every token off ``positions`` (a document restarts at zero) and zeroes the taps
whose source token is another document's, which is a different statement of the kernel's own ``lag <= position`` test,
so the two agree only where the window rule is right.
"""

from __future__ import annotations

import math

import torch

from halo.kernels.short_convolution import (
    fused_dynamic_short_convolution,
    fused_short_convolution,
    warm_fused_dynamic_short_convolution_kernels,
    warm_fused_short_convolution_kernels,
)
from tests.common.numerics import fro_rel_err

# One order of fp32 adds and multiplies against another: the window sum's order and the chain's own rounding.
_FP32 = 1e-6
# bf16 stores the output and the kernel's own products, so both sides round to an eight-bit mantissa: a half ULP is
# 2e-3, two independently rounded values reach 4e-3 (measured 4.3e-3), and this bounds it at twice that.
_BF16 = 1e-2


def _documents(positions: torch.Tensor) -> torch.Tensor:
    """``[length]``, the index of the document each token belongs to; every document's positions start at zero."""
    return (positions == 0).cumsum(0)


def _masked(states: torch.Tensor, padding: torch.Tensor | None) -> torch.Tensor:
    """The fp32 plane the convolution reads, a padding token's state scaled to zero."""
    if padding is None:
        return states.float()
    return states.float() * padding.float()[:, None]


def _taps(
    states: torch.Tensor, positions: torch.Tensor, padding: torch.Tensor | None, kernel_size: int
) -> list[torch.Tensor]:
    """Per lag, the ``[length, width]`` fp32 window value the convolution reads at that lag, zero where it reaches
    another document."""
    masked = _masked(states, padding)[0]
    index = torch.arange(states.shape[1], device=states.device)
    documents = _documents(positions)
    windows = []
    for lag in range(kernel_size):
        source = index - lag
        clipped = source.clamp(min=0)
        same = (documents[clipped] == documents) & (source >= 0)
        windows.append(torch.where(same[:, None], masked[clipped], torch.zeros_like(masked)))
    return windows


def static_chain(
    states: torch.Tensor,
    weight: torch.Tensor,
    positions: torch.Tensor,
    padding: torch.Tensor | None,
    scale: float,
) -> torch.Tensor:
    """``((conv + states.float()) * scale).to(states.dtype)``: the causal window of ``weight`` ``[width, K]`` (indexed
    by lag) over the masked states, each tap dropped where it reaches into an earlier document."""
    windows = _taps(states, positions, padding, weight.shape[1])
    total = torch.zeros_like(windows[0])
    for lag, window in enumerate(windows):
        total = total + window * weight.float()[:, lag]
    return ((states[0].float() + total) * scale).unsqueeze(0).to(states.dtype)


def dynamic_chain(
    states: torch.Tensor,
    weight: torch.Tensor,
    plane: torch.Tensor,
    positions: torch.Tensor,
    padding: torch.Tensor | None,
    scale: float,
) -> torch.Tensor:
    """The same chain with the per-token plane ``[length, heads, K]`` added to the static weight of every channel, the
    plane's head ``channel // head_dim`` read per token."""
    heads, kernel_size = plane.shape[1], plane.shape[2]
    per_channel = torch.repeat_interleave(plane.float(), states.shape[2] // heads, dim=1)
    windows = _taps(states, positions, padding, kernel_size)
    total = torch.zeros_like(windows[0])
    for lag, window in enumerate(windows):
        total = total + window * (weight.float()[:, lag][None, :] + per_channel[:, :, lag])
    return ((states[0].float() + total) * scale).unsqueeze(0).to(states.dtype)


def _positions(length: int, kernel_size: int, device: torch.device | str) -> torch.Tensor:
    """Documents of one, two, ``kernel_size`` and the rest of the row: the first two are shorter than the window, so
    their tokens drop the taps a longer document keeps."""
    lengths = (1, 2, kernel_size, length - 3 - kernel_size)
    assert min(lengths) >= 1, f"a {length}-token row holds four documents at window {kernel_size}"
    return torch.cat([torch.arange(size, device=device) for size in lengths])


def _inputs(
    length: int, width: int, kernel_size: int, seed: int, dtype: torch.dtype, device: torch.device | str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """A packed row whose first two documents are shorter than the window, its weight and the gradient both sides
    receive."""
    generator = torch.Generator(device=device).manual_seed(seed)
    states = torch.randn(1, length, width, generator=generator, dtype=dtype, device=device)
    weight = torch.randn(width, kernel_size, generator=generator, dtype=dtype, device=device)
    grad = torch.randn(1, length, width, generator=generator, dtype=dtype, device=device)
    return states, weight, _positions(length, kernel_size, device), grad


def _padding(length: int, seed: int, device: torch.device | str) -> torch.Tensor:
    """A keep flag per token, with the first token and two interior tokens padding, one of them a document's start."""
    padding = torch.ones(length, device=device)
    padding[[0, 3, 7]] = 0.0
    return padding


def _bound(dtype: torch.dtype) -> float:
    return _FP32 if dtype == torch.float32 else _BF16


def _differences(
    label: str, pairs: tuple[tuple[str, torch.Tensor, torch.Tensor], ...], bound: float
) -> list[str]:
    return [
        f"{label}: {name} differs from the eager chain by {error:.2e} (bound {bound:.0e})"
        for name, actual, reference in pairs
        if (error := fro_rel_err(actual, reference)) > bound
    ]


def static_findings(
    length: int,
    width: int,
    kernel_size: int,
    dtype: torch.dtype,
    padding: bool,
    seed: int = 0,
    device: torch.device | str = "cpu",
) -> list[str]:
    """Empty when the fused static convolution's forward, input gradient and weight gradient match the eager chain
    within the dtype's bound, on a packed row, with or without a padding mask."""
    scale = 1.0 / math.sqrt(kernel_size + 1)
    states, weight, positions, grad = _inputs(length, width, kernel_size, seed, dtype, device)
    mask = _padding(length, seed, device) if padding else None

    states, weight = states.requires_grad_(True), weight.clone().requires_grad_(True)
    out = fused_short_convolution(states, weight, positions, mask, scale=scale)
    out.backward(grad)

    reference_states = states.detach().clone().requires_grad_(True)
    reference_weight = weight.detach().clone().requires_grad_(True)
    reference = static_chain(reference_states, reference_weight, positions, mask, scale)
    reference.backward(grad)
    return _differences(
        f"short convolution {length}x{width}x{kernel_size} {str(dtype).removeprefix('torch.')}"
        f"{' padded' if padding else ''}",
        (
            ("forward", out, reference),
            ("input gradient", states.grad, reference_states.grad),
            ("weight gradient", weight.grad, reference_weight.grad),
        ),
        _bound(dtype),
    )


def dynamic_findings(
    length: int,
    width: int,
    heads: int,
    kernel_size: int,
    dtype: torch.dtype,
    padding: bool,
    seed: int = 0,
    device: torch.device | str = "cpu",
) -> list[str]:
    """Empty when the fused dynamic convolution's forward and three gradients match the eager chain within the dtype's
    bound, on a packed row, with or without a padding mask."""
    scale = 1.0 / math.sqrt(2 * kernel_size + 1)
    states, weight, positions, grad = _inputs(length, width, kernel_size, seed, dtype, device)
    generator = torch.Generator(device=device).manual_seed(seed + 1)
    plane = torch.randn(1, length, heads, kernel_size, generator=generator, dtype=torch.float32, device=device)
    mask = _padding(length, seed, device) if padding else None

    states, weight = states.requires_grad_(True), weight.clone().requires_grad_(True)
    plane = plane.requires_grad_(True)
    out = fused_dynamic_short_convolution(states, weight, plane[0], positions, mask, scale=scale)
    out.backward(grad)

    reference_states = states.detach().clone().requires_grad_(True)
    reference_weight = weight.detach().clone().requires_grad_(True)
    reference_plane = plane.detach().clone().requires_grad_(True)
    reference = dynamic_chain(reference_states, reference_weight, reference_plane[0], positions, mask, scale)
    reference.backward(grad)
    return _differences(
        f"dynamic short convolution {length}x{width}x{heads}x{kernel_size} {str(dtype).removeprefix('torch.')}"
        f"{' padded' if padding else ''}",
        (
            ("forward", out, reference),
            ("input gradient", states.grad, reference_states.grad),
            ("weight gradient", weight.grad, reference_weight.grad),
            ("per-token weight gradient", plane.grad, reference_plane.grad),
        ),
        _bound(dtype),
    )


def packed_findings(
    documents: tuple[int, ...] = (3, 7, 1, 9), device: torch.device | str = "cpu"
) -> list[str]:
    """Empty when a packed fp64 row equals its documents read alone, in the forward and in the input and weight
    gradients. Reading the documents alone needs no window rule at all, so this holds the removal to an independent
    statement of it. The row is fp64 so the documents-alone chain carries no rounding of its own, which leaves the
    kernel's fp32 accumulation as the only source of the gap."""
    kernel_size, width = 4, 9
    scale = 1.0 / math.sqrt(kernel_size + 1)
    generator = torch.Generator(device=device).manual_seed(5)
    states = torch.randn(
        1, sum(documents), width, generator=generator, dtype=torch.float64, device=device
    ).requires_grad_(True)
    weight = torch.randn(width, kernel_size, generator=generator, dtype=torch.float64, device=device).requires_grad_(
        True
    )
    positions = torch.cat([torch.arange(length, device=device) for length in documents])
    grad = torch.randn(1, sum(documents), width, generator=generator, dtype=torch.float64, device=device)

    packed = fused_short_convolution(states, weight, positions, None, scale=scale)
    packed.backward(grad)

    alone_states = states.detach().clone().requires_grad_(True)
    alone_weight = weight.detach().clone().requires_grad_(True)
    outs, grad_states, grad_weight = [], torch.zeros_like(states), torch.zeros_like(weight)
    offset = 0
    for length in documents:
        row = slice(offset, offset + length)
        out = static_chain(alone_states[:, row], alone_weight, positions[row], None, scale)
        out.backward(grad[:, row])
        outs.append(out)
        grad_states[:, row] = alone_states.grad[:, row]
        grad_weight += alone_weight.grad
        offset += length
        alone_states.grad, alone_weight.grad = None, None
    return _differences(
        "short convolution packed against its documents",
        (
            ("forward", packed, torch.cat(outs, dim=1)),
            ("input gradient", states.grad, grad_states),
            ("weight gradient", weight.grad, grad_weight),
        ),
        _FP32,
    )


def warmup_findings(
    width: int = 64, heads: int = 4, kernel_size: int = 4, dtype: torch.dtype = torch.bfloat16
) -> list[str]:
    """Both load-time warm-ups run once at these widths and window, where a raise is the load that fails: the static
    kernel's forward and its two gradients, and the dynamic one's forward and its three. The warm-up is what compiles a
    device's binary before a step runs, so a warm-up that raises is a model that never loads, whatever the switch."""
    device = torch.device("cpu")
    findings = []
    for name, call in (
        ("static", lambda: warm_fused_short_convolution_kernels(device, dtype, width, kernel_size)),
        ("dynamic", lambda: warm_fused_dynamic_short_convolution_kernels(device, dtype, width, heads, kernel_size)),
    ):
        try:
            call()
        except Exception as error:  # noqa: BLE001, the raise is the finding
            findings.append(f"{name} warm-up: {type(error).__name__}: {error}")
    return findings


def control_findings() -> list[str]:
    """The comparison on the chain that keeps the taps crossing a document and on the chain without the residual;
    each is caught."""
    length, width, kernel_size = 26, 33, 4
    scale = 1.0 / math.sqrt(kernel_size + 1)
    states, weight, positions, _ = _inputs(length, width, kernel_size, 0, torch.float32, "cpu")
    assert (positions == 0).sum() > 1, "premise: the row holds several documents"
    masked = _masked(states, None)[0]
    index = torch.arange(length, device=states.device)
    total = torch.zeros_like(masked)
    for lag in range(kernel_size):
        total = total + masked[(index - lag).clamp(min=0)] * weight[:, lag]
    reference = static_chain(states, weight, positions, None, scale)
    return _differences(
        "control",
        (
            ("forward with the leaking taps", ((states[0].float() + total) * scale).unsqueeze(0), reference),
            ("forward without the residual", total * scale, reference),
        ),
        _FP32,
    )
