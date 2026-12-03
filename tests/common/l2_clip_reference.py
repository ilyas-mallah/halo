"""Inkling 2's fused L2 clip under Triton's interpreter on CPU, against the eager fp32 chain the GPU test holds it to:
forward, the input's gradient and the scale's at that test's shapes. Imported only by a process that set
``TRITON_INTERPRET=1`` before ``halo.kernels.l2_clip``."""

from __future__ import annotations

import torch

from halo.kernels.l2_clip import fused_l2_clip, fused_scaled_l2_clip
from tests.common.numerics import fro_rel_err

# The GPU test's fp32 bound: the only difference is the norm's reduction order.
_FP32 = 1e-6
# The release's thresholds: the query and key norms, and the relative-bias norm.
_QK_THRESHOLD = 22.627416997969522
_REL_THRESHOLD = 8.0
# The GPU test's (tokens, heads, dim): the interpreter runs one program per row, so the 4096-token shapes keep their
# head count and width over 128 tokens; 48 heads then span two chunks of the scale's gradient.
SHAPES = ((7, 4, 32), (128, 48, 128), (128, 48, 16), (128, 8, 128))


def _threshold(dim: int) -> float:
    return _REL_THRESHOLD if dim == 16 else _QK_THRESHOLD


def _inputs(tokens: int, heads: int, dim: int, seed: int) -> torch.Tensor:
    x = torch.randn(tokens, heads, dim, generator=torch.Generator().manual_seed(seed))
    # Head 0 of every token is always clipped and head 1 never is; the first vector of each is all zero.
    x[:, 0, :] *= 8.0
    x[:, 1, :] *= 0.02
    x[:, 0, 0] = 0
    x[:, 1, 0] = 0
    return x


def _grad(x: torch.Tensor) -> torch.Tensor:
    return torch.randn(x.shape, generator=torch.Generator().manual_seed(3))


def _clip(h: torch.Tensor, threshold: float) -> torch.Tensor:
    norm = torch.linalg.vector_norm(h, dim=-1, keepdim=True)
    return h * (threshold / (norm + 1e-6)).clamp(max=1.0)


def _differences(label: str, pairs: tuple[tuple[str, torch.Tensor, torch.Tensor], ...]) -> list[str]:
    return [
        f"{label}: {name} differs from the eager chain by {error:.2e} (bound {_FP32:.0e})"
        for name, actual, reference in pairs
        if (error := fro_rel_err(actual, reference)) > _FP32
    ]


def unscaled_findings(tokens: int, heads: int, dim: int) -> list[str]:
    """Empty when the fused unscaled clip's forward and input gradient match the eager chain within ``_FP32``."""
    x = _inputs(tokens, heads, dim, 0).requires_grad_(True)
    grad = _grad(x)
    out = fused_l2_clip(x, _QK_THRESHOLD)
    out.backward(grad)

    reference_x = x.detach().clone().requires_grad_(True)
    reference = _clip(reference_x.float(), _QK_THRESHOLD)
    reference.backward(grad)
    return _differences(
        f"unscaled {tokens}x{heads}x{dim}", (("forward", out, reference), ("input gradient", x.grad, reference_x.grad))
    )


def scaled_findings(tokens: int, heads: int, dim: int) -> list[str]:
    """Empty when the fused scaled clip's forward and both gradients match the eager chain within ``_FP32``."""
    threshold = _threshold(dim)
    x = _inputs(tokens, heads, dim, 1).requires_grad_(True)
    scale = (torch.randn(heads, dim, generator=torch.Generator().manual_seed(2)) + 1.0).requires_grad_(True)
    grad = _grad(x)
    out = fused_scaled_l2_clip(x, scale, threshold)
    out.backward(grad)

    reference_x = x.detach().clone().requires_grad_(True)
    reference_scale = scale.detach().clone().requires_grad_(True)
    reference = _clip(reference_x.float() * reference_scale.float(), threshold)
    reference.backward(grad)
    return _differences(
        f"scaled {tokens}x{heads}x{dim}",
        (
            ("forward", out, reference),
            ("input gradient", x.grad, reference_x.grad),
            ("scale gradient", scale.grad, reference_scale.grad),
        ),
    )


def control_findings() -> list[str]:
    """The comparison on a backward that drops the chain rule through ``h = x * scale``: the input's gradient stored as
    ``dh`` and the scale's summed as ``sum_rows(dx * x)`` from a correct ``dx``. Each is caught by its own name."""
    tokens, heads, dim = SHAPES[0]
    x = _inputs(tokens, heads, dim, 1).float()
    scale = torch.randn(heads, dim, generator=torch.Generator().manual_seed(2)) + 1.0
    h = (x * scale).requires_grad_(True)
    grad = _grad(x)
    _clip(h, _threshold(dim)).backward(grad)
    dx = h.grad * scale
    dscale = (h.grad * x).sum(dim=tuple(range(x.dim() - scale.dim())))
    return _differences(
        "control",
        (
            ("input gradient", h.grad, dx),
            ("scale gradient", (dx * x).sum(dim=tuple(range(x.dim() - scale.dim()))), dscale),
        ),
    )
