"""Forward and gradient parity for Inkling 2's fused sink rescale under the Triton interpreter and on CUDA."""

from __future__ import annotations

import torch

from halo.kernels.sink_rescale import fused_sink_rescale
from tests.common.numerics import fro_rel_err

# fp32: the kernel is one multiply and one store of it, the eager chain's own values.
_FP32 = 1e-6
# bf16: the interpreter truncates at the store where the CUDA binary rounds to nearest, so a value can land one ULP away,
# and the row gradients store into a bf16 leaf.
_BF16 = 2e-2
# (batch, heads, q_len, length, dim): 16 and 64 are whole query tiles, 40 with 33 queries leaves a padding tail and a
# masked tile, and 7 leaves a masked head-dimension tile.
SHAPES = ((1, 2, 16, 16, 8), (2, 3, 40, 33, 128), (1, 4, 17, 17, 128), (3, 2, 64, 64, 7))
DTYPES = ("fp32", "bf16")


def _dtype(name: str) -> torch.dtype:
    return torch.float32 if name == "fp32" else torch.bfloat16


def _bound(name: str) -> float:
    return _FP32 if name == "fp32" else _BF16


def _inputs(
    batch: int,
    heads: int,
    q_len: int,
    length: int,
    dim: int,
    dtype: torch.dtype,
    seed: int,
    device: torch.device | str,
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
    """One ``[1, heads, q_len, dim]`` row per batch entry and the ``[batch, heads, length]`` share."""
    gen = torch.Generator(device=device).manual_seed(seed)
    rows = tuple(torch.randn(1, heads, q_len, dim, generator=gen, dtype=dtype, device=device) for _ in range(batch))
    # Queries past ``length`` are the padding the row shape carries: garbage no kernel reads, whose gradient is zero.
    for row in rows:
        row[:, :, length:] = 1e4
    share = torch.sigmoid(torch.randn(batch, heads, length, generator=gen, dtype=torch.float32, device=device))
    # The ends of the share's range: a zero share damps the row to nothing, a one passes it through.
    share.view(-1)[0] = 0.0
    share.view(-1)[1] = 1.0
    return rows, share


def _grad(
    batch: int, length: int, heads: int, dim: int, dtype: torch.dtype, device: torch.device | str
) -> torch.Tensor:
    """The incoming gradient in the token-major layout the fused output is written in."""
    gen = torch.Generator(device=device).manual_seed(3)
    return torch.randn(batch, length, heads, dim, generator=gen, dtype=dtype, device=device)


def _eager(share: torch.Tensor, cat: torch.Tensor) -> torch.Tensor:
    """The unfused epilogue: slice the padding, upcast, scale, downcast, then copy to the token-major layout."""
    out = cat[:, :, : share.shape[-1]]
    return (out.float() * share.unsqueeze(-1)).to(cat.dtype).transpose(1, 2).contiguous()


def _differences(label: str, bound: float, pairs: tuple[tuple[str, torch.Tensor, torch.Tensor], ...]) -> list[str]:
    return [
        f"{label}: {name} differs from the eager chain by {error:.2e} (bound {bound:.0e})"
        for name, actual, reference in pairs
        if not (error := fro_rel_err(actual, reference)) <= bound
    ]


def sink_rescale_findings(
    batch: int, heads: int, q_len: int, length: int, dim: int, dtype_name: str, device: torch.device | str = "cpu"
) -> list[str]:
    """Empty when the fused sink rescale's forward and both gradients match the eager chain within the bound, and the
    padding the row shape carries receives no row gradient."""
    dtype, bound = _dtype(dtype_name), _bound(dtype_name)
    rows, share = _inputs(batch, heads, q_len, length, dim, dtype, 0, device)
    grad = _grad(batch, length, heads, dim, dtype, device)
    fused_rows = tuple(row.clone().requires_grad_(True) for row in rows)
    fused_share = share.clone().requires_grad_(True)
    out = fused_sink_rescale(fused_share, fused_rows)
    out.backward(grad)

    cat = torch.cat([row.detach() for row in rows]).requires_grad_(True)
    reference_share = share.clone().requires_grad_(True)
    reference = _eager(reference_share, cat)
    reference.backward(grad)
    findings = _differences(
        f"sink_rescale {dtype_name} {batch}x{heads}x{q_len}/{length}x{dim}",
        bound,
        (
            ("forward", out, reference),
            ("share gradient", fused_share.grad, reference_share.grad),
            *(
                (f"row {index} gradient", row.grad, cat.grad[index : index + 1])
                for index, row in enumerate(fused_rows)
            ),
        ),
    )
    if q_len > length:
        findings.extend(
            f"sink_rescale: row {index}'s padding past {length} holds a gradient"
            for index, row in enumerate(fused_rows)
            if row.grad[:, :, length:].any()
        )
    return findings


def control_findings() -> list[str]:
    """The comparison on a backward that drops the share factor from the row gradient and one that reads the output
    where the share gradient needs the incoming gradient; both must be caught."""
    batch, heads, q_len, length, dim = SHAPES[1]
    device = torch.device("cpu")
    rows, share = _inputs(batch, heads, q_len, length, dim, torch.float64, 2, device)
    grad = _grad(batch, length, heads, dim, torch.float64, device).transpose(1, 2)
    attn = torch.cat(rows)[:, :, :length]
    row_gradient = grad * share.unsqueeze(-1)
    share_gradient = (grad * attn).sum(-1)
    return _differences(
        "control",
        1e-13,
        (
            ("row gradient", grad, row_gradient),
            ("share gradient", attn.sum(-1), share_gradient),
        ),
    )
