"""Fused sink rescale for Inkling 2's FlexAttention epilogue: the eager chain cats the per-row outputs, slices the
padding off, upcasts, scales by ``sigmoid(lse - sink)``, downcasts and copies to the token-major layout, five passes over
the attention output; one kernel pair reads each row once, writes the token-major result and carries the analytic
backward. The softmax normalizer and the sink stay in torch, so their gradients are the framework's."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# Query rows per program: one head's ``[_BLOCK_Q, head_dim]`` tile is a contiguous load from the row and a strided store
# into the token-major output.
_BLOCK_Q = 16


def _require_layout(share: torch.Tensor, rows: tuple[torch.Tensor, ...]) -> None:
    if share.dim() != 3:
        raise ValueError(f"`fused_sink_rescale` takes a [batch, heads, length] share, got {tuple(share.shape)}.")
    batch, heads, length = share.shape
    if len(rows) != batch:
        raise ValueError(f"`fused_sink_rescale` takes one row per batch entry, got {len(rows)} rows for {batch}.")
    for row in rows:
        if row.dim() != 4 or row.shape[0] != 1 or row.shape[1] != heads or row.shape[2] < length:
            raise ValueError(
                f"`fused_sink_rescale` takes row tensors of shape [1, {heads}, at least {length}, head_dim], got "
                f"{tuple(row.shape)}."
            )


@triton.jit(
    do_not_specialize=["length", "q_len", "dim", "heads"],
    do_not_specialize_on_alignment=["attn_ptr", "share_ptr", "out_ptr"],
)
def _sink_rescale_fwd_kernel(
    attn_ptr,
    share_ptr,
    out_ptr,
    length,
    q_len,
    dim,
    heads,
    BLOCK_Q: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Program ``(head, q tile)`` of one batch row: ``attn[head, q, :] * share[head, q]`` into ``out[q, head, :]``. The
    four shape arguments are runtime values, so a batch's own length and width reuse the compiled binary."""
    head = tl.program_id(0)
    qs = (tl.program_id(1) * BLOCK_Q + tl.arange(0, BLOCK_Q)).to(tl.int64)
    ds = tl.arange(0, BLOCK_D)
    mask = (qs[:, None] < length) & (ds[None, :] < dim)
    attn = tl.load(attn_ptr + head * q_len * dim + qs[:, None] * dim + ds[None, :], mask=mask, other=0.0).to(
        tl.float32
    )
    share = tl.load(share_ptr + head * length + qs, mask=qs < length, other=0.0)
    scaled = attn * share[:, None]
    tl.store(
        out_ptr + (qs[:, None] * heads + head) * dim + ds[None, :],
        scaled.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


@triton.jit(
    do_not_specialize=["length", "q_len", "dim", "heads"],
    do_not_specialize_on_alignment=["grad_ptr", "attn_ptr", "share_ptr", "dattn_ptr", "dshare_ptr"],
)
def _sink_rescale_bwd_kernel(
    grad_ptr,
    attn_ptr,
    share_ptr,
    dattn_ptr,
    dshare_ptr,
    length,
    q_len,
    dim,
    heads,
    BLOCK_Q: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """The row gradient is ``grad_out * share``, exact against the eager chain; the share gradient is
    ``sum(grad_out * attn)`` over the head dimension. Queries past ``length`` are the padding the caller's shape carries,
    so their row gradient is zero and they join no sum."""
    head = tl.program_id(0)
    qs = (tl.program_id(1) * BLOCK_Q + tl.arange(0, BLOCK_Q)).to(tl.int64)
    ds = tl.arange(0, BLOCK_D)
    active = (qs[:, None] < length) & (ds[None, :] < dim)
    grad = tl.load(grad_ptr + (qs[:, None] * heads + head) * dim + ds[None, :], mask=active, other=0.0).to(tl.float32)
    attn_offset = head * q_len * dim + qs[:, None] * dim + ds[None, :]
    attn = tl.load(attn_ptr + attn_offset, mask=active, other=0.0).to(tl.float32)
    share = tl.load(share_ptr + head * length + qs, mask=qs < length, other=0.0)
    tl.store(
        dattn_ptr + attn_offset,
        (grad * share[:, None]).to(dattn_ptr.dtype.element_ty),
        mask=(qs[:, None] < q_len) & (ds[None, :] < dim),
    )
    tl.store(dshare_ptr + head * length + qs, tl.sum(grad * attn, axis=1), mask=qs < length)


class _FusedSinkRescale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, share: torch.Tensor, *rows: torch.Tensor) -> torch.Tensor:
        _require_layout(share, rows)
        share, rows = share.contiguous(), tuple(row if row.is_contiguous() else row.contiguous() for row in rows)
        batch, heads, length = share.shape
        dim = rows[0].shape[-1]
        out = torch.empty(batch, length, heads, dim, dtype=rows[0].dtype, device=rows[0].device)
        block = triton.next_power_of_2(dim)
        for row in range(batch):
            _sink_rescale_fwd_kernel[(heads, triton.cdiv(length, _BLOCK_Q))](
                rows[row],
                share[row],
                out[row],
                length,
                rows[row].shape[2],
                dim,
                heads,
                BLOCK_Q=_BLOCK_Q,
                BLOCK_D=block,
            )
        ctx.save_for_backward(share, *rows)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        share, *rows = ctx.saved_tensors
        batch, heads, length = share.shape
        dim = rows[0].shape[-1]
        grad_out = grad_out.contiguous()
        dshare = torch.empty_like(share)
        dattn = tuple(torch.empty_like(row) for row in rows)
        block = triton.next_power_of_2(dim)
        for row in range(batch):
            _sink_rescale_bwd_kernel[(heads, triton.cdiv(rows[row].shape[2], _BLOCK_Q))](
                grad_out[row],
                rows[row],
                share[row],
                dattn[row],
                dshare[row],
                length,
                rows[row].shape[2],
                dim,
                heads,
                BLOCK_Q=_BLOCK_Q,
                BLOCK_D=block,
            )
        return (dshare, *dattn)


def supports_fused_sink_rescale(x: torch.Tensor) -> bool:
    """The fused kernel runs on CUDA only; CPU (tests, the reference arm's fallback) keeps the eager chain."""
    return x.is_cuda


def fused_sink_rescale(share: torch.Tensor, rows: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """``(cat(rows)[:, :, :length].float() * share.unsqueeze(-1)).to(rows[0].dtype).transpose(1, 2).contiguous()`` as
    one launch per row and head tile, writing the token-major layout directly."""
    return _FusedSinkRescale.apply(share, *rows)


def warm_fused_sink_rescale_kernels(device: torch.device, dtype: torch.dtype, head_dim: int) -> None:
    """Compile the forward and backward kernels for one output dtype and head width; lengths and head counts are
    unspecialized runtime arguments, so these binaries serve every call."""
    share = torch.zeros(1, 1, 2, device=device, requires_grad=True)
    row = torch.zeros(1, 1, 2, head_dim, dtype=dtype, device=device, requires_grad=True)
    torch.autograd.grad(fused_sink_rescale(share, (row,)).sum(), (share, row))
