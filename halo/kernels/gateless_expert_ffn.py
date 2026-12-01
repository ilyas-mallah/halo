"""The gateless ``relu2`` expert FFN, ``relu(x @ up[e])^2 @ down[e]`` over tokens sorted by expert, on Triton grouped
GEMMs that carry the activation in their epilogues: the forward writes only ``h = relu(x @ up)^2``, and the input
gradient of ``down`` leaves already multiplied by ``2 sqrt(h)``. So the intermediate is written once each way and the
FFN saves ``x`` and ``h`` alone. Group ends come as int32 ``offs`` on the device; nothing is read back."""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl

_EPILOGUE_NONE = 0
_EPILOGUE_RELU_SQUARED = 1  # store relu(acc)^2
_EPILOGUE_RELU_SQUARED_GRAD = 2  # store acc * 2 sqrt(aux), aux the saved relu(.)^2


class GemmTile(NamedTuple):
    block_m: int
    block_n: int
    block_k: int
    warps: int
    stages: int


@triton.jit
def _expert_row_tile(pid_m, offs_ptr, num_experts, BLOCK_M: tl.constexpr):
    """``(expert, first row, end row)`` of row tile ``pid_m``, tiles numbered expert by expert; first row -1 past the
    last tile."""
    zero = pid_m * 0
    tile_base, start, row0, row_end, expert = zero, zero, zero - 1, zero, zero
    for e in range(num_experts):
        end = tl.load(offs_ptr + e)
        tiles = (end - start + BLOCK_M - 1) // BLOCK_M
        hit = (pid_m >= tile_base) & (pid_m < tile_base + tiles)
        row0 = tl.where(hit, start + (pid_m - tile_base) * BLOCK_M, row0)
        row_end = tl.where(hit, end, row_end)
        expert = tl.where(hit, e, expert)
        tile_base += tiles
        start = end
    return expert, row0, row_end


# The row count changes every step; specialized, its classes would compile new binaries mid-step.
@triton.jit(do_not_specialize=["n_rows"])
def _grouped_gemm_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    aux_ptr,
    offs_ptr,
    n_rows,
    num_experts,
    K,
    N,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    EPILOGUE: tl.constexpr,
    EVEN_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """``c[rows of e] = a[rows of e] @ b[e]``; ``b`` by strides, so a transposed weight costs no copy."""
    pid_n = tl.program_id(0)
    expert, row0, row_end = _expert_row_tile(tl.program_id(1), offs_ptr, num_experts, BLOCK_M)
    if row0 >= 0:
        rm = row0 + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BLOCK_K)
        row_mask = rm < row_end
        col_mask = rn < N
        a_ptrs = a_ptr + rm[:, None].to(tl.int64) * stride_am + rk[None, :] * stride_ak
        b_ptrs = b_ptr + expert.to(tl.int64) * stride_be + rk[:, None] * stride_bk + rn[None, :] * stride_bn
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, tl.cdiv(K, BLOCK_K)):
            if EVEN_K:
                a = tl.load(a_ptrs, mask=row_mask[:, None], other=0.0)
                b = tl.load(b_ptrs, mask=col_mask[None, :], other=0.0)
            else:
                k_mask = rk < K - k * BLOCK_K
                a = tl.load(a_ptrs, mask=row_mask[:, None] & k_mask[None, :], other=0.0)
                b = tl.load(b_ptrs, mask=k_mask[:, None] & col_mask[None, :], other=0.0)
            acc = tl.dot(a, b, acc)
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk
        c_offs = rm[:, None].to(tl.int64) * stride_cm + rn[None, :]
        c_mask = row_mask[:, None] & col_mask[None, :]
        if EPILOGUE == 1:
            acc = tl.maximum(acc, 0.0)
            acc = acc * acc
        elif EPILOGUE == 2:
            aux = tl.load(aux_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            acc = tl.where(aux <= 0, 0.0, acc * (2.0 * tl.sqrt(aux)))
        tl.store(c_ptr + c_offs, acc.to(c_ptr.dtype.element_ty), mask=c_mask)


@triton.jit
def _grouped_wgrad_kernel(
    a_ptr,
    g_ptr,
    c_ptr,
    offs_ptr,
    K,
    N,
    stride_am,
    stride_gm,
    stride_ce,
    stride_ck,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """``c[e] = a[rows of e]^T @ g[rows of e]``, contracted over the expert's own rows; zeros for an empty expert."""
    expert = tl.program_id(1)
    tiles_n = tl.cdiv(N, BLOCK_N)
    pid_k, pid_n = tl.program_id(0) // tiles_n, tl.program_id(0) % tiles_n
    start = tl.load(offs_ptr + expert - 1, mask=expert > 0, other=0)
    end = tl.load(offs_ptr + expert)
    rk = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rr = tl.arange(0, BLOCK_R)
    k_mask, n_mask = rk < K, rn < N
    acc = tl.zeros((BLOCK_K, BLOCK_N), dtype=tl.float32)
    for r0 in range(start, end, BLOCK_R):
        rows = r0 + rr
        r_mask = rows < end
        a_t = tl.load(
            a_ptr + rows[None, :].to(tl.int64) * stride_am + rk[:, None],
            mask=k_mask[:, None] & r_mask[None, :],
            other=0.0,
        )
        g = tl.load(
            g_ptr + rows[:, None].to(tl.int64) * stride_gm + rn[None, :],
            mask=r_mask[:, None] & n_mask[None, :],
            other=0.0,
        )
        acc = tl.dot(a_t, g, acc)
    c_offs = expert.to(tl.int64) * stride_ce + rk[:, None] * stride_ck + rn[None, :]
    tl.store(c_ptr + c_offs, acc.to(c_ptr.dtype.element_ty), mask=k_mask[:, None] & n_mask[None, :])


def grouped_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    offs: torch.Tensor,
    tile: GemmTile,
    *,
    epilogue: int = _EPILOGUE_NONE,
    aux: torch.Tensor | None = None,
) -> torch.Tensor:
    """``[rows, K]`` sorted by expert times ``b`` ``[E, K, N]`` (any strides) to a new ``[rows, N]``."""
    n_rows, K = a.shape
    num_experts, _, N = b.shape
    a = a.contiguous()
    c = torch.empty((n_rows, N), device=a.device, dtype=a.dtype)
    grid = (triton.cdiv(N, tile.block_n), triton.cdiv(n_rows, tile.block_m) + num_experts)
    _grouped_gemm_kernel[grid](
        a,
        b,
        c,
        c if aux is None else aux,
        offs,
        n_rows,
        num_experts,
        K,
        N,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        b.stride(2),
        c.stride(0),
        EPILOGUE=epilogue,
        EVEN_K=K % tile.block_k == 0,
        BLOCK_M=tile.block_m,
        BLOCK_N=tile.block_n,
        BLOCK_K=tile.block_k,
        num_warps=tile.warps,
        num_stages=tile.stages,
    )
    return c


def grouped_wgrad(
    a: torch.Tensor, g: torch.Tensor, offs: torch.Tensor, num_experts: int, tile: GemmTile, dtype: torch.dtype
) -> torch.Tensor:
    """``[E, K, N]`` per-expert ``a^T @ g`` over row-contiguous ``a`` ``[rows, K]`` and ``g`` ``[rows, N]``."""
    a, g = a.contiguous(), g.contiguous()
    K, N = a.shape[1], g.shape[1]
    c = torch.empty((num_experts, K, N), device=a.device, dtype=dtype)
    grid = (triton.cdiv(K, tile.block_m) * triton.cdiv(N, tile.block_n), num_experts)
    _grouped_wgrad_kernel[grid](
        a,
        g,
        c,
        offs,
        K,
        N,
        a.stride(0),
        g.stride(0),
        c.stride(0),
        c.stride(1),
        BLOCK_K=tile.block_m,
        BLOCK_N=tile.block_n,
        BLOCK_R=tile.block_k,
        num_warps=tile.warps,
        num_stages=tile.stages,
    )
    return c


class FfnTiles(NamedTuple):
    """One tile per GEMM of the FFN: ``up`` forward, ``down`` forward, the two input gradients, the weight gradient."""

    up: GemmTile
    down: GemmTile
    down_dgrad: GemmTile
    up_dgrad: GemmTile
    wgrad: GemmTile


class _UpRelu2(torch.autograd.Function):
    """``h = relu(x @ up)^2``. Its backward receives the gradient of the pre-activation, not of ``h``: ``h`` feeds only
    :class:`_Down`, whose backward applies the derivative in its epilogue."""

    @staticmethod
    def forward(ctx, x, up, offs, tiles: FfnTiles):
        ctx.save_for_backward(x, up, offs)
        ctx.tiles = tiles
        return grouped_gemm(x, up, offs, tiles.up, epilogue=_EPILOGUE_RELU_SQUARED)

    @staticmethod
    def backward(ctx, grad_u):
        x, up, offs = ctx.saved_tensors
        grad_x = grouped_gemm(grad_u, up.transpose(1, 2), offs, ctx.tiles.up_dgrad)
        return grad_x, grouped_wgrad(x, grad_u, offs, up.shape[0], ctx.tiles.wgrad, up.dtype), None, None


class _Down(torch.autograd.Function):
    """``h @ down``; the input gradient it returns is ``relu2``'s pre-activation gradient, ``(grad_y @ down^T) 2
    sqrt(h)``. Two nodes rather than one, so ``h`` and ``grad_y`` are freed before the ``up`` backward runs."""

    @staticmethod
    def forward(ctx, h, down, offs, tiles: FfnTiles):
        ctx.save_for_backward(h, down, offs)
        ctx.tiles = tiles
        return grouped_gemm(h, down, offs, tiles.down)

    @staticmethod
    def backward(ctx, grad_y):
        h, down, offs = ctx.saved_tensors
        grad_y = grad_y.contiguous()
        grad_u = grouped_gemm(
            grad_y, down.transpose(1, 2), offs, ctx.tiles.down_dgrad, epilogue=_EPILOGUE_RELU_SQUARED_GRAD, aux=h
        )
        return grad_u, grouped_wgrad(h, grad_y, offs, down.shape[0], ctx.tiles.wgrad, down.dtype), None, None


def gateless_expert_ffn(
    x: torch.Tensor, up: torch.Tensor, down: torch.Tensor, offs: torch.Tensor, tiles: FfnTiles
) -> torch.Tensor:
    """``relu(x @ up[e])^2 @ down[e]`` per expert ``e`` over the rows ``offs`` (int32 group ends) assigns it; ``up`` is
    ``[E, K, M]`` and ``down`` ``[E, M, K]``, all in one dtype."""
    return _Down.apply(_UpRelu2.apply(x, up, offs, tiles), down, offs, tiles)
