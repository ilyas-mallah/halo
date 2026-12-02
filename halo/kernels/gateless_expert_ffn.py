"""The gateless ``relu2`` expert FFN, ``relu(x @ up[e])^2 @ down[e]`` over tokens sorted by expert, with the activation
in the epilogues of two Triton grouped GEMMs: the ``up`` forward writes only ``h = relu(x @ up)^2``, and the input
gradient of ``down`` leaves already multiplied by ``2 sqrt(h)``. The other four GEMMs stay on torch's grouped kernel.
So the intermediate is written once each way and the FFN saves ``x`` and ``h`` alone. Group ends come as int32
``offs`` on the device; nothing is read back."""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from halo.kernels.grouped_mm import grouped_mm_grads

_EPILOGUE_RELU_SQUARED = 1  # store relu(acc)^2
_EPILOGUE_RELU_SQUARED_GRAD = 2  # store acc * 2 sqrt(aux), aux the saved relu(.)^2


class GemmTile(NamedTuple):
    """``tma`` loads both operands by tensor descriptor (SM90+), which needs the contraction to be a multiple of
    ``block_k``; otherwise by pointer."""

    block_m: int
    block_n: int
    block_k: int
    warps: int
    stages: int
    tma: bool = False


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


@triton.jit
def _store_epilogue(acc, c_ptr, aux_ptr, rm, rn, row_end, N, stride_cm, EPILOGUE: tl.constexpr):
    c_offs = rm[:, None].to(tl.int64) * stride_cm + rn[None, :]
    c_mask = (rm < row_end)[:, None] & (rn < N)[None, :]
    # Match the grouped GEMM's rounding before either activation epilogue.
    acc = acc.to(c_ptr.dtype.element_ty).to(tl.float32)
    if EPILOGUE == 1:
        acc = tl.maximum(acc, 0.0)
        acc = acc * acc
    else:
        aux = tl.load(aux_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        acc = tl.where(aux <= 0, 0.0, acc * (2.0 * tl.sqrt(aux)))
    tl.store(c_ptr + c_offs, acc.to(c_ptr.dtype.element_ty), mask=c_mask)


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
    """``c[rows of e] = epilogue(a[rows of e] @ b[e])``; ``b`` by strides, so a transposed weight costs no copy."""
    pid_n = tl.program_id(0)
    expert, row0, row_end = _expert_row_tile(tl.program_id(1), offs_ptr, num_experts, BLOCK_M)
    if row0 >= 0:
        rm = row0 + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BLOCK_K)
        row_mask, col_mask = rm < row_end, rn < N
        a_ptrs = a_ptr + rm[:, None].to(tl.int64) * stride_am + rk[None, :]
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
            a_ptrs += BLOCK_K
            b_ptrs += BLOCK_K * stride_bk
        _store_epilogue(acc, c_ptr, aux_ptr, rm, rn, row_end, N, stride_cm, EPILOGUE)


@triton.jit(do_not_specialize=["n_rows"])
def _grouped_gemm_tma_kernel(
    a_desc,
    b_desc,
    c_ptr,
    aux_ptr,
    offs_ptr,
    n_rows,
    num_experts,
    K,
    N,
    b_rows_per_expert,
    stride_cm,
    EPILOGUE: tl.constexpr,
    B_TRANSPOSED: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """:func:`_grouped_gemm_kernel` with descriptor loads. A tile's rows past its expert read the next expert's rows
    and columns past ``N`` read the next expert's weight; the store masks both."""
    pid_n = tl.program_id(0)
    expert, row0, row_end = _expert_row_tile(tl.program_id(1), offs_ptr, num_experts, BLOCK_M)
    if row0 >= 0:
        b_row0 = expert * b_rows_per_expert
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, tl.cdiv(K, BLOCK_K)):
            a = a_desc.load([row0, k * BLOCK_K])
            if B_TRANSPOSED:
                b = b_desc.load([b_row0 + pid_n * BLOCK_N, k * BLOCK_K]).T
            else:
                b = b_desc.load([b_row0 + k * BLOCK_K, pid_n * BLOCK_N])
            acc = tl.dot(a, b, acc)
        rm = row0 + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        _store_epilogue(acc, c_ptr, aux_ptr, rm, rn, row_end, N, stride_cm, EPILOGUE)


def grouped_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    offs: torch.Tensor,
    tile: GemmTile,
    *,
    epilogue: int,
    aux: torch.Tensor | None = None,
) -> torch.Tensor:
    """``epilogue([rows, K] @ b)``, rows sorted by expert, ``b`` ``[E, K, N]`` contiguous or the transpose of a
    contiguous ``[E, N, K]``."""
    n_rows, K = a.shape
    num_experts, _, N = b.shape
    a = a.contiguous()
    c = torch.empty((n_rows, N), device=a.device, dtype=a.dtype)
    grid = (triton.cdiv(N, tile.block_n), triton.cdiv(n_rows, tile.block_m) + num_experts)
    common = {
        "EPILOGUE": epilogue,
        "BLOCK_M": tile.block_m,
        "BLOCK_N": tile.block_n,
        "BLOCK_K": tile.block_k,
        "num_warps": tile.warps,
        "num_stages": tile.stages,
    }
    aux = c if aux is None else aux
    if not tile.tma:
        strides = (b.stride(0), b.stride(1), b.stride(2))
        _grouped_gemm_kernel[grid](
            a, b, c, aux, offs, n_rows, num_experts, K, N, a.stride(0), *strides, c.stride(0),
            EVEN_K=K % tile.block_k == 0, **common,
        )  # fmt: skip
        return c
    if K % tile.block_k:
        raise ValueError(f"descriptor tiles need the contraction ({K}) to be a multiple of block_k ({tile.block_k})")
    transposed = not b.is_contiguous()
    stored = b.transpose(1, 2) if transposed else b
    if not stored.is_contiguous():
        raise ValueError("the weight must be contiguous [E, K, N] or the transpose of a contiguous [E, N, K]")
    rows, cols = stored.shape[1], stored.shape[2]
    b_box = [tile.block_n, tile.block_k] if transposed else [tile.block_k, tile.block_n]
    a_desc = TensorDescriptor.from_tensor(a, [tile.block_m, tile.block_k])
    b_desc = TensorDescriptor.from_tensor(stored.reshape(num_experts * rows, cols), b_box)
    _grouped_gemm_tma_kernel[grid](
        a_desc, b_desc, c, aux, offs, n_rows, num_experts, K, N, rows, c.stride(0), B_TRANSPOSED=transposed, **common
    )
    return c


class FfnTiles(NamedTuple):
    """The tiles of the two fused GEMMs: the ``up`` forward and the input gradient of ``down``."""

    up: GemmTile
    down_dgrad: GemmTile


# Descriptor tiles for Lightning's widths on SM90, the fastest of the H100 sweep (competition/notes/e13/).
HOPPER_TILES = FfnTiles(GemmTile(256, 128, 64, 8, 3, tma=True), GemmTile(128, 128, 64, 8, 4, tma=True))


class _UpRelu2(torch.autograd.Function):
    """``h = relu(x @ up)^2``. Its backward receives the gradient of the pre-activation, not of ``h``: ``h`` feeds only
    :class:`_Down`, whose backward applies the derivative in its epilogue."""

    @staticmethod
    def forward(ctx, x, up, offs, tiles: FfnTiles):
        ctx.save_for_backward(x, up, offs)
        return grouped_gemm(x, up, offs, tiles.up, epilogue=_EPILOGUE_RELU_SQUARED)

    @staticmethod
    def backward(ctx, grad_u):
        x, up, offs = ctx.saved_tensors
        grad_x, grad_up = grouped_mm_grads(x, up, grad_u, offs, ctx.needs_input_grad[0], ctx.needs_input_grad[1])
        return grad_x, grad_up, None, None


class _Down(torch.autograd.Function):
    """``h @ down``; the input gradient it returns is ``relu2``'s pre-activation gradient, ``(grad_y @ down^T) 2
    sqrt(h)``. Two nodes rather than one, so ``h`` and ``grad_y`` are freed before the ``up`` backward runs."""

    @staticmethod
    def forward(ctx, h, down, offs, tiles: FfnTiles):
        ctx.save_for_backward(h, down, offs)
        ctx.tiles = tiles
        return F.grouped_mm(h, down, offs=offs)

    @staticmethod
    def backward(ctx, grad_y):
        h, down, offs = ctx.saved_tensors
        grad_y = grad_y.contiguous()
        grad_u = grouped_gemm(
            grad_y, down.transpose(1, 2), offs, ctx.tiles.down_dgrad, epilogue=_EPILOGUE_RELU_SQUARED_GRAD, aux=h
        )
        _, grad_down = grouped_mm_grads(h, down, grad_y, offs, False, ctx.needs_input_grad[1])
        return grad_u, grad_down, None, None


def gateless_expert_ffn(
    x: torch.Tensor, up: torch.Tensor, down: torch.Tensor, offs: torch.Tensor, tiles: FfnTiles
) -> torch.Tensor:
    """``relu(x @ up[e])^2 @ down[e]`` per expert ``e`` over the rows ``offs`` (int32 group ends) assigns it; ``up`` is
    ``[E, K, M]`` and ``down`` ``[E, M, K]``, both contiguous and in ``x``'s dtype."""
    return _Down.apply(_UpRelu2.apply(x, up, offs, tiles), down, offs, tiles)
