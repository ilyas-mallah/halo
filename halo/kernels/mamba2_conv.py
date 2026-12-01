"""Mamba-2's depthwise causal convolution with its bias and silu as one Triton kernel pair, reading the channels in place
from the wider row of the in projection, so no transpose or copy stands between the projection and the scan. A packed
row's ``seq_idx`` stops each document's taps at its first token. The backward recomputes the pre-activation and returns
the input gradient, the weight and the bias gradient from one pass with fp32 accumulation."""

import torch
import triton
import triton.language as tl

_TOKENS = 64
_CHANNELS = 128
_WARPS = 4


@triton.jit
def _shifted(
    x_ptr,
    seq_ptr,
    rows,
    row_mask,
    channels,
    cmask,
    stride_x,
    tokens_per_row,
    SHIFT: tl.constexpr,
    HAS_SEQ: tl.constexpr,
):
    """The input ``SHIFT`` tokens before each of ``rows`` as fp32, zero before its row's first token and in another
    document."""
    source = rows - SHIFT
    position = rows % tokens_per_row
    valid = row_mask & (position >= SHIFT)
    if HAS_SEQ:
        valid = valid & (
            tl.load(seq_ptr + source, mask=valid, other=-1) == tl.load(seq_ptr + rows, mask=row_mask, other=-2)
        )
    value = tl.load(
        x_ptr + source[:, None] * stride_x + channels[None, :], mask=valid[:, None] & cmask[None, :], other=0.0
    )
    return value.to(tl.float32)


@triton.jit
def _pre_activation(
    x_ptr,
    seq_ptr,
    w_ptr,
    bias,
    rows,
    row_mask,
    channels,
    cmask,
    stride_x,
    tokens_per_row,
    K: tl.constexpr,
    HAS_SEQ: tl.constexpr,
):
    acc = tl.zeros([rows.shape[0], channels.shape[0]], dtype=tl.float32) + bias[None, :]
    for tap in tl.static_range(K):
        weight = tl.load(w_ptr + channels * K + tap, mask=cmask, other=0.0).to(tl.float32)
        acc += weight[None, :] * _shifted(
            x_ptr, seq_ptr, rows, row_mask, channels, cmask, stride_x, tokens_per_row, K - 1 - tap, HAS_SEQ
        )
    return acc


@triton.jit
def _forward_kernel(
    x_ptr,
    seq_ptr,
    w_ptr,
    bias_ptr,
    out_ptr,
    n_rows,
    n_channels,
    tokens_per_row,
    stride_x,
    stride_out,
    K: tl.constexpr,
    HAS_SEQ: tl.constexpr,
    TOKENS: tl.constexpr,
    CHANNELS: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * TOKENS + tl.arange(0, TOKENS)
    row_mask = rows < n_rows
    channels = tl.program_id(1) * CHANNELS + tl.arange(0, CHANNELS)
    cmask = channels < n_channels
    bias = tl.load(bias_ptr + channels, mask=cmask, other=0.0).to(tl.float32)
    pre = _pre_activation(
        x_ptr, seq_ptr, w_ptr, bias, rows, row_mask, channels, cmask, stride_x, tokens_per_row, K, HAS_SEQ
    )
    tl.store(
        out_ptr + rows[:, None] * stride_out + channels[None, :],
        (pre * tl.sigmoid(pre)).to(out_ptr.dtype.element_ty),
        mask=row_mask[:, None] & cmask[None, :],
    )


@triton.jit
def _pre_gradient_kernel(
    dy_ptr,
    x_ptr,
    seq_ptr,
    w_ptr,
    bias_ptr,
    d_pre_ptr,
    dw_ptr,
    db_ptr,
    n_rows,
    n_channels,
    tokens_per_row,
    stride_dy,
    stride_x,
    K: tl.constexpr,
    HAS_SEQ: tl.constexpr,
    TOKENS: tl.constexpr,
    CHANNELS: tl.constexpr,
):
    """The gradient at the pre-activation, once per element, and the weight and bias gradients' partial sums over the
    tile's tokens."""
    block = tl.program_id(0)
    rows = block.to(tl.int64) * TOKENS + tl.arange(0, TOKENS)
    row_mask = rows < n_rows
    channels = tl.program_id(1) * CHANNELS + tl.arange(0, CHANNELS)
    cmask = channels < n_channels
    mask = row_mask[:, None] & cmask[None, :]
    bias = tl.load(bias_ptr + channels, mask=cmask, other=0.0).to(tl.float32)
    pre = _pre_activation(
        x_ptr, seq_ptr, w_ptr, bias, rows, row_mask, channels, cmask, stride_x, tokens_per_row, K, HAS_SEQ
    )
    signal = tl.sigmoid(pre)
    upstream = tl.load(dy_ptr + rows[:, None] * stride_dy + channels[None, :], mask=mask, other=0.0).to(tl.float32)
    d_pre = upstream * signal * (1.0 + pre * (1.0 - signal))
    tl.store(d_pre_ptr + rows[:, None] * n_channels + channels[None, :], d_pre, mask=mask)
    for tap in tl.static_range(K):
        taps = _shifted(
            x_ptr, seq_ptr, rows, row_mask, channels, cmask, stride_x, tokens_per_row, K - 1 - tap, HAS_SEQ
        )
        tl.store(dw_ptr + block * (n_channels * K) + channels * K + tap, tl.sum(d_pre * taps, axis=0), mask=cmask)
    tl.store(db_ptr + block * n_channels + channels, tl.sum(d_pre, axis=0), mask=cmask)


@triton.jit
def _input_gradient_kernel(
    d_pre_ptr,
    seq_ptr,
    w_ptr,
    dx_ptr,
    n_rows,
    n_channels,
    tokens_per_row,
    stride_dx,
    K: tl.constexpr,
    HAS_SEQ: tl.constexpr,
    TOKENS: tl.constexpr,
    CHANNELS: tl.constexpr,
):
    """Each input's gradient is the sum over the taps that read it, ``ahead`` tokens later, in the same document."""
    rows = tl.program_id(0).to(tl.int64) * TOKENS + tl.arange(0, TOKENS)
    row_mask = rows < n_rows
    channels = tl.program_id(1) * CHANNELS + tl.arange(0, CHANNELS)
    cmask = channels < n_channels
    d_input = tl.zeros([TOKENS, CHANNELS], dtype=tl.float32)
    for ahead in tl.static_range(K):
        consumers = rows + ahead
        reachable = row_mask & ((rows % tokens_per_row) + ahead < tokens_per_row)
        if HAS_SEQ:
            same = tl.load(seq_ptr + consumers, mask=reachable, other=-1) == tl.load(
                seq_ptr + rows, mask=row_mask, other=-2
            )
            reachable = reachable & same
        weight = tl.load(w_ptr + channels * K + (K - 1 - ahead), mask=cmask, other=0.0).to(tl.float32)
        d_pre = tl.load(
            d_pre_ptr + consumers[:, None] * n_channels + channels[None, :],
            mask=reachable[:, None] & cmask[None, :],
            other=0.0,
        )
        d_input += weight[None, :] * d_pre
    tl.store(
        dx_ptr + rows[:, None] * stride_dx + channels[None, :],
        d_input.to(dx_ptr.dtype.element_ty),
        mask=row_mask[:, None] & cmask[None, :],
    )


class _CausalConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, seq_idx):
        batch, length, channels = x.shape
        taps = weight.shape[1]
        x2 = x.reshape(batch * length, channels)
        if x2.stride(1) != 1:
            x2 = x2.contiguous()
        seq = None if seq_idx is None else seq_idx.reshape(-1).contiguous()
        out = torch.empty(batch * length, channels, device=x.device, dtype=x.dtype)
        grid = (triton.cdiv(batch * length, _TOKENS), triton.cdiv(channels, _CHANNELS))
        _forward_kernel[grid](
            x2,
            x2 if seq is None else seq,
            weight,
            bias,
            out,
            batch * length,
            channels,
            length,
            x2.stride(0),
            out.stride(0),
            K=taps,
            HAS_SEQ=seq is not None,
            TOKENS=_TOKENS,
            CHANNELS=_CHANNELS,
            num_warps=_WARPS,
        )
        ctx.save_for_backward(x2, weight, bias, seq)
        ctx.shape = (batch, length, channels)
        return out.reshape(batch, length, channels)

    @staticmethod
    def backward(ctx, grad_output):
        x2, weight, bias, seq = ctx.saved_tensors
        batch, length, channels = ctx.shape
        taps = weight.shape[1]
        rows = batch * length
        dy = grad_output.reshape(rows, channels)
        if dy.stride(1) != 1:
            dy = dy.contiguous()
        blocks = triton.cdiv(rows, _TOKENS)
        grid = (blocks, triton.cdiv(channels, _CHANNELS))
        seq_arg = x2 if seq is None else seq
        d_pre = torch.empty(rows, channels, device=x2.device, dtype=torch.float32)
        dw = torch.empty(blocks, channels * taps, device=x2.device, dtype=torch.float32)
        db = torch.empty(blocks, channels, device=x2.device, dtype=torch.float32)
        dx = torch.empty(rows, channels, device=x2.device, dtype=x2.dtype)
        _pre_gradient_kernel[grid](
            dy,
            x2,
            seq_arg,
            weight,
            bias,
            d_pre,
            dw,
            db,
            rows,
            channels,
            length,
            dy.stride(0),
            x2.stride(0),
            K=taps,
            HAS_SEQ=seq is not None,
            TOKENS=_TOKENS,
            CHANNELS=_CHANNELS,
            num_warps=_WARPS,
        )
        _input_gradient_kernel[grid](
            d_pre,
            seq_arg,
            weight,
            dx,
            rows,
            channels,
            length,
            dx.stride(0),
            K=taps,
            HAS_SEQ=seq is not None,
            TOKENS=_TOKENS,
            CHANNELS=_CHANNELS,
            num_warps=_WARPS,
        )
        return (
            dx.reshape(batch, length, channels),
            dw.sum(0).reshape(channels, taps).to(weight.dtype),
            db.sum(0).to(bias.dtype),
            None,
        )


def causal_conv1d_silu(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, seq_idx: torch.Tensor | None = None
) -> torch.Tensor:
    """``silu(bias + sum_j weight[:, j] * x[t - (K - 1 - j)])`` per channel, in fp32 and rounded once to ``x``'s dtype.
    ``x`` ``[batch, length, channels]`` (rows may be a strided slice of a wider tensor), ``weight`` ``[channels, K]``,
    ``bias`` ``[channels]``, ``seq_idx`` ``[batch, length]`` document ids, whose first tokens see no earlier input."""
    return _CausalConv.apply(x, weight, bias, seq_idx)
