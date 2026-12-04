"""Inkling 2's short convolutions as one kernel each, from the padding mask to the residual: the causal window of
width ``K`` summed in fp32 with each tap zeroed where it reaches into an earlier document, the unmasked input's
residual added, the output scale applied and the cast back to the run dtype, with its own backward. The chain they
replace pads, transposes, upcasts, convolves, removes the leaked taps after the fact and downcasts, and the dynamic
variant materializes a ``[batch, length, heads, head_dim, K]`` window plane first.

One kernel serves a packed row and a row holding one document: a tap at lag ``l`` reaches into an earlier document
exactly where the output token's position is below ``l``, so a single-document row's positions, its own index, keep
every tap inside the window.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

# Tokens and channels of one program. Each tap re-reads a whole channel block one token back, so a token tile wide
# enough for the line a neighbouring tap wants to be in L2 is what bounds the traffic.
_BLOCK_T = 32
_BLOCK_H = 128
# Channels of one program on the dynamic variant's weight gradient, which reduces a head's width per token.
_BLOCK_D = 128


def _require_states(states: torch.Tensor, positions: torch.Tensor, padding: torch.Tensor | None) -> None:
    if states.dim() != 3 or states.shape[0] != 1:
        raise ValueError(f"The fused short convolution takes one [1, length, width] row, got {tuple(states.shape)}.")
    if positions.dim() != 1 or positions.shape[0] != states.shape[1]:
        raise ValueError(
            f"The fused short convolution takes one document position per token, got {tuple(positions.shape)} for "
            f"{states.shape[1]} tokens."
        )
    if padding is not None and (padding.dim() != 1 or padding.shape[0] != states.shape[1]):
        raise ValueError(
            f"The fused short convolution takes one padding flag per token, got {tuple(padding.shape)} for "
            f"{states.shape[1]} tokens."
        )


@triton.jit(
    do_not_specialize=["length", "width", "scale", "heads", "head_dim"],
    do_not_specialize_on_alignment=[
        "states_ptr",
        "weight_ptr",
        "plane_ptr",
        "positions_ptr",
        "padding_ptr",
        "out_ptr",
    ],
)
def _short_convolution_kernel(
    states_ptr,
    weight_ptr,
    plane_ptr,
    positions_ptr,
    padding_ptr,
    out_ptr,
    length,
    width,
    scale,
    heads,
    head_dim,
    KERNEL_SIZE: tl.constexpr,
    DYNAMIC: tl.constexpr,
    HAS_PADDING: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Program ``(token tile, channel tile)``: ``(x_unmasked[t] + sum_lag w[t, lag] * masked_x[t - lag]) * scale``.
    ``w`` is the ``[width, K]`` static plane indexed by lag, plus on the dynamic variant the ``[length, heads, K]``
    per-token plane the head ``channel // head_dim`` reads. Length, width and scale are unspecialized, so one binary
    serves every row length a step produces."""
    tokens = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    channels = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    token_mask = tokens < length
    channel_mask = channels < width
    active = token_mask[:, None] & channel_mask[None, :]
    positions = tl.load(positions_ptr + tokens, mask=token_mask, other=0).to(tl.int32)
    total = tl.zeros((BLOCK_T, BLOCK_H), dtype=tl.float32)
    for lag in range(KERNEL_SIZE):
        source = tokens - lag
        # A tap belongs to this token's document while the token's position covers it, and the position is never past
        # the token's index, so the same test carries the window's left edge.
        inside = token_mask & (source >= 0) & (lag <= positions)
        lag_weight = tl.load(weight_ptr + channels * KERNEL_SIZE + lag, mask=channel_mask, other=0.0).to(tl.float32)
        if DYNAMIC:
            lag_weight = lag_weight[None, :] + tl.load(
                plane_ptr + (tokens[:, None] * heads + channels[None, :] // head_dim) * KERNEL_SIZE + lag,
                mask=active,
                other=0.0,
            ).to(tl.float32)
        else:
            lag_weight = lag_weight[None, :]
        window = tl.load(
            states_ptr + source[:, None] * width + channels[None, :],
            mask=inside[:, None] & channel_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        if HAS_PADDING:
            # The chain scales a padding token's state to zero before the convolution, so its tap carries no value.
            kept = tl.load(padding_ptr + source, mask=inside, other=0.0).to(tl.float32)
            window = window * kept[:, None]
        total += window * lag_weight
    residual = tl.load(states_ptr + tokens[:, None] * width + channels[None, :], mask=active, other=0.0).to(tl.float32)
    tl.store(
        out_ptr + tokens[:, None] * width + channels[None, :],
        ((residual + total) * scale).to(out_ptr.dtype.element_ty),
        mask=active,
    )


@triton.jit(
    do_not_specialize=["length", "width", "scale", "heads", "head_dim"],
    do_not_specialize_on_alignment=[
        "grad_ptr",
        "weight_ptr",
        "plane_ptr",
        "positions_ptr",
        "padding_ptr",
        "grad_states_ptr",
    ],
)
def _short_convolution_input_grad_kernel(
    grad_ptr,
    weight_ptr,
    plane_ptr,
    positions_ptr,
    padding_ptr,
    grad_states_ptr,
    length,
    width,
    scale,
    heads,
    head_dim,
    KERNEL_SIZE: tl.constexpr,
    DYNAMIC: tl.constexpr,
    HAS_PADDING: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Program ``(token tile, channel tile)``: the residual's own gradient, plus the taps of the output tokens whose
    window holds this token, the pair scaled once. The convolution reads this token through the padding mask and the
    residual does not."""
    tokens = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    channels = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    token_mask = tokens < length
    channel_mask = channels < width
    active = token_mask[:, None] & channel_mask[None, :]
    residual_grad = tl.load(grad_ptr + tokens[:, None] * width + channels[None, :], mask=active, other=0.0).to(
        tl.float32
    )
    taps = tl.zeros((BLOCK_T, BLOCK_H), dtype=tl.float32)
    for lag in range(KERNEL_SIZE):
        reader = tokens + lag
        inside = token_mask & (reader < length)
        reader_positions = tl.load(positions_ptr + reader, mask=inside, other=0).to(tl.int32)
        inside = inside & (lag <= reader_positions)
        lag_weight = tl.load(weight_ptr + channels * KERNEL_SIZE + lag, mask=channel_mask, other=0.0).to(tl.float32)
        if DYNAMIC:
            lag_weight = lag_weight[None, :] + tl.load(
                plane_ptr + (reader[:, None] * heads + channels[None, :] // head_dim) * KERNEL_SIZE + lag,
                mask=inside[:, None] & channel_mask[None, :],
                other=0.0,
            ).to(tl.float32)
        else:
            lag_weight = lag_weight[None, :]
        reader_grad = tl.load(
            grad_ptr + reader[:, None] * width + channels[None, :],
            mask=inside[:, None] & channel_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        taps += reader_grad * lag_weight
    if HAS_PADDING:
        kept = tl.load(padding_ptr + tokens, mask=token_mask, other=1.0).to(tl.float32)
        taps = taps * kept[:, None]
    tl.store(
        grad_states_ptr + tokens[:, None] * width + channels[None, :],
        ((residual_grad + taps) * scale).to(grad_states_ptr.dtype.element_ty),
        mask=active,
    )


@triton.jit(
    do_not_specialize=["length", "width", "scale"],
    do_not_specialize_on_alignment=["states_ptr", "grad_ptr", "positions_ptr", "padding_ptr", "grad_weight_ptr"],
)
def _short_convolution_weight_grad_kernel(
    states_ptr,
    grad_ptr,
    positions_ptr,
    padding_ptr,
    grad_weight_ptr,
    length,
    width,
    scale,
    KERNEL_SIZE: tl.constexpr,
    HAS_PADDING: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Program ``(token tile, channel tile)``: each lag's share of the static ``[width, K]`` plane's gradient, summed
    over the tile and added into the fp32 plane the caller zeroes first."""
    tokens = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    channels = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    token_mask = tokens < length
    channel_mask = channels < width
    active = token_mask[:, None] & channel_mask[None, :]
    positions = tl.load(positions_ptr + tokens, mask=token_mask, other=0).to(tl.int32)
    grad = tl.load(grad_ptr + tokens[:, None] * width + channels[None, :], mask=active, other=0.0).to(tl.float32)
    for lag in range(KERNEL_SIZE):
        source = tokens - lag
        inside = token_mask & (source >= 0) & (lag <= positions)
        window = tl.load(
            states_ptr + source[:, None] * width + channels[None, :],
            mask=inside[:, None] & channel_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        if HAS_PADDING:
            kept = tl.load(padding_ptr + source, mask=inside, other=0.0).to(tl.float32)
            window = window * kept[:, None]
        tl.atomic_add(
            grad_weight_ptr + channels * KERNEL_SIZE + lag,
            tl.sum(grad * window, axis=0) * scale,
            mask=channel_mask,
        )


@triton.jit(
    do_not_specialize=["length", "width", "scale", "heads", "head_dim"],
    do_not_specialize_on_alignment=["states_ptr", "grad_ptr", "positions_ptr", "padding_ptr", "grad_plane_ptr"],
)
def _dynamic_short_convolution_weight_grad_kernel(
    states_ptr,
    grad_ptr,
    positions_ptr,
    padding_ptr,
    grad_plane_ptr,
    length,
    width,
    scale,
    heads,
    head_dim,
    KERNEL_SIZE: tl.constexpr,
    HAS_PADDING: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Program ``(head, token tile)``: the ``[length, heads, K]`` per-token plane's gradient, each lag's share summed
    over the head's width. One program owns each plane element, so it stores rather than adds."""
    head = tl.program_id(0)
    tokens = tl.program_id(1) * BLOCK_T + tl.arange(0, BLOCK_T)
    offsets = tl.arange(0, BLOCK_D)
    token_mask = tokens < length
    offset_mask = offsets < head_dim
    active = token_mask[:, None] & offset_mask[None, :]
    channels = head * head_dim + offsets
    positions = tl.load(positions_ptr + tokens, mask=token_mask, other=0).to(tl.int32)
    grad = tl.load(grad_ptr + tokens[:, None] * width + channels[None, :], mask=active, other=0.0).to(tl.float32)
    for lag in range(KERNEL_SIZE):
        source = tokens - lag
        inside = token_mask & (source >= 0) & (lag <= positions)
        window = tl.load(
            states_ptr + source[:, None] * width + channels[None, :],
            mask=inside[:, None] & offset_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        if HAS_PADDING:
            kept = tl.load(padding_ptr + source, mask=inside, other=0.0).to(tl.float32)
            window = window * kept[:, None]
        tl.store(
            grad_plane_ptr + (tokens * heads + head) * KERNEL_SIZE + lag,
            tl.sum(grad * window, axis=1) * scale,
            mask=token_mask,
        )


def _padding_argument(padding: torch.Tensor | None, states: torch.Tensor) -> torch.Tensor:
    """The kernel's padding pointer: the mask, or the row itself where the caller has none, since a constexpr off
    launch never dereferences it."""
    return states if padding is None else padding


class _FusedShortConvolution(torch.autograd.Function):
    @staticmethod
    def forward(ctx, states, weight, positions, padding, scale):
        width, kernel_size = weight.shape
        states, weight = states.contiguous(), weight.contiguous()
        out = torch.empty_like(states)
        _short_convolution_kernel[(triton.cdiv(states.shape[1], _BLOCK_T), triton.cdiv(width, _BLOCK_H))](
            states,
            weight,
            states,
            positions,
            _padding_argument(padding, states),
            out,
            states.shape[1],
            width,
            scale,
            width,
            width,
            KERNEL_SIZE=kernel_size,
            DYNAMIC=False,
            HAS_PADDING=padding is not None,
            BLOCK_T=_BLOCK_T,
            BLOCK_H=_BLOCK_H,
        )
        ctx.save_for_backward(states, weight, positions, padding)
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, grad_out):
        states, weight, positions, padding = ctx.saved_tensors
        width, kernel_size = weight.shape
        grad_out = grad_out.contiguous()
        grad_states = torch.empty_like(states)
        _short_convolution_input_grad_kernel[
            (triton.cdiv(states.shape[1], _BLOCK_T), triton.cdiv(width, _BLOCK_H))
        ](
            grad_out,
            weight,
            states,
            positions,
            _padding_argument(padding, states),
            grad_states,
            states.shape[1],
            width,
            ctx.scale,
            width,
            width,
            KERNEL_SIZE=kernel_size,
            DYNAMIC=False,
            HAS_PADDING=padding is not None,
            BLOCK_T=_BLOCK_T,
            BLOCK_H=_BLOCK_H,
        )
        grad_weight = None
        if ctx.needs_input_grad[1]:
            grad_weight = torch.zeros_like(weight, dtype=torch.float32)
            _short_convolution_weight_grad_kernel[
                (triton.cdiv(states.shape[1], _BLOCK_T), triton.cdiv(width, _BLOCK_H))
            ](
                states,
                grad_out,
                positions,
                _padding_argument(padding, states),
                grad_weight,
                states.shape[1],
                width,
                ctx.scale,
                KERNEL_SIZE=kernel_size,
                HAS_PADDING=padding is not None,
                BLOCK_T=_BLOCK_T,
                BLOCK_H=_BLOCK_H,
            )
            grad_weight = grad_weight.to(weight.dtype)
        return grad_states, grad_weight, None, None, None


class _FusedDynamicShortConvolution(torch.autograd.Function):
    @staticmethod
    def forward(ctx, states, weight, plane, positions, padding, scale):
        length, width = states.shape[1], states.shape[2]
        heads, kernel_size = plane.shape[1], plane.shape[2]
        head_dim = width // heads
        states, weight, plane = states.contiguous(), weight.contiguous(), plane.contiguous()
        out = torch.empty_like(states)
        _short_convolution_kernel[(triton.cdiv(length, _BLOCK_T), triton.cdiv(width, _BLOCK_H))](
            states,
            weight,
            plane,
            positions,
            _padding_argument(padding, states),
            out,
            length,
            width,
            scale,
            heads,
            head_dim,
            KERNEL_SIZE=kernel_size,
            DYNAMIC=True,
            HAS_PADDING=padding is not None,
            BLOCK_T=_BLOCK_T,
            BLOCK_H=_BLOCK_H,
        )
        ctx.save_for_backward(states, weight, plane, positions, padding)
        ctx.scale = scale
        ctx.head_dim = head_dim
        return out

    @staticmethod
    def backward(ctx, grad_out):
        states, weight, plane, positions, padding = ctx.saved_tensors
        length, width = states.shape[1], states.shape[2]
        heads, kernel_size = plane.shape[1], plane.shape[2]
        grad_out = grad_out.contiguous()
        grad_states = torch.empty_like(states)
        _short_convolution_input_grad_kernel[(triton.cdiv(length, _BLOCK_T), triton.cdiv(width, _BLOCK_H))](
            grad_out,
            weight,
            plane,
            positions,
            _padding_argument(padding, states),
            grad_states,
            length,
            width,
            ctx.scale,
            heads,
            ctx.head_dim,
            KERNEL_SIZE=kernel_size,
            DYNAMIC=True,
            HAS_PADDING=padding is not None,
            BLOCK_T=_BLOCK_T,
            BLOCK_H=_BLOCK_H,
        )
        grad_weight = grad_plane = None
        if ctx.needs_input_grad[1]:
            grad_weight = torch.zeros_like(weight, dtype=torch.float32)
            _short_convolution_weight_grad_kernel[(triton.cdiv(length, _BLOCK_T), triton.cdiv(width, _BLOCK_H))](
                states,
                grad_out,
                positions,
                _padding_argument(padding, states),
                grad_weight,
                length,
                width,
                ctx.scale,
                KERNEL_SIZE=kernel_size,
                HAS_PADDING=padding is not None,
                BLOCK_T=_BLOCK_T,
                BLOCK_H=_BLOCK_H,
            )
            grad_weight = grad_weight.to(weight.dtype)
        if ctx.needs_input_grad[2]:
            grad_plane = torch.empty_like(plane)
            _dynamic_short_convolution_weight_grad_kernel[(heads, triton.cdiv(length, _BLOCK_T))](
                states,
                grad_out,
                positions,
                _padding_argument(padding, states),
                grad_plane,
                length,
                width,
                ctx.scale,
                heads,
                ctx.head_dim,
                KERNEL_SIZE=kernel_size,
                HAS_PADDING=padding is not None,
                BLOCK_T=_BLOCK_T,
                BLOCK_D=triton.next_power_of_2(ctx.head_dim),
            )
        return grad_states, grad_weight, grad_plane, None, None, None


def supports_fused_short_convolution(states: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether one call of the static convolution runs on the fused kernel: CUDA, one row, a 16-bit or fp32 plane whose
    width the ``[width, K]`` depthwise weight matches, and a window the kernel unrolls at compile time. CPU and the
    parity tests keep the eager chain."""
    return (
        states.is_cuda
        and states.dim() == 3
        and states.shape[0] == 1
        and states.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and weight.dim() == 2
        and 2 <= weight.shape[1] <= 8
        and weight.shape[0] == states.shape[2]
    )


def fused_short_convolution(
    states: torch.Tensor,
    weight: torch.Tensor,
    positions: torch.Tensor,
    padding: torch.Tensor | None,
    *,
    scale: float,
) -> torch.Tensor:
    """``((causal_conv1d_fn(masked states, weight) + states.float()) / math.sqrt(K + 1)).to(states.dtype)`` as one
    kernel: ``states`` ``[1, length, width]``, ``weight`` ``[width, K]`` indexed by lag, ``positions`` one document
    position per token and ``padding`` one keep flag per token or None. Each tap is dropped where it reaches into the
    previous document."""
    _require_states(states, positions, padding)
    if weight.dim() != 2 or weight.shape[0] != states.shape[2]:
        raise ValueError(
            f"The fused short convolution takes a [width, K] weight for a {states.shape[2]}-wide row, got "
            f"{tuple(weight.shape)}."
        )
    return _FusedShortConvolution.apply(states, weight, positions, padding, scale)


def supports_fused_dynamic_short_convolution(
    states: torch.Tensor, weight: torch.Tensor, plane: torch.Tensor
) -> bool:
    """Whether one call of the dynamic convolution runs on the fused kernel: CUDA, one 16-bit row, a static plane of
    this row's width and a per-token plane ``[length, heads, K]`` whose head width divides it, built in fp32."""
    heads = plane.shape[1] if plane.dim() == 3 else 0
    return (
        states.is_cuda
        and states.dim() == 3
        and states.shape[0] == 1
        and states.dtype in (torch.bfloat16, torch.float16)
        and plane.dim() == 3
        and plane.shape[0] == states.shape[1]
        and plane.dtype == torch.float32
        and 2 <= plane.shape[-1] <= 8
        and heads > 0
        and states.shape[2] % heads == 0
        and weight.dim() == 2
        and weight.shape[0] == states.shape[2]
        and weight.shape[1] == plane.shape[-1]
    )


def fused_dynamic_short_convolution(
    states: torch.Tensor,
    weight: torch.Tensor,
    plane: torch.Tensor,
    positions: torch.Tensor,
    padding: torch.Tensor | None,
    *,
    scale: float,
) -> torch.Tensor:
    """The dynamic convolution as one kernel: the static ``[width, K]`` plane plus the per-token ``[length, heads, K]``
    fp32 plane the caller built from ``static_weight`` and ``weight_proj(dynamic_input)``, so torch carries both of
    those gradients. ``scale`` is ``1 / math.sqrt(2 * K + 1)``. Each tap is dropped where it reaches into the previous
    document."""
    _require_states(states, positions, padding)
    if plane.dim() != 3 or plane.shape[0] != states.shape[1] or plane.dtype != torch.float32:
        raise ValueError(
            f"The fused dynamic short convolution takes a [length, heads, K] fp32 plane for {states.shape[1]} tokens, "
            f"got {tuple(plane.shape)} of {plane.dtype}."
        )
    return _FusedDynamicShortConvolution.apply(states, weight, plane, positions, padding, scale)


def _window_positions(length: int, kernel_size: int, device: torch.device) -> torch.Tensor:
    """A document boundary every ``kernel_size + 1`` tokens, so a warm-up compiles the tap removal the packed path
    runs and not only the whole-window case."""
    return torch.arange(length, device=device) % (kernel_size + 1)


def warm_fused_short_convolution_kernels(
    device: torch.device, dtype: torch.dtype, width: int, kernel_size: int
) -> None:
    """Compile the static forward, its input gradient and its weight gradient for one width, dtype and window, with a
    document boundary inside the row so the removal branch is in the binary. Rank-local."""
    length = 2 * kernel_size + 2
    states = torch.zeros(1, length, width, device=device, dtype=dtype, requires_grad=True)
    weight = torch.zeros(width, kernel_size, device=device, dtype=dtype, requires_grad=True)
    positions = _window_positions(length, kernel_size, device)
    out = fused_short_convolution(states, weight, positions, None, scale=1.0 / math.sqrt(kernel_size + 1))
    torch.autograd.grad(out, (states, weight), grad_outputs=torch.ones_like(out))


def warm_fused_dynamic_short_convolution_kernels(
    device: torch.device, dtype: torch.dtype, width: int, heads: int, kernel_size: int
) -> None:
    """Compile the dynamic forward, its input gradient, its static weight gradient and its per-token plane gradient for
    one width, head count and window, with a document boundary inside the row. Rank-local."""
    length = 2 * kernel_size + 2
    states = torch.zeros(1, length, width, device=device, dtype=dtype, requires_grad=True)
    weight = torch.zeros(width, kernel_size, device=device, dtype=dtype, requires_grad=True)
    plane = torch.zeros(1, length, heads, kernel_size, device=device, dtype=torch.float32, requires_grad=True)
    positions = _window_positions(length, kernel_size, device)
    out = fused_dynamic_short_convolution(
        states, weight, plane[0], positions, None, scale=1.0 / math.sqrt(2 * kernel_size + 1)
    )
    torch.autograd.grad(out, (states, weight, plane), grad_outputs=torch.ones_like(out))
