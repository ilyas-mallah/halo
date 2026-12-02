"""Mamba-2's output epilogue as one Triton kernel pair: the ``D`` skip add, the silu gate and the per-group RMSNorm with
its weight, from the scan's output to the bf16 input of ``out_proj``. Each row and group is read once and written once,
in fp32 throughout, with a single rounding at the end; the backward recomputes the normalised row from the saved inputs
and reduces the weight and ``D`` gradients in the same pass."""

import torch
import triton
import triton.language as tl

_ROWS = 1
_WARPS = 2
# Resident programs per SM that share the backward's rows; each holds one weight partial for its group.
_PROGRAMS_PER_SM = 16


@triton.jit
def _gated_group(
    s_ptr,
    x_ptr,
    d_ptr,
    gate_ptr,
    rows,
    cols,
    mask,
    lane_mask,
    stride_s,
    stride_x,
    stride_gate,
    HAS_SKIP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """The tile's ``y = s + D x``, the gate, its sigmoid and ``u = y silu(gate)``, in fp32."""
    y = tl.load(s_ptr + rows[:, None] * stride_s + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    x = y
    if HAS_SKIP:
        x = tl.load(x_ptr + rows[:, None] * stride_x + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        scale = tl.load(d_ptr + cols // HEAD_DIM, mask=lane_mask, other=0.0).to(tl.float32)
        y = y + scale[None, :] * x
    gate = tl.load(gate_ptr + rows[:, None] * stride_gate + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(gate)
    return y, x, gate, sig, y * (gate * sig)


@triton.jit
def _forward_kernel(
    s_ptr,
    x_ptr,
    d_ptr,
    gate_ptr,
    weight_ptr,
    out_ptr,
    n_rows,
    stride_s,
    stride_x,
    stride_gate,
    stride_out,
    eps,
    HAS_SKIP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    lane = tl.arange(0, BLOCK)
    cols = tl.program_id(1) * GROUP + lane
    lane_mask = lane < GROUP
    mask = (rows[:, None] < n_rows) & lane_mask[None, :]
    _, _, _, _, u = _gated_group(
        s_ptr, x_ptr, d_ptr, gate_ptr, rows, cols, mask, lane_mask, stride_s, stride_x, stride_gate, HAS_SKIP, HEAD_DIM
    )
    rstd = tl.rsqrt(tl.sum(u * u, axis=1) / GROUP + eps)
    weight = tl.load(weight_ptr + cols, mask=lane_mask, other=0.0).to(tl.float32)
    result = weight[None, :] * (u * rstd[:, None])
    tl.store(out_ptr + rows[:, None] * stride_out + cols[None, :], result.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _backward_kernel(
    grad_ptr,
    s_ptr,
    x_ptr,
    d_ptr,
    gate_ptr,
    weight_ptr,
    d_s_ptr,
    d_x_ptr,
    d_gate_ptr,
    d_weight_ptr,
    d_skip_ptr,
    n_rows,
    stride_grad,
    stride_s,
    stride_x,
    stride_gate,
    stride_d_s,
    stride_d_x,
    stride_d_gate,
    eps,
    HAS_SKIP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    programs = tl.num_programs(0)
    lane = tl.arange(0, BLOCK)
    cols = tl.program_id(1) * GROUP + lane
    lane_mask = lane < GROUP
    weight = tl.load(weight_ptr + cols, mask=lane_mask, other=0.0).to(tl.float32)
    d_weight = tl.zeros([BLOCK], dtype=tl.float32)
    d_skip = tl.zeros([BLOCK], dtype=tl.float32)
    for tile in range(tl.program_id(0), tl.cdiv(n_rows, ROWS), programs):
        rows = tile.to(tl.int64) * ROWS + tl.arange(0, ROWS)
        mask = (rows[:, None] < n_rows) & lane_mask[None, :]
        y, x, gate, sig, u = _gated_group(
            s_ptr,
            x_ptr,
            d_ptr,
            gate_ptr,
            rows,
            cols,
            mask,
            lane_mask,
            stride_s,
            stride_x,
            stride_gate,
            HAS_SKIP,
            HEAD_DIM,
        )
        rstd = tl.rsqrt(tl.sum(u * u, axis=1) / GROUP + eps)
        normed = u * rstd[:, None]
        grad = tl.load(grad_ptr + rows[:, None] * stride_grad + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        d_weight += tl.sum(grad * normed, axis=0)
        d_normed = grad * weight[None, :]
        mean_dot = tl.sum(d_normed * normed, axis=1) / GROUP
        d_u = rstd[:, None] * (d_normed - normed * mean_dot[:, None])
        d_y = d_u * (gate * sig)
        d_gate = d_u * y * (sig * (1.0 + gate * (1.0 - sig)))
        tl.store(
            d_gate_ptr + rows[:, None] * stride_d_gate + cols[None, :],
            d_gate.to(d_gate_ptr.dtype.element_ty),
            mask=mask,
        )
        tl.store(d_s_ptr + rows[:, None] * stride_d_s + cols[None, :], d_y.to(d_s_ptr.dtype.element_ty), mask=mask)
        if HAS_SKIP:
            scale = tl.load(d_ptr + cols // HEAD_DIM, mask=lane_mask, other=0.0).to(tl.float32)
            tl.store(
                d_x_ptr + rows[:, None] * stride_d_x + cols[None, :],
                (d_y * scale[None, :]).to(d_x_ptr.dtype.element_ty),
                mask=mask,
            )
            d_skip += tl.sum(d_y * x, axis=0)
    tl.store(d_weight_ptr + tl.program_id(0) * (tl.num_programs(1) * GROUP) + cols, d_weight, mask=lane_mask)
    if HAS_SKIP:
        heads = tl.arange(0, BLOCK // HEAD_DIM)
        per_head = tl.sum(tl.reshape(d_skip, [BLOCK // HEAD_DIM, HEAD_DIM]), axis=1)
        tl.store(
            d_skip_ptr
            + tl.program_id(0) * (tl.num_programs(1) * (GROUP // HEAD_DIM))
            + tl.program_id(1) * (GROUP // HEAD_DIM)
            + heads,
            per_head,
            mask=heads < GROUP // HEAD_DIM,
        )


def _rows(tensor: torch.Tensor, width: int) -> torch.Tensor:
    """tensor as [rows, width] with unit column stride, copying only when its layout needs it."""
    flat = tensor.reshape(-1, width)
    return flat if flat.stride(1) == 1 else flat.contiguous()


def _meta(group_size, head_dim, has_skip):
    block = triton.next_power_of_2(group_size)
    return {"HAS_SKIP": has_skip, "HEAD_DIM": head_dim, "GROUP": group_size, "BLOCK": block, "ROWS": _ROWS, "num_warps": _WARPS}


def norm_forward(s, x, scale, g, weight, eps, group_size, head_dim, out):
    """Rows of the scan output s, skip input x (or None), gate g into out; any row strides."""
    has_skip = x is not None
    x, scale = (x, scale) if has_skip else (s, weight)
    grid = (triton.cdiv(s.shape[0], _ROWS), weight.numel() // group_size)
    _forward_kernel[grid](
        s, x, scale, g, weight, out, s.shape[0], s.stride(0), x.stride(0), g.stride(0), out.stride(0), eps,
        **_meta(group_size, head_dim, has_skip),
    )  # fmt: skip
    return out


def norm_backward(grad, s, x, scale, g, weight, eps, group_size, head_dim, d_s, d_x, d_gate):
    """Writes the gradients of s, x (with a skip) and the gate into the given row buffers, and returns the
    weight gradient and, with a skip, the D gradient."""
    has_skip = x is not None
    x, scale, d_x = (x, scale, d_x) if has_skip else (s, weight, d_s)
    width, n_rows = weight.numel(), s.shape[0]
    groups = width // group_size
    sms = torch.cuda.get_device_properties(s.device).multi_processor_count
    programs = max(1, min(triton.cdiv(n_rows, _ROWS), _PROGRAMS_PER_SM * sms // groups))
    d_weight = torch.empty(programs, width, device=s.device, dtype=torch.float32)
    d_skip = torch.empty(programs, width // head_dim, device=s.device, dtype=torch.float32) if has_skip else d_weight
    _backward_kernel[(programs, groups)](
        grad, s, x, scale, g, weight, d_s, d_x, d_gate, d_weight, d_skip, n_rows, grad.stride(0), s.stride(0),
        x.stride(0), g.stride(0), d_s.stride(0), d_x.stride(0), d_gate.stride(0), eps,
        **_meta(group_size, head_dim, has_skip),
    )  # fmt: skip
    return d_weight.sum(0).to(weight.dtype), d_skip.sum(0).to(scale.dtype) if has_skip else None


class _GatedNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scan_output, skip_input, skip_scale, gate, weight, eps, group_size, head_dim, out_dtype):
        width = weight.numel()
        s, g = _rows(scan_output, width), _rows(gate, width)
        x = None if skip_input is None else _rows(skip_input, width)
        out = torch.empty(s.shape, device=s.device, dtype=out_dtype)
        norm_forward(s, x, skip_scale, g, weight, eps, group_size, head_dim, out)
        ctx.save_for_backward(s, x, skip_scale, g, weight)
        ctx.config = (eps, group_size, head_dim)
        ctx.shapes = (scan_output.shape, gate.shape, None if skip_input is None else skip_input.shape)
        return out.reshape(gate.shape)

    @staticmethod
    def backward(ctx, grad_output):
        s, x, scale, g, weight = ctx.saved_tensors
        s_shape, gate_shape, skip_shape = ctx.shapes
        grad = _rows(grad_output, weight.numel())
        d_s, d_gate = torch.empty_like(s), torch.empty_like(g)
        d_x = None if x is None else torch.empty_like(x)
        d_weight, d_scale = norm_backward(grad, s, x, scale, g, weight, *ctx.config, d_s, d_x, d_gate)
        d_x = None if d_x is None else d_x.reshape(skip_shape)
        return d_s.reshape(s_shape), d_x, d_scale, d_gate.reshape(gate_shape), d_weight, None, None, None, None


def gated_group_rms_norm(
    scan_output: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    group_size: int,
    out_dtype: torch.dtype,
    skip_input: torch.Tensor | None = None,
    skip_scale: torch.Tensor | None = None,
    head_dim: int | None = None,
) -> torch.Tensor:
    """``weight * rmsnorm_group((scan_output + skip_scale * skip_input) * silu(gate))`` in fp32, rounded once to
    ``out_dtype``. ``scan_output`` and ``skip_input`` ``[..., heads, head_dim]`` (or flat), ``gate`` ``[..., width]``,
    ``weight`` ``[width]``, ``skip_scale`` ``[heads]`` per head of ``head_dim`` channels; a ``group_size`` that divides
    ``width`` and ``head_dim`` is a power of two. Rows may be strided slices of a wider tensor."""
    if (skip_input is None) != (skip_scale is None):
        raise ValueError("skip_input and skip_scale come together")
    head_dim = head_dim or group_size
    return _GatedNorm.apply(scan_output, skip_input, skip_scale, gate, weight, eps, group_size, head_dim, out_dtype)
