"""Fused residual add and RMSNorm for the Qwen3 post-attention pair.

The fused path follows Liger's normalization precision and folds the residual gradient into the backward store.
Torch operations cover inputs outside the fused kernel's supported layouts and dtypes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import rsqrt

from halo.env import env_flag
from halo.kernels.lowp.fp8_cast import cast
from halo.kernels.lowp.fp8_linear import FP8Operand, grad_operand_scale
from halo.kernels.lowp.quantization import E4M3_MAX
from halo.kernels.rms_norm_backward import resolve_row_schedule

if TYPE_CHECKING:
    from halo.kernels.lowp.fp8_linear import _DelayedScale

# ``HALO_FUSED_ADD_NORM=0`` runs the pair eagerly on CUDA too, for a GPU where this kernel fails to build.
_FUSED_ADD_NORM_ENABLED = env_flag("HALO_FUSED_ADD_NORM", True)

# ``@triton.jit`` bodies read no plain module global, only a constexpr: the same two constants
# ``fp8_cast._cast_kernel`` quantizes with, restated here so the epilogue's arithmetic is the cast's.
_E4M3 = tl.constexpr(E4M3_MAX)
_AMAX_FLOOR = tl.constexpr(448.0 * 1.1754944e-38)

# Liger's ``calculate_settings`` launch table (``liger_kernel/ops/utils.py``), replicated so the block size and
# the warp count match the kernel this one replaces: the ``tl.sum`` reduction tree, and with it the bits of the
# row moment, follow both.
_MAX_FUSED_SIZE = 65536


def _launch_settings(n_cols: int) -> tuple[int, int]:
    block_size = triton.next_power_of_2(n_cols)
    if block_size > _MAX_FUSED_SIZE:
        raise RuntimeError(f"Cannot launch Triton kernel since n = {n_cols} exceeds the recommended blocksize.")
    num_warps = 4
    if block_size >= 32768:
        num_warps = 32
    elif block_size >= 8192:
        num_warps = 16
    elif block_size >= 2048:
        num_warps = 8
    return int(block_size), int(num_warps)


@triton.jit
def _add_rms_norm_forward_kernel(
    S_ptr,
    Y_ptr,
    X_ptr,
    R_ptr,
    W_ptr,
    RSTD_ptr,
    ROW8_ptr,
    TR8_ptr,
    AMAX_IN_ptr,
    AMAX_OUT_ptr,
    DEQ_ptr,
    row_stride,
    rows,
    n_cols,
    eps,
    EMIT8: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    X_row = tl.load(X_ptr + row * row_stride + col_offsets, mask=mask, other=0)
    R_row = tl.load(R_ptr + row * row_stride + col_offsets, mask=mask, other=0)
    # One bf16 add, the same rounding the eager add kernel applies.
    S_row = X_row + R_row
    S_row_f32 = S_row.to(tl.float32)

    eps = eps.to(tl.float32)
    mean_square = tl.sum(S_row_f32 * S_row_f32, axis=0) / n_cols
    rstd = rsqrt(mean_square + eps)
    tl.store(RSTD_ptr + row, rstd)

    # Llama casting: the normalized value is rounded to the input dtype before the weight multiply.
    normed = (S_row_f32 * rstd).to(S_row.dtype)
    W_row = tl.load(W_ptr + col_offsets, mask=mask, other=0)
    Y_row = normed * W_row.to(tl.float32)

    tl.store(S_ptr + row * row_stride + col_offsets, S_row, mask=mask)
    if EMIT8:
        # The producer epilogue: the E4M3 operands the consuming projections would cast the stored bf16 into,
        # from the registers that already hold the value. The bf16 rounding first, so the operand is the one
        # the eager and fused casts of the stored tensor produce; the delayed abs-max lands in the same launch.
        y_bf16 = Y_row.to(S_row.dtype)
        y_f32 = y_bf16.to(tl.float32)
        amax = tl.maximum(tl.load(AMAX_IN_ptr), 1e-30)
        y8 = tl.minimum(tl.maximum(y_f32 * (_E4M3 / amax), -_E4M3), _E4M3).to(tl.float8e4nv)
        tl.store(ROW8_ptr + row * n_cols + col_offsets, y8, mask=mask)
        tl.store(TR8_ptr + col_offsets.to(tl.int64) * rows + row, y8, mask=mask)
        tl.atomic_max(AMAX_OUT_ptr, tl.maximum(tl.max(tl.abs(y_f32), axis=0), _AMAX_FLOOR))
        if row == 0:
            tl.store(DEQ_ptr, amax / _E4M3)
    else:
        tl.store(Y_ptr + row * row_stride + col_offsets, Y_row, mask=mask)


@triton.jit
def _rms_norm_forward_kernel(
    Y_ptr,
    X_ptr,
    W_ptr,
    RSTD_ptr,
    ROW8_ptr,
    TR8_ptr,
    AMAX_IN_ptr,
    AMAX_OUT_ptr,
    DEQ_ptr,
    row_stride,
    rows,
    n_cols,
    eps,
    EMIT8: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """The hidden RMSNorm alone (the input layernorm, no residual add), in Liger's llama casting, with the same
    E4M3 epilogue: the normed value rounds to the input dtype before the weight multiply, and the E4M3 operand is
    the one the cast of that rounded value produces."""
    row = tl.program_id(0).to(tl.int64)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    X_row = tl.load(X_ptr + row * row_stride + col_offsets, mask=mask, other=0)
    X_row_f32 = X_row.to(tl.float32)

    eps = eps.to(tl.float32)
    mean_square = tl.sum(X_row_f32 * X_row_f32, axis=0) / n_cols
    rstd = rsqrt(mean_square + eps)
    tl.store(RSTD_ptr + row, rstd)

    normed = (X_row_f32 * rstd).to(X_row.dtype)
    W_row = tl.load(W_ptr + col_offsets, mask=mask, other=0)
    Y_row = normed * W_row.to(tl.float32)

    if EMIT8:
        y_bf16 = Y_row.to(X_row.dtype)
        y_f32 = y_bf16.to(tl.float32)
        amax = tl.maximum(tl.load(AMAX_IN_ptr), 1e-30)
        y8 = tl.minimum(tl.maximum(y_f32 * (_E4M3 / amax), -_E4M3), _E4M3).to(tl.float8e4nv)
        tl.store(ROW8_ptr + row * n_cols + col_offsets, y8, mask=mask)
        tl.store(TR8_ptr + col_offsets.to(tl.int64) * rows + row, y8, mask=mask)
        tl.atomic_max(AMAX_OUT_ptr, tl.maximum(tl.max(tl.abs(y_f32), axis=0), _AMAX_FLOOR))
        if row == 0:
            tl.store(DEQ_ptr, amax / _E4M3)
    else:
        tl.store(Y_ptr + row * row_stride + col_offsets, Y_row, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "rows_per_program"])
def _add_rms_norm_backward_kernel(
    DS_ptr,
    DY_ptr,
    DX_ptr,
    S_ptr,
    W_ptr,
    RSTD_ptr,
    DW_ptr,
    ROW8_ptr,
    TR8_ptr,
    AMAX_IN_ptr,
    AMAX_OUT_ptr,
    DEQ_ptr,
    row_stride,
    n_rows,
    n_cols,
    offset,
    rows_per_program,
    BLOCK_SIZE: tl.constexpr,
    COMPUTE_DW: tl.constexpr,
    STAGES: tl.constexpr,
    EMIT8: tl.constexpr,
):
    row_block_id = tl.program_id(0).to(tl.int64)
    row_start = row_block_id * rows_per_program
    row_end = tl.minimum(row_start + rows_per_program, n_rows)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    # The accumulator is unconditional: when COMPUTE_DW is a constexpr False, triton dead-code-eliminates it
    # along with the guarded adds and the store.
    dW_row = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    # The delayed abs-max this launch divides the emitted gradient by, read once per program: the gradient scale's
    # read buffer, the value the consuming cast would have divided by.
    if EMIT8:
        amax = tl.maximum(tl.load(AMAX_IN_ptr), 1e-30)

    W_row = tl.load(W_ptr + col_offsets, mask=mask, other=0.0)
    # Liger promotes the weight to fp32 through the zero offset before the gradient multiply.
    W_row = W_row + offset.to(tl.float32)

    for row_idx in tl.range(row_start, row_end, num_stages=STAGES):
        DS_row = tl.load(DS_ptr + row_idx * row_stride + col_offsets, mask=mask, other=0.0)
        DY_row = tl.load(DY_ptr + row_idx * row_stride + col_offsets, mask=mask, other=0.0)
        S_row = tl.load(S_ptr + row_idx * row_stride + col_offsets, mask=mask, other=0.0)
        S_row_f32 = S_row.to(tl.float32)
        rstd_row = tl.load(RSTD_ptr + row_idx)

        # The norm backward sees only the norm path's gradient; the residual branch's gradient (DS) is folded
        # into the store, as the separate s-node add kernel did in the base.
        m = (DY_row * W_row).to(tl.float32)

        dX_row = rstd_row * m
        dX_row += (rstd_row) * (-(1 / n_cols) * rstd_row * rstd_row * tl.sum(m * S_row_f32, axis=0) * S_row_f32)

        if COMPUTE_DW:
            dW_row += DY_row * (S_row_f32 * rstd_row).to(S_row.dtype)

        DX_row = DS_row + dX_row.to(S_row.dtype)
        tl.store(DX_ptr + row_idx * row_stride + col_offsets, DX_row, mask=mask)
        if EMIT8:
            # I3's epilogue: the total gradient this program just formed is the branch consumer's dgrad operand, so
            # the two E4M3 orientations its backward GEMMs read are stores from these registers, and the delayed
            # abs-max lands in the same launch. The bf16 store above stays: the residual stream's own gradient
            # reads it. The measurement goes into the destination buffer; the advance waits for the consumer.
            dx_f32 = DX_row.to(tl.float32)
            g8 = tl.minimum(tl.maximum(dx_f32 * (_E4M3 / amax), -_E4M3), _E4M3).to(tl.float8e4nv)
            tl.store(ROW8_ptr + row_idx * n_cols + col_offsets, g8, mask=mask)
            tl.store(TR8_ptr + col_offsets.to(tl.int64) * n_rows + row_idx, g8, mask=mask)
            tl.atomic_max(AMAX_OUT_ptr, tl.maximum(tl.max(tl.abs(dx_f32), axis=0), _AMAX_FLOOR))

    if COMPUTE_DW:
        tl.store(DW_ptr + row_block_id * n_cols + col_offsets, dW_row, mask=mask)
    if EMIT8 and row_start == 0:
        tl.store(DEQ_ptr, amax / _E4M3)


def _kernel_forward(x: torch.Tensor, r: torch.Tensor, w: torch.Tensor, eps: float):
    rows, n_cols = x.view(-1, x.shape[-1]).shape
    s = torch.empty_like(x)
    y = torch.empty_like(x)
    rstd = torch.empty(rows, dtype=torch.float32, device=x.device)
    block_size, num_warps = _launch_settings(n_cols)
    _add_rms_norm_forward_kernel[(rows,)](
        s,
        y,
        x,
        r,
        w,
        rstd,
        s,  # the emit pointers are dead under EMIT8=False; any buffer of the right device stands in
        s,
        s,
        s,
        s,
        x.stride(-2) if x.dim() > 1 else 1,
        rows,
        n_cols,
        eps,
        False,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    return s, y, rstd


def _kernel_takes_emit8(x: torch.Tensor, r: torch.Tensor | None, w: torch.Tensor) -> bool:
    """The emit8 kernel's own gate: the fused pair's gate, with the residual standing in for itself when the
    caller has none (the input layernorm), so the same layout and dtype rules decide both."""
    return _kernel_takes(x, x if r is None else r, w)


def _kernel_add_norm_emit8(x: torch.Tensor, r: torch.Tensor, w: torch.Tensor, eps: float, scale, row8, tr8, deq):
    """The fused pair whose norm output is quantized in flight: ``s`` and ``rstd`` land as usual, the bf16 ``y`` is
    never written, and the FP8 operands plus the delayed abs-max are the launch's own stores."""
    rows, n_cols = x.view(-1, x.shape[-1]).shape
    s = torch.empty_like(x)
    rstd = torch.empty(rows, dtype=torch.float32, device=x.device)
    scale.next_amax.zero_()
    block_size, num_warps = _launch_settings(n_cols)
    _add_rms_norm_forward_kernel[(rows,)](
        s,
        s,  # dead under EMIT8
        x,
        r,
        w,
        rstd,
        row8,
        tr8,
        scale.amax,
        scale.next_amax,
        deq,
        x.stride(-2) if x.dim() > 1 else 1,
        rows,
        n_cols,
        eps,
        True,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    return s, rstd


def _kernel_rms_norm_emit8(x: torch.Tensor, w: torch.Tensor, eps: float, scale, row8, tr8, deq):
    rows, n_cols = x.view(-1, x.shape[-1]).shape
    rstd = torch.empty(rows, dtype=torch.float32, device=x.device)
    scale.next_amax.zero_()
    block_size, num_warps = _launch_settings(n_cols)
    _rms_norm_forward_kernel[(rows,)](
        x,  # the bf16 output is dead under EMIT8; any buffer of the right device stands in
        x,
        w,
        rstd,
        row8,
        tr8,
        scale.amax,
        scale.next_amax,
        deq,
        x.stride(-2) if x.dim() > 1 else 1,
        rows,
        n_cols,
        eps,
        True,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    return rstd


def _kernel_backward(
    grad_s: torch.Tensor,
    grad_y: torch.Tensor,
    s: torch.Tensor,
    w: torch.Tensor,
    rstd: torch.Tensor,
    needs_dw: bool,
    emit: tuple[torch.Tensor, torch.Tensor, torch.Tensor, _DelayedScale] | None = None,
):
    rows, n_cols = s.view(-1, s.shape[-1]).shape
    dx = torch.empty_like(s)
    sm_count = torch.cuda.get_device_properties(s.device).multi_processor_count
    programs, rows_per_program, stages = resolve_row_schedule(rows, sm_count)
    dw = torch.empty((programs, n_cols), dtype=torch.float32, device=s.device) if needs_dw else None
    block_size, num_warps = _launch_settings(n_cols)
    if emit is not None:
        # The producer resets the measurement's destination before the launch; the advance waits for the consumer's
        # backward, which takes the pair exactly where its own cast would have measured and advanced.
        row8, tr8, deq, scale = emit
        scale.next_amax.zero_()
        _add_rms_norm_backward_kernel[(programs,)](
            grad_s,
            grad_y,
            dx,
            s,
            w,
            rstd,
            dw,
            row8,
            tr8,
            scale.amax,
            scale.next_amax,
            deq,
            s.stride(-2) if s.dim() > 1 else 1,
            rows,
            n_cols,
            0.0,
            rows_per_program,
            BLOCK_SIZE=block_size,
            COMPUTE_DW=needs_dw,
            STAGES=stages,
            EMIT8=True,
            num_warps=num_warps,
        )
    else:
        _add_rms_norm_backward_kernel[(programs,)](
            grad_s,
            grad_y,
            dx,
            s,
            w,
            rstd,
            dw,
            s,  # the emit pointers are dead under EMIT8=False; any buffer of the right device stands in
            s,
            rstd,
            rstd,
            rstd,
            s.stride(-2) if s.dim() > 1 else 1,
            rows,
            n_cols,
            0.0,
            rows_per_program,
            BLOCK_SIZE=block_size,
            COMPUTE_DW=needs_dw,
            STAGES=stages,
            EMIT8=False,
            num_warps=num_warps,
        )
    if needs_dw and dw is not None:
        dw = dw.sum(dim=0).to(w.dtype)
    return dx, dw


def _reference_forward(x: torch.Tensor, r: torch.Tensor, w: torch.Tensor, eps: float):
    """The same algebra in torch ops, mirroring the stock ``Qwen3RMSNorm`` expression order on the moment, so a
    CPU parity run against the stock chain compares like for like."""
    s = x + r
    s_f32 = s.float()
    variance = s_f32.pow(2).mean(-1, keepdim=True)
    rstd = torch.rsqrt(variance + eps)
    normed = (s_f32 * rstd).to(s.dtype)
    return s, w * normed, rstd


def _reference_backward(
    grad_s: torch.Tensor, grad_y: torch.Tensor, s: torch.Tensor, w: torch.Tensor, rstd: torch.Tensor, needs_dw: bool
):
    """The norm backward takes only the norm path's gradient; the residual branch's gradient folds into the
    store exactly as the base's separate s-node add kernel: the norm's dx rounds to the input dtype first, then
    the bf16 add."""
    s_f32 = s.float()
    m = grad_y.float() * w.float()
    n_cols = s.shape[-1]
    dx_norm = rstd * m + rstd * (-(1 / n_cols) * rstd * rstd * (m * s_f32).sum(-1, keepdim=True) * s_f32)
    dx = grad_s + dx_norm.to(s.dtype)
    dw = None
    if needs_dw:
        dw = (grad_y * (s_f32 * rstd).to(s.dtype)).reshape(-1, n_cols).sum(dim=0, dtype=torch.float32).to(w.dtype)
    return dx, dw


def _kernel_takes(x: torch.Tensor, r: torch.Tensor, w: torch.Tensor) -> bool:
    return (
        _FUSED_ADD_NORM_ENABLED
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and r.dtype == x.dtype
        and w.dtype == x.dtype
        and x.shape == r.shape
        and x.is_contiguous()
        and r.is_contiguous()
        and w.is_contiguous()
        and x.dim() >= 1
        and x.shape[-1] <= _MAX_FUSED_SIZE
        and (x.dim() < 2 or x.stride(-1) == 1)
    )


def _backward_kernel_takes(s: torch.Tensor, grad_s: torch.Tensor, grad_y: torch.Tensor) -> bool:
    return (
        _FUSED_ADD_NORM_ENABLED
        and s.is_cuda
        and s.dtype == torch.bfloat16
        and grad_s.dtype == s.dtype
        and grad_y.dtype == s.dtype
        and s.is_contiguous()
        and grad_s.is_contiguous()
        and grad_y.is_contiguous()
        and s.shape[-1] <= _MAX_FUSED_SIZE
    )


class FusedAddRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, r: torch.Tensor, w: torch.Tensor, eps: float):
        needs_any = any(ctx.needs_input_grad)
        if _kernel_takes(x, r, w):
            s, y, rstd = _kernel_forward(x, r, w, eps)
        else:
            s, y, rstd = _reference_forward(x, r, w, eps)
        if needs_any:
            ctx.save_for_backward(s, w, rstd)
        return s, y

    @staticmethod
    def backward(ctx, grad_s: torch.Tensor | None, grad_y: torch.Tensor | None):
        s, w, rstd = ctx.saved_tensors
        needs_x, needs_r, needs_w, _ = ctx.needs_input_grad
        if grad_s is None and grad_y is None:
            return None, None, torch.zeros_like(w) if needs_w else None, None
        if grad_y is None:
            # No norm path: the pair degenerates to the add's pass-through, and the weight takes no gradient.
            return (
                grad_s if needs_x else None,
                grad_s if needs_r else None,
                (torch.zeros_like(w) if needs_w else None),
                None,
            )
        if grad_s is None:
            grad_s = torch.zeros_like(s)
        if _backward_kernel_takes(s, grad_s, grad_y):
            dx, dw = _kernel_backward(grad_s, grad_y, s, w, rstd, needs_w)
        else:
            dx, dw = _reference_backward(grad_s, grad_y, s, w, rstd, needs_w)
        # Both branches of the internal add take the same total gradient, exactly as AddBackward hands one tensor
        # to both of its inputs.
        return dx if needs_x else None, dx if needs_r else None, dw if needs_w else None, None


class FusedAddRMSNormGradEmit(torch.autograd.Function):
    """The fused pair whose backward emits the total gradient's E4M3 operands in flight (I3 in
    ``elementwise-fusion.md``): the gradient this launch computes for the add's two inputs is the branch consumer's
    dgrad operand, so its backward reads the pair from the consumer's gradient scale instead of casting the bf16
    gradient, and the residual stream's own gradient stays bf16. The forward is the stock pair's; the edges stay
    bf16, so the engine carries this gradient unquantized and the arithmetic is the stock path's bit for bit.

    The measurement lands in the scale's destination buffer and waits there: the consumer's backward takes the pair
    exactly where its own cast would have measured and advanced, so a consumer that declines its FP8 backward leaves
    the scale where the stock chain leaves it. The consumer's forward clears the offer, so nothing stale is taken.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, r: torch.Tensor, w: torch.Tensor, eps: float, consumer):
        needs_any = any(ctx.needs_input_grad)
        if _kernel_takes(x, r, w):
            s, y, rstd = _kernel_forward(x, r, w, eps)
        else:
            s, y, rstd = _reference_forward(x, r, w, eps)
        if needs_any:
            ctx.save_for_backward(s, w, rstd)
        ctx.consumer = consumer
        return s, y

    @staticmethod
    def backward(ctx, grad_s: torch.Tensor | None, grad_y: torch.Tensor | None):
        s, w, rstd = ctx.saved_tensors
        needs_x, needs_r, needs_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        if grad_s is None and grad_y is None:
            return None, None, torch.zeros_like(w) if needs_w else None, None
        if grad_y is None:
            # No norm path: the pair degenerates to the add's pass-through, and nothing is emitted.
            return (
                grad_s if needs_x else None,
                grad_s if needs_r else None,
                (torch.zeros_like(w) if needs_w else None),
                None,
            )
        if grad_s is None:
            grad_s = torch.zeros_like(s)
        rows, n_cols = s.view(-1, s.shape[-1]).shape
        scale = grad_operand_scale([ctx.consumer]) if ctx.consumer is not None else None
        if scale is not None:
            buffers = scale.stage_grad_emit(rows, n_cols, s)
            if buffers is not None:
                if _backward_kernel_takes(s, grad_s, grad_y):
                    dx, dw = _kernel_backward(grad_s, grad_y, s, w, rstd, needs_w, emit=(*buffers, scale))
                else:
                    dx, dw = _reference_backward(grad_s, grad_y, s, w, rstd, needs_w)
                    scale.next_amax.zero_()
                    _emit_reference_cast(dx.view(rows, n_cols), scale, *buffers)
                scale.offer_grad_pair(*buffers)
            elif _backward_kernel_takes(s, grad_s, grad_y):
                dx, dw = _kernel_backward(grad_s, grad_y, s, w, rstd, needs_w)
            else:
                dx, dw = _reference_backward(grad_s, grad_y, s, w, rstd, needs_w)
        elif _backward_kernel_takes(s, grad_s, grad_y):
            dx, dw = _kernel_backward(grad_s, grad_y, s, w, rstd, needs_w)
        else:
            dx, dw = _reference_backward(grad_s, grad_y, s, w, rstd, needs_w)
        return dx if needs_x else None, dx if needs_r else None, dw if needs_w else None, None, None


def fused_add_rms_norm(x: torch.Tensor, r: torch.Tensor, norm: torch.nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
    """``(x + r, rmsnorm(x + r) * weight)`` as one kernel pair on CUDA, from ``norm``'s weight and eps."""
    return FusedAddRMSNorm.apply(x, r, norm.weight, norm.variance_epsilon)


def fused_add_rms_norm_grad_emit(
    x: torch.Tensor, r: torch.Tensor, norm: torch.nn.Module, consumer: torch.nn.Linear | None
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """The fused pair whose backward emits the total gradient's E4M3 pair into ``consumer``'s gradient scale (I3):
    ``consumer`` is the linear the branch output fed, whose backward reads the pair instead of casting the bf16
    gradient. Returns ``None`` when the consumer cannot take one (not an armed FP8Linear, no scaling state yet, its
    gradient scale unprimed or a refused GEMM): the caller runs :func:`fused_add_rms_norm` and nothing changes."""
    if consumer is None or grad_operand_scale([consumer]) is None:
        return None
    return FusedAddRMSNormGradEmit.apply(x, r, norm.weight, norm.variance_epsilon, consumer)


def _emit_reference_cast(y: torch.Tensor, scale, row8: torch.Tensor, tr8: torch.Tensor, deq: torch.Tensor) -> None:
    """The eager cast of the bf16 ``y`` the kernel would have stored, unpacked into the producer's buffers. This is
    :func:`halo.kernels.lowp.fp8_cast.cast`'s own eager branch, so the operands, the dequantization scale and the
    carried abs-max are the stock path's by construction."""
    rows, n_cols = y.view(-1, y.shape[-1]).shape
    row_ref, tr_ref, deq_ref = cast(y.view(rows, n_cols), scale.amax, carried=scale.next_amax, extended=True)
    assert tr_ref is not None
    row8.copy_(row_ref.view(row8.shape))
    tr8.copy_(tr_ref.view(tr8.shape))
    deq.copy_(deq_ref)


class _Emit8NormFunction(torch.autograd.Function):
    """Shared backward of the two emit8 norms. The operand consumers' summed bf16 gradient is the norm path's
    ``grad_y``; the buffers and the scale take no gradient of their own."""

    @staticmethod
    def _backward(ctx, grad_s: torch.Tensor | None, grad_y: torch.Tensor | None):
        s, w, rstd = ctx.saved_tensors
        rstd = rstd.reshape(-1, 1)
        needs_x = ctx.needs_input_grad[0]
        needs_r = ctx.needs_input_grad[1]
        needs_w = ctx.needs_input_grad[2]
        if grad_y is None:
            if grad_s is None:
                return (None, None, torch.zeros_like(w) if needs_w else None)
            return (grad_s if needs_x else None, grad_s if needs_r else None, torch.zeros_like(w) if needs_w else None)
        if grad_s is None:
            grad_s = torch.zeros_like(s)
        if _backward_kernel_takes(s, grad_s, grad_y):
            dx, dw = _kernel_backward(grad_s, grad_y, s, w, rstd, needs_w)
        else:
            dx, dw = _reference_backward(grad_s, grad_y, s, w, rstd, needs_w)
        return dx if needs_x else None, dx if needs_r else None, dw if needs_w else None


class FusedAddRMSNormEmit8(torch.autograd.Function):
    """The fused residual add and RMSNorm whose norm output is emitted as E4M3 operands in flight: the bf16 the
    projections would read and cast never lands in memory, and the delayed abs-max is the same launch's
    ``atomic_max``. The operand buffers arrive pre-allocated from the producer's stable cache; the second output is
    the producer's unwritten bf16 gradient edge, which the consuming projections' backward return their input
    gradient through, because an E4M3 graph output would have the engine quantize that gradient."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, r: torch.Tensor, w: torch.Tensor, eps: float, scale, row8, tr8, deq, proxy):
        needs_any = ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[2]
        if _kernel_takes_emit8(x, r, w):
            s, rstd = _kernel_add_norm_emit8(x, r, w, eps, scale, row8, tr8, deq)
        else:
            s = x + r
            rstd = torch.empty((s.view(-1, s.shape[-1]).shape[0], 1), dtype=torch.float32, device=s.device)
            _reference_forward_into(s, eps, rstd)
            _emit_reference_cast(w * (s.float() * rstd).to(s.dtype), scale, row8, tr8, deq)
        scale.advance_after_emit()
        if needs_any:
            ctx.save_for_backward(s, w, rstd)
        # A detached alias of the cached buffer: a distinct output object so autograd attaches this Function's
        # node to the edge, over storage that stays at the cache's fixed address for the capture's replays.
        return s, proxy.detach()

    @staticmethod
    def backward(ctx, grad_s: torch.Tensor | None, grad_proxy: torch.Tensor | None):
        grad_y = grad_proxy.reshape(ctx.saved_tensors[0].shape) if grad_proxy is not None else None
        dx, dx_r, dw = _Emit8NormFunction._backward(ctx, grad_s, grad_y)
        return (
            dx,
            dx_r,
            dw,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class RMSNormEmit8(torch.autograd.Function):
    """The input layernorm's forward emitting its output as E4M3 operands in flight. The backward reuses the fused
    add and norm backward with a zero residual gradient, which is bit exact: the store adds a bf16 zero. The output
    is the producer's unwritten bf16 gradient edge, which the consuming projections' backward return their input
    gradient through, because an E4M3 graph output would have the engine quantize that gradient."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, eps: float, scale, row8, tr8, deq, proxy):
        if _kernel_takes_emit8(x, None, w):
            rstd = _kernel_rms_norm_emit8(x, w, eps, scale, row8, tr8, deq)
        else:
            rstd = torch.empty((x.view(-1, x.shape[-1]).shape[0], 1), dtype=torch.float32, device=x.device)
            _reference_forward_into(x, eps, rstd)
            _emit_reference_cast(w * (x.float() * rstd).to(x.dtype), scale, row8, tr8, deq)
        scale.advance_after_emit()
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(x, w, rstd)
        return proxy.detach()

    @staticmethod
    def backward(ctx, grad_proxy: torch.Tensor | None):
        x, w, rstd = ctx.saved_tensors
        rstd = rstd.reshape(-1, 1)
        if grad_proxy is None:
            needs_w = ctx.needs_input_grad[1]
            return None, torch.zeros_like(w) if needs_w else None
        grad_y = grad_proxy.reshape(x.shape)
        grad_s = torch.zeros_like(x)
        if _backward_kernel_takes(x, grad_s, grad_y):
            dx, dw = _kernel_backward(grad_s, grad_y, x, w, rstd, ctx.needs_input_grad[1])
        else:
            dx, dw = _reference_backward(grad_s, grad_y, x, w, rstd, ctx.needs_input_grad[1])
        return (
            dx if ctx.needs_input_grad[0] else None,
            dw if ctx.needs_input_grad[1] else None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def _reference_forward_into(s: torch.Tensor, eps: float, rstd: torch.Tensor) -> None:
    """The norm moment of :func:`_reference_forward` over an already-added ``s``, writing ``rstd`` ([rows, 1]) in
    place. No bf16 ``y`` is materialized: the emit reference quantizes the values the kernel rounds."""
    s_f32 = s.float()
    variance = s_f32.pow(2).mean(-1, keepdim=True)
    rstd.copy_(torch.rsqrt(variance + eps))


def add_rms_norm_emit8(x: torch.Tensor, r: torch.Tensor, norm: torch.nn.Module, scale):
    """The fused pair emitting the norm output's E4M3 operand through the projections' shared delayed ``scale``.

    Returns ``(s, operand)`` with ``s`` the next residual and ``operand`` the FP8Operand the consuming projections
    take in place of the bf16, or ``None`` when ``scale`` cannot emit this call (unprimed, no buffers, or inside a
    capture that has none): the caller runs the stock pair and the projections cast the bf16.
    """
    rows, n_cols = x.view(-1, x.shape[-1]).shape
    buffers = scale.begin_emit(rows, n_cols, x)
    if buffers is None:
        return None
    row8, tr8, deq, proxy = buffers
    s, edge = FusedAddRMSNormEmit8.apply(x, r, norm.weight, norm.variance_epsilon, scale, row8, tr8, deq, proxy)
    return s, FP8Operand(row8, tr8, deq, edge)


def rms_norm_emit8(x: torch.Tensor, norm: torch.nn.Module, scale):
    """The input layernorm emitting its output's E4M3 operand through ``scale``: the operand as the single graph
    output, or ``None`` on the same conditions :func:`add_rms_norm_emit8` declines."""
    rows, n_cols = x.view(-1, x.shape[-1]).shape
    buffers = scale.begin_emit(rows, n_cols, x)
    if buffers is None:
        return None
    row8, tr8, deq, proxy = buffers
    edge = RMSNormEmit8.apply(x, norm.weight, norm.variance_epsilon, scale, row8, tr8, deq, proxy)
    return FP8Operand(row8, tr8, deq, edge)
