"""Row scaled E4M3FN GEMMs for bias free BF16 decoder projections."""

from __future__ import annotations

import logging
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.kernels.lowp.quantization import E4M3_MAX

logger = logging.getLogger(__name__)


def quantize_fp8_rows(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a row major FP8 operand and one FP32 dequantization scale per row."""
    low, high = torch.aminmax(matrix, dim=1, keepdim=True)
    amax = torch.maximum(low.abs(), high.abs()).float()
    scale = (amax / E4M3_MAX).clamp_min(torch.finfo(torch.float32).tiny)
    scaled = (matrix / scale).clamp_(-E4M3_MAX, E4M3_MAX)
    quantized = scaled.to(torch.float8_e4m3fn, memory_format=torch.contiguous_format)
    return quantized, scale


def _fp8_mm(left: torch.Tensor, right_rows: torch.Tensor) -> torch.Tensor:
    """Compute left @ right_rows.T with independent scales on the free axes."""
    rows, contraction = left.shape
    cols = right_rows.shape[0]
    if min(rows, cols, contraction) < 16 or contraction % 16 or cols % 16:
        return left @ right_rows.t()
    a, scale_a = quantize_fp8_rows(left)
    b, scale_b = quantize_fp8_rows(right_rows)
    try:
        return torch._scaled_mm(  # pyright: ignore[reportPrivateImportUsage]
            a, b.t(), scale_a, scale_b.t(), out_dtype=torch.bfloat16, use_fast_accum=False
        )
    except RuntimeError as exc:
        if not isinstance(exc, NotImplementedError) and "CUBLAS_STATUS_NOT_SUPPORTED" not in str(exc):
            raise
        logger.warning("FP8 scaled matmul rejected (%d, %d, %d). Using BF16.", rows, cols, contraction)
    return left @ right_rows.t()


class _FP8LinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, fp8_backward: bool) -> torch.Tensor:
        flat = x.reshape(-1, weight.shape[1])
        ctx.save_for_backward(flat, weight)
        ctx.input_shape = x.shape
        ctx.fp8_backward = fp8_backward
        return _fp8_mm(flat, weight).reshape(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        x, weight = ctx.saved_tensors
        grad = grad.reshape(-1, weight.shape[0])
        grad_x = grad_weight = None
        if ctx.needs_input_grad[0]:
            grad_x = _fp8_mm(grad, weight.t()) if ctx.fp8_backward else grad @ weight
            grad_x = grad_x.reshape(ctx.input_shape)
        if ctx.needs_input_grad[1]:
            grad_weight = _fp8_mm(grad.t(), x.t()) if ctx.fp8_backward else grad.t() @ x
        return grad_x, grad_weight, None


class FP8Linear(nn.Linear):
    """Retype an existing linear without replacing any parameters or adding checkpoint state."""

    fp8_backward: bool = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight
        if self.bias is not None or not x.is_cuda or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
            return F.linear(x, weight, self.bias)
        return _FP8LinearFunction.apply(x, weight, self.fp8_backward)  # type: ignore[return-value]

    @classmethod
    def convert_(cls, linear: nn.Linear, *, fp8_backward: bool) -> None:
        if type(linear) is not nn.Linear or "forward" in vars(linear) or linear.bias is not None:
            raise TypeError("FP8 requires an unmodified bias free nn.Linear.")
        linear.__class__ = cls
        cast(FP8Linear, linear).fp8_backward = fp8_backward
