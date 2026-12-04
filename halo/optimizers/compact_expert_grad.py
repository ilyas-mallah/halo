"""Single-backward bf16 gradient storage for unsharded fp32 master expert weights."""

from dataclasses import dataclass

import torch


@dataclass
class CompactExpertGradient:
    divisor: int
    grad: torch.Tensor | None = None


def compact_expert_gradient(param: torch.Tensor) -> CompactExpertGradient | None:
    return getattr(param, "_halo_compact_expert_gradient", None)


class CompactExpertCast(torch.autograd.Function):
    """Keep the grouped GEMM's native bf16 dW before autograd casts it to the master dtype."""

    @staticmethod
    def forward(ctx, weight: torch.Tensor, storage: CompactExpertGradient) -> torch.Tensor:
        ctx.storage = storage
        return weight.bfloat16()

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        if grad.dtype != torch.bfloat16 or ctx.storage.grad is not None:
            raise RuntimeError("Compact expert gradients require one bf16 grouped GEMM weight gradient per step.")
        ctx.storage.grad = grad.detach()
        return None, None
