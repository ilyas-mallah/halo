"""A LoRA linear whose scale rides the epilogue of its add and the alpha of its backward GEMMs, where that changes no
bit of PEFT's ``result + lora_B(lora_A(x)) * scaling``. A scale of ``2^k`` (k >= 0) multiplies a rounded value exactly,
so ``base + s * b`` rounded once equals ``base + round(s * b)``, and the backward's ``s * (g @ B)`` equals the
product of ``round(s * g)`` that PEFT's mul feeds the same GEMMs. Any other scale, dtype or adapter shape keeps PEFT's
chain."""

import math
from types import MethodType

import torch
import torch.nn.functional as F
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn

from halo.kernels.unfused_kernels import is_kernel_fused


class _LoraEpilogue(torch.autograd.Function):
    @staticmethod
    def forward(ctx, base, x, lora_a, lora_b, scale):
        a = F.linear(x, lora_a)
        ctx.save_for_backward(x, a, lora_a, lora_b)
        ctx.scale = scale
        return torch.add(base, F.linear(a, lora_b), alpha=scale)

    @staticmethod
    def backward(ctx, grad):
        x, a, lora_a, lora_b = ctx.saved_tensors
        g, x2, a2 = (t.reshape(-1, t.shape[-1]) for t in (grad, x, a))
        zero = g.new_zeros(())
        # the operand layouts autograd gives F.linear's backward, so each GEMM is the one PEFT's chain launches
        d_a = torch.addmm(zero, g, lora_b, beta=0, alpha=ctx.scale)
        d_b = torch.addmm(zero, a2.t(), g, beta=0, alpha=ctx.scale).t() if ctx.needs_input_grad[3] else None
        d_lora_a = (x2.t() @ d_a).t() if ctx.needs_input_grad[2] else None
        d_x = (d_a @ lora_a).view_as(x) if ctx.needs_input_grad[1] else None
        return grad, d_x, d_lora_a, d_b, None


def _exact(layer: LoraLinear, x: torch.Tensor, args: tuple, kwargs: dict) -> str | None:
    """The one adapter ``layer`` applies as ``base + lora_B(lora_A(x)) * 2^k`` on one dtype, else None."""
    names = layer.active_adapters
    if args or kwargs or layer.disable_adapters or layer.merged or len(names) != 1:
        return None
    name = names[0]
    if name not in layer.lora_A or name in layer.lora_variant or not isinstance(layer.lora_dropout[name], nn.Identity):
        return None
    scale = layer.scaling[name]
    dtypes = {
        x.dtype,
        layer.lora_A[name].weight.dtype,
        layer.lora_B[name].weight.dtype,
        layer.get_base_layer().weight.dtype,
    }
    return name if len(dtypes) == 1 and scale >= 1 and math.frexp(scale)[0] == 0.5 else None


def _forward(self: LoraLinear, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    if (name := _exact(self, x, args, kwargs)) is None:
        return LoraLinear.forward(self, x, *args, **kwargs)
    return _LoraEpilogue.apply(
        self.base_layer(x), x, self.lora_A[name].weight, self.lora_B[name].weight, self.scaling[name]
    )


def install_lora_epilogue(model: nn.Module) -> None:
    """Route each PEFT LoRA linear of ``model`` through :func:`_forward`, unless ``HALO_UNFUSED_KERNELS`` lists
    ``lora_epilogue``."""
    if is_kernel_fused("lora_epilogue"):
        for module in model.modules():
            if type(module) is LoraLinear:
                module.forward = MethodType(_forward, module)
