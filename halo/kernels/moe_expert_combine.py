"""The expert down projection and the weighted unpermute as one autograd function that keeps no expert output: with a
frozen down weight the router weight's gradient is read off the GLU output and the down GEMM's data gradient, which
the backward computes anyway (:class:`MoEGluDownUnpermute`). ``HALO_MOE_EXPERT_OUTPUT_RECOMPUTE=1`` takes this path;
it changes the last bf16 rounding of every gradient through the experts."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F

from halo.env import env_flag
from halo.kernels.grouped_mm import grouped_mm_grads
from halo.kernels.moe_permute import gather_reduce_rows

_EXPERT_OUTPUT_RECOMPUTE = env_flag("HALO_MOE_EXPERT_OUTPUT_RECOMPUTE", False)


def expert_output_recompute_enabled() -> bool:
    return _EXPERT_OUTPUT_RECOMPUTE


class MoEGluDownUnpermute(torch.autograd.Function):
    """``out[r] = sum_k w[j] * (glu(gate_up)[j] @ down_weight[expert(j)])`` for ``j = inv_map[r, k]``, for a frozen
    ``down_weight`` ``[experts, intermediate, hidden]``. ``glu`` maps ``[rows, 2 * intermediate]`` to
    ``[rows, intermediate]``; ``offs`` are the int32 group ends.

    The unfused path saves ``expert_out`` because the router weight's gradient is ``<grad_out[token], expert_out[row]>``.
    With a frozen ``W`` that dot is ``<grad_out[token] @ W^T, glu[row]>``, and ``grad_out[token] @ W^T`` is the data
    gradient GEMM of the down projection, so this function saves the GLU input, which the activation saves anyway, and
    replays the activation in its backward for the GLU output and its gradient. The forward is the unfused path's, bit
    for bit. The backward scales by the router weight after the GEMM, where the unfused path scales before it."""

    @staticmethod
    def forward(
        ctx,
        gate_up: torch.Tensor,
        down_weight: torch.Tensor,
        offs: torch.Tensor,
        weights: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        inv_map: torch.Tensor,
        glu: Callable[[torch.Tensor], torch.Tensor],
    ):
        offs = offs.to(torch.int32)
        expert_out = F.grouped_mm(glu(gate_up), down_weight, offs=offs).contiguous()
        weights = weights.contiguous()
        ctx.glu = glu
        ctx.save_for_backward(gate_up, down_weight, offs, weights, sorted_token_idx.contiguous())
        return gather_reduce_rows(expert_out, inv_map, weights)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate_up, down_weight, offs, weights, sorted_token_idx = ctx.saved_tensors
        gathered = grad_out.index_select(0, sorted_token_idx)
        # The data gradient of the down GEMM for the unscaled gradient: the router weight's dot and, scaled, the GLU's.
        grad_glu_unscaled, _ = grouped_mm_grads(None, down_weight, gathered, offs, needs_a=True, needs_b=False)
        accumulate = torch.promote_types(gate_up.dtype, torch.float32)  # fp32 at least, fp64 kept
        with torch.enable_grad():
            gate_up_ = gate_up.detach().requires_grad_()
            glu_out = ctx.glu(gate_up_)
            grad_glu = (grad_glu_unscaled.to(accumulate) * weights.unsqueeze(-1).to(accumulate)).to(glu_out.dtype)
            (grad_gate_up,) = torch.autograd.grad(glu_out, gate_up_, grad_glu)
        grad_weights = None
        if ctx.needs_input_grad[3]:
            grad_weights = (
                (grad_glu_unscaled.to(accumulate) * glu_out.detach().to(accumulate)).sum(-1).to(weights.dtype)
            )
        return grad_gate_up, None, None, grad_weights, None, None, None
