"""Selected Nemotron sigmoid gate weights with one gather and normalization kernel per direction."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["scale", "epsilon"])
def _gate_weights_kernel(
    scores_ptr,
    indices_ptr,
    grad_ptr,
    out_ptr,
    scale,
    epsilon,
    EXPERTS: tl.constexpr,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    E_PAD: tl.constexpr,
    NORMALIZE: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    row = tl.program_id(0)
    k = tl.arange(0, K_PAD)
    idx = tl.load(indices_ptr + row * TOP_K + k, k < TOP_K, other=0).to(tl.int32)
    if NORMALIZE:
        picked = tl.load(scores_ptr + row * EXPERTS + idx, k < TOP_K, other=0.0)
        denom = tl.sum(picked, axis=0) + epsilon
        normalized = tl.div_rn(picked, denom)
    if not BACKWARD:
        if not NORMALIZE:
            normalized = tl.load(scores_ptr + row * EXPERTS + idx, k < TOP_K, other=0.0)
        tl.store(out_ptr + row * TOP_K + k, normalized * scale, k < TOP_K)
    else:
        grad = tl.load(grad_ptr + row * TOP_K + k, k < TOP_K, other=0.0) * scale
        if NORMALIZE:
            denom_grad = tl.sum(tl.where(k < TOP_K, -grad * tl.div_rn(normalized, denom), 0.0), axis=0)
            grad = tl.div_rn(grad, denom) + denom_grad
        e = tl.arange(0, E_PAD)
        # Replay may pick the same expert more than once for a token.
        grad_score = tl.sum(tl.where((e[:, None] == idx[None, :]) & (k[None, :] < TOP_K), grad[None, :], 0.0), 1)
        scores = tl.load(scores_ptr + row * EXPERTS + e, e < EXPERTS, other=0.0)
        tl.store(out_ptr + row * EXPERTS + e, (grad_score * (1.0 - scores)) * scores, e < EXPERTS)


class _NemotronGateWeights(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, scores, indices, scale, epsilon, normalize):
        rows, experts = logits.shape
        _, top_k = indices.shape
        scores, indices = scores.contiguous(), indices.contiguous()
        out = torch.empty_like(indices, dtype=scores.dtype)
        ctx.save_for_backward(scores, indices)
        ctx.launch = {
            "EXPERTS": experts,
            "TOP_K": top_k,
            "K_PAD": triton.next_power_of_2(top_k),
            "E_PAD": triton.next_power_of_2(experts),
            "NORMALIZE": normalize,
            "enable_fp_fusion": False,
        }
        ctx.scale, ctx.epsilon = scale, epsilon
        _gate_weights_kernel[(rows,)](scores, indices, out, out, scale, epsilon, BACKWARD=False, **ctx.launch)
        return out

    @staticmethod
    def backward(ctx, dy):
        scores, indices = ctx.saved_tensors
        dx = torch.empty_like(scores)
        _gate_weights_kernel[(scores.shape[0],)](
            scores, indices, dy.contiguous(), dx, ctx.scale, ctx.epsilon, BACKWARD=True, **ctx.launch
        )
        return dx, None, None, None, None, None


def nemotron_gate_weights(
    logits: torch.Tensor,
    scores: torch.Tensor,
    indices: torch.Tensor,
    scale: float,
    epsilon: float,
    normalize: bool,
) -> torch.Tensor:
    """Gather from sigmoid scores computed on detached logits and return the gradient to the live logits."""
    return _NemotronGateWeights.apply(logits, scores, indices, scale, epsilon, normalize)
