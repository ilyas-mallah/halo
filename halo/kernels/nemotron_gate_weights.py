"""Selected Nemotron sigmoid gate weights with one gather and normalization kernel per direction."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["rows", "scale", "epsilon"])
def _gate_weights_kernel(
    scores_ptr,
    indices_ptr,
    grad_ptr,
    out_ptr,
    rows,
    scale,
    epsilon,
    EXPERTS: tl.constexpr,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    E_PAD: tl.constexpr,
    NORMALIZE: tl.constexpr,
    BACKWARD: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    k = tl.arange(0, K_PAD)
    slot = row[:, None] * TOP_K + k[None, :]
    valid_slot = (row[:, None] < rows) & (k[None, :] < TOP_K)
    idx = tl.load(indices_ptr + slot, valid_slot, other=0).to(tl.int32)
    picked_ptrs = scores_ptr + row[:, None] * EXPERTS + idx
    if NORMALIZE:
        picked = tl.load(picked_ptrs, valid_slot, other=0.0)
        denom = tl.sum(picked, axis=1) + epsilon
        normalized = tl.div_rn(picked, denom[:, None])
    if not BACKWARD:
        if not NORMALIZE:
            normalized = tl.load(picked_ptrs, valid_slot, other=0.0)
        tl.store(out_ptr + slot, normalized * scale, valid_slot)
    else:
        grad = tl.load(grad_ptr + slot, valid_slot, other=0.0) * scale
        if NORMALIZE:
            terms = -grad * tl.div_rn(normalized, denom[:, None])
            denom_grad = tl.sum(tl.where(valid_slot, terms, 0.0), axis=1)
            grad = tl.div_rn(grad, denom[:, None]) + denom_grad[:, None]
        e = tl.arange(0, E_PAD)
        # Replay may pick the same expert more than once for a token.
        selected = (e[None, :, None] == idx[:, None, :]) & valid_slot[:, None, :]
        grad_score = tl.sum(tl.where(selected, grad[:, None, :], 0.0), axis=2)
        offset = row[:, None] * EXPERTS + e[None, :]
        valid_expert = (row[:, None] < rows) & (e[None, :] < EXPERTS)
        scores = tl.load(scores_ptr + offset, valid_expert, other=0.0)
        tl.store(out_ptr + offset, (grad_score * (1.0 - scores)) * scores, valid_expert)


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
        block_rows = 16
        _gate_weights_kernel[(triton.cdiv(rows, block_rows),)](
            scores, indices, out, out, rows, scale, epsilon, BACKWARD=False, BLOCK_ROWS=block_rows, **ctx.launch
        )
        return out

    @staticmethod
    def backward(ctx, dy):
        scores, indices = ctx.saved_tensors
        dx = torch.empty_like(scores)
        rows = scores.shape[0]
        block_rows = 4
        _gate_weights_kernel[(triton.cdiv(rows, block_rows),)](
            scores,
            indices,
            dy.contiguous(),
            dx,
            rows,
            ctx.scale,
            ctx.epsilon,
            BACKWARD=True,
            BLOCK_ROWS=block_rows,
            **ctx.launch,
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
