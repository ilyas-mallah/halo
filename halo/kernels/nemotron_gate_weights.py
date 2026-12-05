"""Selected gate scores with one gather and normalization kernel per direction."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import torch
import triton
import triton.language as tl

from halo.kernels.triton_launch import install_cached_launch


@install_cached_launch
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
    picked = tl.load(scores_ptr + row[:, None] * EXPERTS + idx, valid_slot, other=0.0)
    if NORMALIZE:
        denom = tl.sum(picked, axis=1) + epsilon
        normalized = tl.div_rn(picked, denom[:, None])
    else:
        denom = tl.full((BLOCK_ROWS,), 1.0, tl.float32)
        normalized = picked
    if not BACKWARD:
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
        tl.store(out_ptr + offset, grad_score, valid_expert)


class _NemotronGateWeights(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, indices, scale, epsilon, normalize):
        rows, experts = scores.shape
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
        launch = cast(Callable[..., None], _gate_weights_kernel[(triton.cdiv(rows, block_rows),)])
        launch(scores, indices, out, out, rows, scale, epsilon, BACKWARD=False, BLOCK_ROWS=block_rows, **ctx.launch)
        return out

    @staticmethod
    def backward(ctx, dy):
        scores, indices = ctx.saved_tensors
        dx = torch.empty_like(scores)
        rows = scores.shape[0]
        block_rows = 4
        launch = cast(Callable[..., None], _gate_weights_kernel[(triton.cdiv(rows, block_rows),)])
        launch(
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
        return dx, None, None, None, None


def nemotron_gate_weights(
    scores: torch.Tensor,
    indices: torch.Tensor,
    scale: float,
    epsilon: float,
    normalize: bool,
) -> torch.Tensor:
    """Gather the selected ``scores``, renormalize and scale them, returning the gradient to ``scores`` alone: the
    score function's own derivative stays autograd's, so a family routing on softmax keeps a correct one."""
    return _NemotronGateWeights.apply(scores, indices, scale, epsilon, normalize)


def warm_nemotron_gate_weights(
    scores: torch.Tensor, top_k: int, scale: float, epsilon: float, normalize: bool
) -> None:
    """Load both gate kernels before the first dispatch, including under reentrant checkpointing."""
    with (
        torch.inference_mode(False),
        torch.enable_grad(),
        torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
    ):
        probe = torch.zeros((1, scores.shape[1]), device=scores.device, dtype=scores.dtype, requires_grad=True)
        indices = torch.arange(top_k, device=scores.device).view(1, -1)
        torch.autograd.grad(nemotron_gate_weights(probe, indices, scale, epsilon, normalize).sum(), probe)
