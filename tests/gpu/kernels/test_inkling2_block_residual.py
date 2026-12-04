"""Inkling 2's fused block attention residual against the eager fp32 chain transformers ships for the module: forward
and the block states', partial state's and query's gradients, fp32 and bf16, at one and three queries and up to the full
eight-block stack, including the 4096-position shapes of the reference run. The fused form computes the same
``softmax_blocks(rms_norm(cat(blocks, partial)) @ query.T / sqrt(hidden))`` and its analytic backward, so the difference
is the reduction order and the bf16 casts, bounded well below what a wrong formula would give."""

import torch

from halo.kernels.block_residual import fused_block_attention_residual
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err

# Forward and the query's gradient are always fp32 (the chain casts the states and the query is an fp32 parameter), so
# their bound is the reduction's reorder alone.
_FP32 = 1e-6
# bf16: the block and partial gradients store back into bf16 leaves, so a reduction reorder moves a value past a
# rounding boundary in at most a few columns.
_BF16_GRAD = 2e-2
_SEQ = 4096


def _eager(block_states: torch.Tensor, partial: torch.Tensor, query: torch.Tensor) -> tuple[torch.Tensor, ...]:
    stacked = torch.cat([block_states, partial.unsqueeze(-2)], dim=-2).float()
    hidden = stacked.shape[-1]
    s = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + 1e-6)
    q = query.float().view(-1, hidden)
    weights = (s @ q.T * hidden**-0.5).softmax(dim=-2)
    return (weights.transpose(-1, -2) @ s).unbind(-2)


def _inputs(positions, blocks, hidden, num_queries, dtype, device, seed):
    generator = torch.Generator(device=device).manual_seed(seed)
    block_states = torch.randn(positions, blocks, hidden, generator=generator, device=device, dtype=dtype)
    partial = torch.randn(positions, hidden, generator=generator, device=device, dtype=dtype)
    query = torch.randn(num_queries, hidden, generator=generator, device=device, dtype=torch.float32)
    return block_states, partial, query


def _grads(positions, hidden, num_queries, device, seed):
    generator = torch.Generator(device=device).manual_seed(seed)
    return [torch.randn(positions, hidden, generator=generator, device=device) for _ in range(num_queries)]


def _residual(device, dtype, positions, blocks, hidden, num_queries) -> None:
    state_tol = _FP32 if dtype == torch.float32 else _BF16_GRAD
    block_states, partial, query = _inputs(positions, blocks, hidden, num_queries, dtype, device, 0)
    grads = _grads(positions, hidden, num_queries, device, 1)

    got_block = block_states.clone().requires_grad_(True)
    got_partial = partial.clone().requires_grad_(True)
    got_query = query.clone().requires_grad_(True)
    got = fused_block_attention_residual(got_block, got_partial, got_query)
    sum((output * grad).sum() for output, grad in zip(got, grads, strict=False)).backward()

    ref_block = block_states.clone().requires_grad_(True)
    ref_partial = partial.clone().requires_grad_(True)
    ref_query = query.clone().requires_grad_(True)
    reference = _eager(ref_block, ref_partial, ref_query)
    sum((output * grad).sum() for output, grad in zip(reference, grads, strict=False)).backward()

    assert fro_rel_err(torch.stack(got), torch.stack(reference)) <= _FP32
    assert fro_rel_err(got_block.grad, ref_block.grad) <= state_tol
    assert fro_rel_err(got_partial.grad, ref_partial.grad) <= state_tol
    assert fro_rel_err(got_query.grad, ref_query.grad) <= _FP32


@gpu_test_main(exact_world_size=1, prefix="inkling2_block_residual_kernel")
def run(ctx):
    device = ctx.device
    checks: dict[str, bool] = {}
    for dtype, label in ((torch.float32, "fp32"), (torch.bfloat16, "bf16")):
        for positions, blocks, hidden, num_queries in (
            (7, 1, 64, 1),
            (7, 8, 128, 3),
            (1024, 8, 128, 1),
            (2048, 8, 128, 1),
            (_SEQ, 8, 128, 1),
            (_SEQ, 8, 128, 3),
        ):
            name = f"{label}_{positions}x{blocks}x{hidden}_q{num_queries}"
            record_check(
                checks, name, lambda d=dtype, p=positions, b=blocks, h=hidden, q=num_queries: _residual(device, d, p, b, h, q)
            )
    return {"checks": checks}


if __name__ == "__main__":
    run()
