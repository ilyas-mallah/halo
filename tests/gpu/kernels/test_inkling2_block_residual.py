"""Inkling 2's fused block attention residual against the upstream eager formula evaluated in fp64.

Check the forward and all three gradients with fp32 and bf16 states at one and three queries, through the full
eight-block stack and 4096 positions, and at the dtypes and width Inkling-2-Mini's decoder and message read hand it.
"""

import torch

from halo.kernels.block_residual import fused_block_attention_residual
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err

# Bound fp32 rounding in the forward and query gradient against the fp64 reference.
_FP32 = 1e-6
# bf16: the block and partial gradients store back into bf16 leaves, so a reduction reorder moves a value past a
# rounding boundary in at most a few columns.
_BF16_GRAD = 2e-2
_SEQ = 4096
_MINI_HIDDEN = 2304


def _eager(block_states: torch.Tensor, partial: torch.Tensor, query: torch.Tensor) -> tuple[torch.Tensor, ...]:
    stacked = torch.cat([block_states, partial.unsqueeze(-2)], dim=-2).double()
    hidden = stacked.shape[-1]
    s = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + 1e-6)
    q = query.double().view(-1, hidden)
    weights = (s @ q.T * hidden**-0.5).softmax(dim=-2)
    return (weights.transpose(-1, -2) @ s).unbind(-2)


def _inputs(positions, blocks, hidden, num_queries, dtype, device, seed, partial_dtype=None):
    generator = torch.Generator(device=device).manual_seed(seed)
    block_states = torch.randn(positions, blocks, hidden, generator=generator, device=device, dtype=dtype)
    partial = torch.randn(positions, hidden, generator=generator, device=device, dtype=partial_dtype or dtype)
    query = torch.randn(num_queries, hidden, generator=generator, device=device, dtype=torch.float32)
    return block_states, partial, query


def _grads(positions, hidden, num_queries, device, seed):
    generator = torch.Generator(device=device).manual_seed(seed)
    return [torch.randn(positions, hidden, generator=generator, device=device) for _ in range(num_queries)]


def _residual(device, dtype, positions, blocks, hidden, num_queries, partial_dtype=None) -> None:
    state_tol = _FP32 if dtype == torch.float32 else _BF16_GRAD
    block_states, partial, query = _inputs(positions, blocks, hidden, num_queries, dtype, device, 0, partial_dtype)
    grads = _grads(positions, hidden, num_queries, device, 1)

    got_block = block_states.clone().requires_grad_(True)
    got_partial = partial.clone().requires_grad_(True)
    got_query = query.clone().requires_grad_(True)
    got = fused_block_attention_residual(got_block, got_partial, got_query).unbind(-2)
    got_grads = torch.autograd.grad(got, (got_block, got_partial, got_query), grads)

    ref_block = block_states.clone().requires_grad_(True)
    ref_partial = partial.clone().requires_grad_(True)
    ref_query = query.clone().requires_grad_(True)
    reference = _eager(ref_block, ref_partial, ref_query)
    ref_grads = torch.autograd.grad(reference, (ref_block, ref_partial, ref_query), grads)

    assert fro_rel_err(torch.stack(got), torch.stack(reference)) <= _FP32
    assert fro_rel_err(got_grads[0], ref_grads[0]) <= state_tol
    assert fro_rel_err(got_grads[1], ref_grads[1]) <= state_tol
    assert fro_rel_err(got_grads[2], ref_grads[2]) <= _FP32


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
                checks,
                name,
                lambda d=dtype, p=positions, b=blocks, h=hidden, q=num_queries: _residual(device, d, p, b, h, q),
            )
    # bf16 states, the MLP input's fp32 partial and the fp32 query: one query for a decoder input, four for a message.
    for blocks, num_queries in ((2, 1), (2, 4)):
        record_check(
            checks,
            f"mini_{_SEQ}x{blocks}x{_MINI_HIDDEN}_q{num_queries}",
            lambda b=blocks, q=num_queries: _residual(device, torch.bfloat16, _SEQ, b, _MINI_HIDDEN, q, torch.float32),
        )
    return {"checks": checks}


if __name__ == "__main__":
    run()
