#!/usr/bin/env python
"""Inkling 2's few-query block residual read (``halo/kernels/block_residual_read.py``) on one GPU: the forward and all
three gradients against the eager chain in fp64 at Inkling-2-Mini's width (2304) and at small and odd shapes, with fp32,
bf16 and the model's mixed states (bf16 blocks over an fp32 partial state), one to four queries and zero to eight
finished blocks; the query gradient bitwise the same on a second run; the fused read's peak memory against the eager
chain's; and the patched forwards of ``halo/models/families/inkling2.py`` with ``HALO_INKLING2_ONE_QUERY_READ`` on."""

import time
from types import SimpleNamespace

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual

from halo.kernels.block_residual_read import fused_block_residual_read
from halo.models.families import inkling2 as family
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

# Bound fp32 rounding in the forward and the query gradient against the fp64 reference.
_FP32 = 1e-6
# bf16: the block and partial gradients store back into bf16 leaves, so a reduction reorder moves a value past a
# rounding boundary in a few columns.
_BF16_GRAD = 2e-2
_HIDDEN = 2304
# A reference this small is zero up to fp64 rounding.
_ZERO_REFERENCE = 1e-12
_MEMORY_POINT = (4096, 8, _HIDDEN, 1)
# (positions, finished blocks, hidden, queries): the partial-only softmax, a lone block, odd widths over one and two
# tiles, the 16-slot tile, Mini's width with one query at the microbench's lengths and odd positions, three queries and
# the message read's four.
_SHAPES = (
    (7, 0, 64, 1),
    (7, 1, 64, 1),
    (5, 8, 130, 4),
    (6, 3, 33, 2),
    (1024, 4, _HIDDEN, 1),
    (4096, 4, _HIDDEN, 1),
    (4096, 8, _HIDDEN, 1),
    (4097, 5, _HIDDEN, 1),
    (4096, 8, _HIDDEN, 3),
    (4096, 4, _HIDDEN, 4),
)
# Every shape runs in fp32; the model's mixed states and bf16 run the ones that tell their rounding apart, each shape
# being one Triton compile per state type.
_STATES = (
    ("fp32", torch.float32, torch.float32, _SHAPES),
    ("mixed", torch.bfloat16, torch.float32, (_SHAPES[2], _SHAPES[5], _SHAPES[6], _SHAPES[7], _SHAPES[9])),
    ("bf16", torch.bfloat16, torch.bfloat16, (_SHAPES[1], _SHAPES[5])),
)


def _reference(block_states, partial, query):
    stacked = torch.cat([block_states.double(), partial.double().unsqueeze(-2)], dim=-2)
    hidden = stacked.shape[-1]
    normed = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + 1e-6)
    queries = query.double().view(-1, hidden)
    weights = (normed @ queries.T * hidden**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ normed


def _inputs(positions, blocks, hidden, queries, block_dtype, partial_dtype, device, seed=0):
    generator = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randn(positions, blocks, hidden, generator=generator, device=device).to(block_dtype),
        torch.randn(positions, hidden, generator=generator, device=device).to(partial_dtype),
        torch.randn(queries, hidden, generator=generator, device=device),
        torch.randn(positions, queries, hidden, generator=generator, device=device),
    )


def _leaves(tensors):
    return [tensor.detach().clone().requires_grad_(True) for tensor in tensors]


def _error(actual: torch.Tensor, reference: torch.Tensor) -> float:
    """Relative Frobenius error, or the largest absolute error where the reference is exactly zero: with no finished
    block the softmax runs over one slot, so the query's gradient is zero and a relative error is undefined."""
    if reference.double().norm().item() <= _ZERO_REFERENCE:
        return (actual.double() - reference.double()).abs().max().item()
    return fro_rel_err(actual, reference)


def _matches_fp64(device, block_dtype, partial_dtype, positions, blocks, hidden, queries) -> None:
    block_states, partial, query, grad = _inputs(
        positions, blocks, hidden, queries, block_dtype, partial_dtype, device
    )
    got_leaves = _leaves((block_states, partial, query))
    got = fused_block_residual_read(*got_leaves)
    got_grads = torch.autograd.grad(got, got_leaves, grad)
    ref_leaves = [tensor.double() for tensor in _leaves((block_states, partial, query))]
    reference = _reference(*ref_leaves)
    ref_grads = torch.autograd.grad(reference, ref_leaves, grad.double())
    state_tol = _BF16_GRAD if torch.bfloat16 in (block_dtype, partial_dtype) else _FP32
    partial_tol = _BF16_GRAD if partial_dtype == torch.bfloat16 else _FP32
    errors = {
        "forward": (_error(got, reference), _FP32),
        "partial gradient": (_error(got_grads[1], ref_grads[1]), partial_tol),
    }
    errors["query gradient"] = (_error(got_grads[2], ref_grads[2]), _FP32)
    if blocks:
        errors["block gradient"] = (_error(got_grads[0], ref_grads[0]), state_tol)
    failed = [f"{name} {error:.2e} over {bound:.0e}" for name, (error, bound) in errors.items() if error > bound]
    assert not failed, "; ".join(failed)


def _repeats_bitwise(device) -> None:
    block_states, partial, query, grad = _inputs(4096, 8, _HIDDEN, 1, torch.bfloat16, torch.float32, device, seed=3)
    runs = []
    for _ in range(2):
        leaves = _leaves((block_states, partial, query))
        runs.append(torch.autograd.grad(fused_block_residual_read(*leaves), leaves, grad))
    for name, first, second in zip(("block", "partial", "query"), *runs, strict=True):
        assert torch.equal(first, second), f"the {name} gradient changed between two runs"


def _eager_read(block_states, partial, query):
    stacked = torch.cat([block_states, partial.unsqueeze(-2)], dim=-2).float()
    stacked = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + 1e-6)
    queries = query.float().view(-1, stacked.shape[-1])
    weights = (stacked @ queries.T * stacked.shape[-1] ** -0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked


def _scored(read, leaves, grad):
    for leaf in leaves:
        leaf.grad = None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    out = read(*leaves)
    (out * grad).sum().backward()
    torch.cuda.synchronize()
    return time.perf_counter() - start, (torch.cuda.max_memory_allocated() - base) / 2**30


def _peaks_no_higher_than_eager(device) -> None:
    positions, blocks, hidden, queries = _MEMORY_POINT
    block_states, partial, query, grad = _inputs(
        positions, blocks, hidden, queries, torch.bfloat16, torch.float32, device
    )
    leaves = _leaves((block_states, partial, query))
    scored = {}
    for name, read in (("eager", _eager_read), ("fused", fused_block_residual_read)):
        _scored(read, leaves, grad)
        scored[name] = _scored(read, leaves, grad)
    log(
        f"  {positions} positions, {blocks + 1} slots, {queries} query fwd+bwd: eager {scored['eager'][0] * 1e3:.2f} ms / "
        f"{scored['eager'][1]:.2f} GiB peak, fused {scored['fused'][0] * 1e3:.2f} ms / {scored['fused'][1]:.2f} GiB peak"
    )
    assert scored["fused"][1] <= scored["eager"][1], "the fused read peaks higher than the eager chain"


def _patched_forwards_take_the_kernel(device) -> None:
    """With the switch on, the family's one-query block residual and Mini's four-query message read return the kernel's
    values: outputs and gradients against the fp64 chain."""
    config = SimpleNamespace(hidden_size=_HIDDEN, _attn_implementation="eager")
    module = Inkling2BlockAttentionResidual(config, num_queries=1).to(device)
    torch.nn.init.normal_(module.query, std=1.0)
    block_states, partial, _, grad = _inputs(1024, 4, _HIDDEN, 1, torch.bfloat16, torch.float32, device)
    leaves = _leaves((block_states, partial))
    (read,) = family._block_attention_residual_forward(module, *leaves)
    got_grads = torch.autograd.grad(read, [*leaves, module.query], grad[:, 0])
    ref_leaves = [tensor.detach().double().requires_grad_(True) for tensor in (block_states, partial, module.query)]
    reference = _reference(*ref_leaves)
    ref_grads = torch.autograd.grad(reference, ref_leaves, grad.double())
    assert fro_rel_err(read, reference[:, 0]) <= _FP32, "the block residual differs from the fp64 chain"
    assert fro_rel_err(got_grads[2], ref_grads[2].reshape(-1)) <= _FP32, "its query gradient differs"

    message = SimpleNamespace(
        query=torch.nn.Parameter(torch.randn(2, 4, _HIDDEN, device=device)),
        norm=inkling2_loop_modeling.Inkling2LoopUnweightedRMSNorm().to(device),
    )
    got = family._message_attention_residual_forward(message, block_states, partial, 1)
    expected = _reference(block_states, partial, message.query[1].detach())
    assert fro_rel_err(got, expected) <= _FP32, "the message read differs from the fp64 chain"


@gpu_test_main(exact_world_size=1, prefix="inkling2_block_residual_read_kernel", partial_state=False)
def run(ctx) -> dict:
    device = ctx.device
    checks: dict[str, bool] = {}
    for label, block_dtype, partial_dtype, shapes in _STATES:
        for positions, blocks, hidden, queries in shapes:
            name = f"{label}_{positions}x{blocks}x{hidden}_q{queries}"
            record_check(
                checks,
                name,
                lambda bd=block_dtype, pd=partial_dtype, p=positions, b=blocks, h=hidden, q=queries: _matches_fp64(
                    device, bd, pd, p, b, h, q
                ),
            )
    record_check(checks, "query_gradient_repeats_bitwise", lambda: _repeats_bitwise(device))
    record_check(checks, "peak_no_higher_than_eager", lambda: _peaks_no_higher_than_eager(device))
    original = family.one_query_read_enabled
    family.one_query_read_enabled = lambda: True
    try:
        record_check(checks, "patched_forwards_take_the_kernel", lambda: _patched_forwards_take_the_kernel(device))
    finally:
        family.one_query_read_enabled = original
    return {"checks": checks}


if __name__ == "__main__":
    run()
