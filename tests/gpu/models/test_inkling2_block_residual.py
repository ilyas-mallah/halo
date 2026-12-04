#!/usr/bin/env python
"""Inkling 2's block attention residual at Inkling-2-Small's width (4608), over the eight finished blocks of the final
residual, 8,192 tokens, one and three queries: the toolkit's forward and all three gradients, the query's over many
chunks of positions and feature tiles, match upstream's residual, which transformers 5.24 runs as the eager attention,
and the toolkit peaks no higher in its forward and backward."""

import time
from types import SimpleNamespace

import torch
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual

from halo.models.families.inkling2 import UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD, _block_attention_residual_forward
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

DEV = "cuda"
HIDDEN, BLOCKS, TOKENS = 4608, 8, 8192


def _scored(forward, module, block_states, partial, probe):
    """``(outputs, block, partial and query gradients, seconds, peak GiB above the inputs)`` of one forward and
    backward."""
    block_states.grad = partial.grad = module.query.grad = None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    outputs = torch.stack(forward(module, block_states, partial))
    (outputs * probe).sum().backward()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    peak = (torch.cuda.max_memory_allocated() - base) / 2**30
    gradients = (block_states.grad.float(), partial.grad.clone(), module.query.grad.clone())
    return outputs.detach(), gradients, seconds, peak


def check_matches_upstream_in_no_more_memory(num_queries: int) -> None:
    config = SimpleNamespace(hidden_size=HIDDEN, _attn_implementation="eager")
    module = Inkling2BlockAttentionResidual(config, num_queries=num_queries).to(DEV)
    generator = torch.Generator(device=DEV).manual_seed(num_queries)
    torch.nn.init.normal_(module.query, std=1.0, generator=generator)
    # The decoder hands the finished blocks in the run dtype and the partial block in fp32.
    block_states = torch.randn(
        1, TOKENS, BLOCKS, HIDDEN, device=DEV, dtype=torch.bfloat16, generator=generator
    ).requires_grad_()
    partial = torch.randn(1, TOKENS, HIDDEN, device=DEV, generator=generator).requires_grad_()
    probe = torch.randn(num_queries, 1, TOKENS, HIDDEN, device=DEV, generator=generator)
    runs = {}
    for name, forward in (
        ("upstream", UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD),
        ("toolkit", _block_attention_residual_forward),
    ):
        _scored(forward, module, block_states, partial, probe)
        runs[name] = _scored(forward, module, block_states, partial, probe)
    upstream, toolkit = runs["upstream"], runs["toolkit"]
    log(
        f"  {num_queries} queries, {TOKENS:,} tokens fwd+bwd: upstream {upstream[2] * 1e3:.1f} ms / {upstream[3]:.2f} "
        f"GiB peak, toolkit {toolkit[2] * 1e3:.1f} ms / {toolkit[3]:.2f} GiB peak"
    )
    torch.testing.assert_close(toolkit[0], upstream[0], rtol=1e-4, atol=1e-4)
    # The block states' gradient is bf16: the two fp32 sums round to neighbouring values.
    torch.testing.assert_close(toolkit[1][0], upstream[1][0], rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(toolkit[1][1], upstream[1][1], rtol=1e-4, atol=1e-4)
    # The query gradient sums 8,192 positions in chunks over 36 feature tiles; fp32 differs in summation order only.
    query_error = fro_rel_err(toolkit[1][2], upstream[1][2])
    assert query_error <= 1e-4, f"the query gradient differs from upstream's by {query_error:.2e}"
    assert toolkit[3] <= upstream[3], f"the toolkit residual peaks at {toolkit[3]:.2f} GiB, upstream {upstream[3]:.2f}"


@gpu_test_main(exact_world_size=1, prefix="inkling2_block_residual", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "one_query", lambda: check_matches_upstream_in_no_more_memory(1))
    record_check(checks, "three_queries", lambda: check_matches_upstream_in_no_more_memory(3))
    return {"checks": checks}


if __name__ == "__main__":
    run()
