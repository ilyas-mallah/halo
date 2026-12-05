#!/usr/bin/env python
"""A rank of the 8 EP ranks receives zero or one token at a 1 to 3 token input. Its expert compute, folded bias or not,
returns the right shape and dtype with finite values, and the placement fit stays a permutation on zero loads."""

import pytest
import torch

from halo.distributed.expert_parallel.placement import place_greedily
from tests.common.ep_reference import dispatched_receive_counts
from tests.common.grouped_gemm_layers import gemm_layer

ENV = "HALO_EP_FOLD_EXPERT_BIAS"


def _receive(layer, rows: int):
    """``rows`` tokens each routed to local experts ``0..top_k-1`` alone, so the other local experts hold no row."""
    top_k, hidden = layer.top_k, layer.hidden_dim
    experts = torch.arange(top_k).repeat(rows, 1)
    tokens = torch.randn(rows, hidden).to(torch.bfloat16).requires_grad_()
    weights = torch.full((rows, top_k), 1.0 / top_k, requires_grad=True)
    return tokens, experts, weights, dispatched_receive_counts(layer, experts)


@pytest.mark.parametrize("fold", ("0", "1"))
@pytest.mark.parametrize("layout", ("ep1", "ep2"))
@pytest.mark.parametrize("rows", (0, 1, 3))
def test_the_expert_compute_of_a_short_receive_is_finite_in_shape_and_dtype(monkeypatch, fold, layout, rows):
    monkeypatch.setenv(ENV, fold)
    layer = gemm_layer("gpt_oss", layout, "defaults")
    tokens, experts, weights, counts = _receive(layer, rows)
    out = layer._compute_experts(tokens, experts, weights, torch.bfloat16, recv_counts=counts)
    assert (out.shape, out.dtype) == ((rows, layer.hidden_dim), torch.bfloat16)
    assert torch.isfinite(out).all()
    if out.requires_grad:
        out.float().square().sum().backward()
    if rows:
        assert tokens.grad is not None and torch.isfinite(tokens.grad).all()


@pytest.mark.parametrize("num_experts, ep_size", ((32, 8), (4, 2)))
def test_the_placement_fit_on_zero_loads_is_a_permutation(num_experts, ep_size):
    """``finalize_expert_placement`` skips an all-zero histogram; the fit itself must not break on one either."""
    assert sorted(place_greedily([0.0] * num_experts, ep_size)) == list(range(num_experts))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
