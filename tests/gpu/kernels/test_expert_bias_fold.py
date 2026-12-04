#!/usr/bin/env python
"""``HALO_EP_FOLD_EXPERT_BIAS`` on the device: the folded GLU and weighted unpermute against the eager
``out + bias[eids]`` they replace, bit for bit in bf16, and GptOss's expert compute stepping bit for bit either way."""

import os

import torch

from halo.kernels import fused_glu, moe_permute
from halo.kernels.fused_glu import GluCombine
from halo.kernels.moe_permute import MoEExpertBiasGather, MoEWeightedUnpermute, build_inv_map
from tests.common.grouped_gemm_layers import gemm_layer, routed_receive
from tests.common.harness import gpu_test_main, record_check

ENV = "HALO_EP_FOLD_EXPERT_BIAS"
EXPERTS, TOP_K = 4, 4
# gpt-oss-20b's width, and one off every block size.
WIDTHS = (2880, 1100)
GPTOSS = GluCombine.gptoss(1.702, 7.0)


def _draw(*shape: int, generator: torch.Generator, scale: float = 3.0) -> torch.Tensor:
    return (torch.randn(*shape, generator=generator, device="cuda") * scale).to(torch.bfloat16)


def _equal(stock: dict, folded: dict) -> None:
    for name, value in stock.items():
        assert torch.equal(value, folded[name]), name


def _glu(gate, up, gate_bias, up_bias, eids, grad, fold: bool) -> dict:
    leaves = [t.clone().requires_grad_(True) for t in (gate, up, gate_bias, up_bias)]
    if fold:
        out = GPTOSS.with_expert_bias(*leaves, eids)
    else:
        out = GPTOSS(*(leaves[i] + MoEExpertBiasGather.apply(leaves[i + 2], eids) for i in (0, 1)))
    out.backward(grad)
    return {"out": out, **{f"grad{i}": leaf.grad for i, leaf in enumerate(leaves)}}


def test_the_folded_glu_matches_the_eager_sum(width: int) -> None:
    generator = torch.Generator(device="cuda").manual_seed(width)
    rows = 4099
    gate, up, grad = (_draw(rows, width, generator=generator) for _ in range(3))
    gate_bias, up_bias = (_draw(EXPERTS, width, generator=generator) for _ in range(2))
    eids = torch.randint(0, EXPERTS, (rows,), generator=generator, device="cuda")
    _equal(*(_glu(gate, up, gate_bias, up_bias, eids, grad, fold) for fold in (False, True)))


def _unpermute(expert_out, weights, bias, eids, token_idx, inv_map, grad, fold: bool) -> dict:
    leaves = [t.clone().requires_grad_(True) for t in (expert_out, weights, bias)]
    if fold:
        out = MoEWeightedUnpermute.apply(leaves[0], leaves[1], token_idx, inv_map, leaves[2], eids)
    else:
        biased = leaves[0] + MoEExpertBiasGather.apply(leaves[2], eids)
        out = MoEWeightedUnpermute.apply(biased, leaves[1], token_idx, inv_map)
    out.backward(grad)
    return {"out": out, **{f"grad{i}": leaf.grad for i, leaf in enumerate(leaves)}}


def test_the_folded_unpermute_matches_the_eager_sum(width: int) -> None:
    generator = torch.Generator(device="cuda").manual_seed(width + 1)
    tokens = 1031
    slots = torch.arange(tokens, device="cuda").repeat_interleave(TOP_K)
    token_idx = slots[torch.randperm(slots.numel(), generator=generator, device="cuda")[: tokens * 3]]
    inv_map = build_inv_map(token_idx, tokens, TOP_K)
    rows = token_idx.numel()
    expert_out, bias = _draw(rows, width, generator=generator), _draw(EXPERTS, width, generator=generator)
    weights = torch.rand(rows, generator=generator, device="cuda").to(torch.bfloat16)
    eids = torch.randint(0, EXPERTS, (rows,), generator=generator, device="cuda")
    grad = _draw(tokens, width, generator=generator, scale=1.0)
    _equal(*(_unpermute(expert_out, weights, bias, eids, token_idx, inv_map, grad, fold) for fold in (False, True)))


def _layer_step(fold: bool) -> dict:
    os.environ[ENV] = "1" if fold else "0"
    try:
        layer = gemm_layer("gpt_oss", "ep2", "defaults", device="cuda")
    finally:
        del os.environ[ENV]
    layer._warm_expert_kernels(torch.device("cuda"), torch.bfloat16, layer.hidden_dim, layer.top_k)
    tokens, experts, weights, counts = routed_receive(layer, 192)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = layer._compute_experts(tokens, experts, weights, torch.bfloat16, recv_counts=counts)
    out.float().square().sum().backward()
    return {"out": out, **{name: p.grad for name, p in layer.named_parameters() if p.grad is not None}}


def test_the_expert_compute_steps_bit_for_bit_folded() -> None:
    stock, folded = _layer_step(False), _layer_step(True)
    assert stock.keys() == folded.keys()
    _equal(stock, folded)


def test_one_folded_compile_serves_every_row_count() -> None:
    """Warmed at one count, no later count may build a binary between a dispatch and its combine."""
    kernels = (
        fused_glu._glu_fwd_kernel,
        fused_glu._glu_bwd_kernel,
        moe_permute._gather_reduce_kernel,
        moe_permute._weighted_unpermute_bwd_kernel,
    )
    generator = torch.Generator(device="cuda").manual_seed(7)
    bias = _draw(EXPERTS, 2880, generator=generator)

    def run(tokens: int) -> None:
        rows = tokens * TOP_K
        token_idx = torch.arange(tokens, device="cuda").repeat_interleave(TOP_K)
        eids = torch.randint(0, EXPERTS, (rows,), generator=generator, device="cuda")
        gate, up = (_draw(rows, 2880, generator=generator).requires_grad_(True) for _ in range(2))
        weights = torch.rand(rows, device="cuda").to(torch.bfloat16).requires_grad_(True)
        gated = GPTOSS.with_expert_bias(gate, up, bias, bias, eids)
        out = MoEWeightedUnpermute.apply(
            gated, weights, token_idx, build_inv_map(token_idx, tokens, TOP_K), bias, eids
        )
        out.float().sum().backward()

    for kernel in kernels:
        kernel.device_caches.clear()
    run(16)
    warm = [len(kernel.device_caches[torch.cuda.current_device()][0]) for kernel in kernels]
    for tokens in (1, 17, 48, 1025):
        run(tokens)
    assert [len(kernel.device_caches[torch.cuda.current_device()][0]) for kernel in kernels] == warm


@gpu_test_main(exact_world_size=1, prefix="expert_bias_fold", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for width in WIDTHS:
        record_check(
            checks,
            f"folded_glu_matches_the_eager_sum[{width}]",
            lambda: test_the_folded_glu_matches_the_eager_sum(width),
        )
        record_check(
            checks,
            f"folded_unpermute_matches_the_eager_sum[{width}]",
            lambda: test_the_folded_unpermute_matches_the_eager_sum(width),
        )
    record_check(checks, "expert_compute_steps_bit_for_bit_folded", test_the_expert_compute_steps_bit_for_bit_folded)
    record_check(checks, "one_folded_compile_serves_every_row_count", test_one_folded_compile_serves_every_row_count)
    return {"checks": checks}


if __name__ == "__main__":
    run()
