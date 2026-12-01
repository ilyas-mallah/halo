#!/usr/bin/env python
"""``relu_squared`` and the Triton gateless expert FFN against float64, forward and every gradient, at Nemotron 3.5
Lightning's expert widths and at uneven ones, with empty experts and groups off every tile boundary."""

import torch
from transformers.activations import ACT2FN

from halo.kernels.gateless_expert_ffn import FfnTiles, GemmTile, gateless_expert_ffn
from halo.kernels.relu_squared import relu_squared
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

# Fits an SM86 card's shared memory; the H100 tiles run where the device has the room.
SMALL = GemmTile(64, 64, 32, 4, 2)
TILE_SETS = {
    "small": FfnTiles(SMALL, SMALL, SMALL, SMALL, SMALL),
    "hopper": FfnTiles(
        GemmTile(128, 256, 64, 8, 3),
        GemmTile(128, 256, 64, 8, 3),
        GemmTile(128, 256, 64, 8, 3),
        GemmTile(128, 256, 64, 8, 3),
        GemmTile(128, 128, 64, 8, 4),
    ),
}
# (K, M, rows per expert): Lightning's widths, then a contraction off every tile and a group of every edge case.
SHAPES = ((2688, 1856, (384, 401, 0, 350)), (256, 192, (5, 0, 130, 64, 1, 77)), (200, 96, (33, 17, 0, 0)))


def _rel(actual: torch.Tensor, reference: torch.Tensor) -> float:
    return ((actual.double() - reference).norm() / reference.norm().clamp(min=1e-30)).item()


def _loop_ffn(x, up, down, counts):
    outs, start = [], 0
    for e, count in enumerate(counts):
        outs.append(torch.relu(x[start : start + count] @ up[e]) ** 2 @ down[e])
        start += count
    return torch.cat(outs)


def _grads(fn, leaves, grad_out):
    leaves = [leaf.detach().clone().requires_grad_() for leaf in leaves]
    out = fn(*leaves)
    out.backward(grad_out.to(out.dtype))
    return [out.detach()] + [leaf.grad for leaf in leaves]


def test_relu_squared_matches_float64_and_saves_only_its_output():
    generator = torch.Generator(device="cuda").manual_seed(0)
    x = (torch.randn(3, 777, 1856, device="cuda", generator=generator) * 2).bfloat16()
    grad = torch.randn(x.shape, device="cuda", generator=generator).bfloat16()
    reference = _grads(lambda t: torch.relu(t) ** 2, [x.double()], grad.double())
    eager = _grads(ACT2FN["relu2"], [x], grad)
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
        fused = _grads(relu_squared, [x], grad)
    for name, got, base, ref in zip(("out", "grad"), fused, eager, reference):
        assert _rel(got, ref) <= 1.5 * _rel(base, ref) + 1e-4, f"{name}: fused {_rel(got, ref)} eager {_rel(base, ref)}"
    assert fused[0].dtype == torch.bfloat16
    assert len(saved) == 1 and saved[0].shape == x.shape, [t.shape for t in saved]


def test_ffn_matches_float64(tiles: FfnTiles, k: int, m: int, counts: tuple[int, ...]):
    generator = torch.Generator(device="cuda").manual_seed(k + m)
    experts, rows = len(counts), sum(counts)
    offs = torch.tensor(counts, device="cuda").cumsum(0).to(torch.int32)
    x = torch.randn(rows, k, device="cuda", generator=generator).bfloat16()
    up = (torch.randn(experts, k, m, device="cuda", generator=generator) / k**0.5).bfloat16()
    down = (torch.randn(experts, m, k, device="cuda", generator=generator) / m**0.5).bfloat16()
    grad = torch.randn(rows, k, device="cuda", generator=generator).bfloat16()
    reference = _grads(lambda *t: _loop_ffn(*t, counts), [x.double(), up.double(), down.double()], grad.double())
    eager = _grads(lambda *t: _loop_ffn(*t, counts), [x, up, down], grad)
    fused = _grads(lambda *t: gateless_expert_ffn(*t, offs, tiles), [x, up, down], grad)
    for name, got, base, ref in zip(("out", "grad_x", "grad_up", "grad_down"), fused, eager, reference):
        assert _rel(got, ref) <= 2 * _rel(base, ref) + 1e-3, f"{name}: fused {_rel(got, ref)} eager {_rel(base, ref)}"
    empty = [e for e, count in enumerate(counts) if count == 0]
    assert all(fused[2][e].abs().max() == 0 and fused[3][e].abs().max() == 0 for e in empty), "empty expert grads"


def _fits(tiles: FfnTiles) -> bool:
    """Whether every tile's pipelined operands fit this device's shared memory per block."""
    limit = torch.cuda.get_device_properties(0).shared_memory_per_block_optin
    return all((t.block_m + t.block_n) * t.block_k * 2 * t.stages <= limit for t in tiles)


@gpu_test_main()
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(
        checks,
        "relu_squared_matches_float64_and_saves_only_its_output",
        test_relu_squared_matches_float64_and_saves_only_its_output,
    )
    for tile_name, tiles in TILE_SETS.items():
        if not _fits(tiles):
            log(f"ffn tiles {tile_name} not run: over this device's shared memory")
            continue
        for k, m, counts in SHAPES:
            record_check(
                checks,
                f"ffn_matches_float64[{tile_name}-{k}x{m}-{len(counts)}]",
                lambda tiles=tiles, k=k, m=m, counts=counts: test_ffn_matches_float64(tiles, k, m, counts),
            )
    return {"checks": checks}


if __name__ == "__main__":
    run()
