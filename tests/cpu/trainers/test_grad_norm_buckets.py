#!/usr/bin/env python
"""The one grad-norm accumulation the mixin's EP/TP norm and the PP clip share: an fp32 sum, additive across ranks.
Empty buckets are exercised: the reduces that follow are structural, so a missing or ``None`` bucket hangs at scale."""

import os
import subprocess
import sys
import textwrap

import pytest
import torch
import torch.distributed as dist
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels.grad_norm import _TILE, _grad_norm_partials, fused_grad_norm_buckets
from halo.trainers.parallelism.grad_clipping import local_grad_norm_sq
from tests.common.gloo import run_gloo_ranks

WORLD_SIZE = 2

# Keyed as each call site keys them. Each EP/TP bucket reduces over its own group; the PP clip has one, the stage.
TOPOLOGY_BUCKETS = {
    "ep_tp": ("expert", "fsdp_full", "tp1d", "tp2d", "dp", "other"),
    "pp": ("stage",),
}


def _shards(rank: int, bucket: str, index: int) -> list[torch.Tensor]:
    """bf16 shards are what an own-dtype accumulation gets wrong; an empty bucket is a rank with no such parameter."""
    if bucket in ("tp2d", "fsdp_full"):
        return []
    g = torch.manual_seed(100 * index + rank)
    return [
        torch.randn(4, 5, generator=g),
        torch.randn(3, 3, generator=g, dtype=torch.bfloat16),
        torch.randn(2, 6, generator=g, dtype=torch.bfloat16).t(),
        torch.randn(7, generator=g) * 1e3,
    ]


def _bucketed_norm_sq(buckets: dict[str, list[torch.Tensor]]) -> dict[str, torch.Tensor]:
    return {name: local_grad_norm_sq(shards, device="cpu") for name, shards in buckets.items()}


def _reference_norm_sq(shards: list[torch.Tensor]) -> torch.Tensor:
    total = torch.zeros((), dtype=torch.float32)
    for shard in shards:
        total = total + shard.norm(dtype=torch.float32) ** 2
    return total


@pytest.mark.parametrize("topology", sorted(TOPOLOGY_BUCKETS))
def test_local_value_matches_the_per_tensor_reference(topology):
    buckets = {name: _shards(0, name, i) for i, name in enumerate(TOPOLOGY_BUCKETS[topology])}

    got = _bucketed_norm_sq(buckets)

    for name, shards in buckets.items():
        assert got[name].dtype is torch.float32 and got[name].shape == ()
        torch.testing.assert_close(got[name], _reference_norm_sq(shards), rtol=1e-6, atol=0)
    for empty in (name for name, shards in buckets.items() if not shards):
        assert got[empty].item() == 0.0


def _worker(rank: int, out: str) -> None:
    failures = []
    for topology, names in TOPOLOGY_BUCKETS.items():
        buckets = {name: _shards(rank, name, i) for i, name in enumerate(names)}
        norm_sq = _bucketed_norm_sq(buckets)
        for name in names:
            summed = norm_sq[name].clone()
            dist.all_reduce(summed, op=dist.ReduceOp.SUM)
            # The shards of both ranks form one tensor set, whose squared norm the clip threshold is judged against.
            union = [s for r in range(WORLD_SIZE) for s in _shards(r, name, names.index(name))]
            want = _reference_norm_sq(union)
            if not torch.allclose(summed, want, rtol=1e-6, atol=0):
                failures.append(f"{topology}/{name}: summed={summed.item()} want={want.item()}")
    result = "PASS" if not failures else "FAILURES: " + "; ".join(failures)
    if rank == 0:
        with open(out, "w") as fh:
            fh.write(result)


def test_buckets_are_additive_across_ranks(tmp_path):
    out = str(tmp_path / "result.txt")
    run_gloo_ranks(_worker, WORLD_SIZE, out)
    with open(out) as fh:
        assert fh.read() == "PASS"


def test_fused_norm_declines_cpu_layouts():
    assert (
        fused_grad_norm_buckets(
            {"fp32": [torch.ones(2)], "mixed": [torch.ones(2, dtype=torch.bfloat16)], "empty": []},
            device=torch.device("cpu"),
        )
        == {}
    )


def test_fused_norm_partials_across_buckets():
    code = """
        import torch
        from halo.kernels.grad_norm import _TILE, _grad_norm_partials, _norm_plan

        torch.manual_seed(7)
        bank = torch.randn(4 * _TILE)
        compact = torch.randn(2 * _TILE, dtype=torch.bfloat16)
        buckets = {
            "expert": [bank[_TILE : 2 * _TILE + 17], bank[:23]],
            "empty": [],
            "other": [bank[3 * _TILE :], bank[:0], bank[100:211], torch.ones(173)],
            "compact": [compact[_TILE:], compact[:9]],
        }
        divisors = {"compact": 8}
        bases, table, ranges = _norm_plan(buckets, divisors)
        count = table.shape[1]
        partials = torch.empty(ranges["compact"].stop)
        _grad_norm_partials[(partials.numel(),)](
            bases[torch.float32], bases[torch.bfloat16], table, partials, count,
            (count - 1).bit_length(), _TILE, True, False, True,
        )
        for name, span in ranges.items():
            scaled = [x.double() / divisors.get(name, 1) for x in buckets[name]]
            expected = sum((x.square().sum() for x in scaled), torch.tensor(0.0, dtype=torch.float64))
            actual = partials[span.start : span.stop].sum()
            torch.testing.assert_close(actual.double(), expected, rtol=2e-7, atol=0)
    """
    subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)], env={**os.environ, "TRITON_INTERPRET": "1"}, check=True
    )


@pytest.mark.parametrize("arch", [90, 103])
def test_mixed_norm_kernel_compiles_offline(arch):
    constants = {"LEVELS": 10, "BLOCK": _TILE, "MIXED": True, "BF16_ONLY": False, "SCALED": True}
    signature = {
        "fp32_base": "*fp32",
        "bf16_base": "*bf16",
        "table": "*i64",
        "partials": "*fp32",
        "num_shards": "i32",
        **dict.fromkeys(constants, "constexpr"),
    }
    source = ASTSource(fn=_grad_norm_partials, signature=signature, constexprs=constants)
    asm = triton.compile(source, target=GPUTarget("cuda", arch, 32), options={"num_warps": 8}).asm
    assert f'ttg.target = "cuda:{arch}"' in asm["ttgir"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
