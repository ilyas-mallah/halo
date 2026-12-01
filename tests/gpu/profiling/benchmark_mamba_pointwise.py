#!/usr/bin/env python
"""Where one Nemotron-H Mamba block's time goes at Lightning's width, op group by op group, forward and backward, and
the fused pointwise kernels against the ops they replace: ms per call (median and spread), on one GPU.

    python tests/gpu/profiling/benchmark_mamba_pointwise.py --tokens 1024 4096 16384
"""

import argparse
import statistics
from collections.abc import Callable, Sequence

import torch
import torch.nn.functional as F
from fla.ops.simple_gla import chunk_simple_gla
from transformers import NemotronHConfig
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.models.families.nemotron_h import apply_nemotron_h_patches
from tests.common.nemotron_h import nemotron_h_lightning_config

_SEED = 1234
_WARMUP = 4


def _spread(samples: list[float]) -> tuple[float, float]:
    """Median and half the inter-quartile range."""
    ordered = sorted(samples)
    quarter = len(ordered) // 4
    return statistics.median(ordered), (ordered[-1 - quarter] - ordered[quarter]) / 2


def _event_ms(run: Callable[[], object]) -> float:
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    run()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop)


def time_stage(
    function: Callable[..., object], leaves: Sequence[torch.Tensor], reps: int
) -> tuple[tuple[float, float], tuple[float, float]]:
    """(forward, backward) as (median, spread) in ms. ``leaves`` are the tensors the gradient is taken against."""
    leaves = [leaf for leaf in leaves if leaf.requires_grad]
    forward_ms, backward_ms = [], []
    for rep in range(_WARMUP + reps):
        holder: list[object] = []
        forward = _event_ms(lambda: holder.append(function()))
        outputs = holder[0]
        outputs = [outputs] if isinstance(outputs, torch.Tensor) else list(outputs)
        outputs = [out for out in outputs if out.requires_grad]
        cotangents = [torch.randn_like(out) for out in outputs]
        torch.cuda.synchronize()
        backward = _event_ms(lambda: torch.autograd.grad(outputs, leaves, cotangents, allow_unused=True))
        if rep >= _WARMUP:
            forward_ms.append(forward)
            backward_ms.append(backward)
    return _spread(forward_ms), _spread(backward_ms)


def build_block(device: torch.device) -> nemotron_modeling.NemotronHBlock:
    torch.manual_seed(_SEED)
    config = NemotronHConfig(**nemotron_h_lightning_config())
    config._attn_implementation = "sdpa"
    index = next(i for i, kind in enumerate(config.layers_block_type) if kind == "mamba")
    block = nemotron_modeling.NemotronHBlock(config, layer_idx=index)
    return block.to(device=device, dtype=torch.bfloat16).train()


def stage_table(block: nemotron_modeling.NemotronHBlock, tokens: int, device: torch.device):
    """(name, function, leaves) per op group of the block, each fed the tensors the block feeds it."""
    m = block.mixer
    heads, head_dim, state, groups = m.num_heads, m.head_dim, m.ssm_state_size, m.n_groups
    inner, conv_dim = m.intermediate_size, m.conv_dim
    bf = dict(device=device, dtype=torch.bfloat16)

    def leaf(*shape, dtype=torch.bfloat16, scale=1.0):
        return (torch.randn(*shape, device=device, dtype=dtype) * scale).requires_grad_(True)

    hidden = leaf(1, tokens, m.hidden_size)
    projected = leaf(1, tokens, inner + conv_dim + heads)
    xbc = leaf(1, tokens, conv_dim)
    x = leaf(1, tokens, heads, head_dim)
    b = leaf(1, tokens, groups, state)
    c = leaf(1, tokens, groups, state)
    dt_raw = leaf(1, tokens, heads, scale=0.5)
    gate = leaf(1, tokens, inner)
    scan_out32 = leaf(1, tokens, heads, head_dim, dtype=torch.float32)
    scan_out_bf = leaf(1, tokens, heads, head_dim)
    normed = leaf(1, tokens, inner)
    residual = leaf(1, tokens, m.hidden_size)
    A = -torch.exp(m.A_log.float())
    lo, hi = m.time_step_limit
    repeats = heads // groups

    def conv():
        out = nemotron_modeling.causal_conv1d_fn(
            projected[..., inner : inner + conv_dim].transpose(1, 2),
            m.conv1d.weight.squeeze(1),
            m.conv1d.bias,
            activation=m.activation,
        )
        out = out.transpose(1, 2)
        return torch.split(out, [inner, groups * state, groups * state], dim=-1)

    def scan_prep():
        dt = torch.clamp(F.softplus(dt_raw + m.dt_bias.to(dt_raw.dtype)), min=lo, max=hi).float()
        xf = x.float()
        q, k = (t.to(x.dtype).repeat_interleave(repeats, dim=2) for t in (c, b))
        v = (xf * dt[..., None]).to(x.dtype)
        g = A.float() * dt
        return q, k, v, g

    q0, k0, v0, g0 = (t.detach().requires_grad_(True) for t in scan_prep())

    def fla_scan():
        return chunk_simple_gla(q0, k0, v0, g=g0, scale=1.0, output_final_state=False, state_v_first=True)[0]

    def scan_post():
        return scan_out_bf.float() + m.D[..., None] * x.float()

    def gated_norm():
        return m.norm(scan_out32.reshape(1, tokens, -1), gate).to(torch.bfloat16)

    def whole_block():
        return block(hidden)

    return [
        ("block norm (RMSNorm fp32)", lambda: block.norm(hidden.to(block.norm.weight.dtype)), [hidden]),
        ("in_proj GEMM", lambda: m.in_proj(hidden), [hidden, m.in_proj.weight]),
        ("conv + silu + split", conv, [projected, m.conv1d.weight, m.conv1d.bias]),
        ("scan prep (dt, v, g, repeat B/C)", scan_prep, [dt_raw, x, b, c, m.dt_bias]),
        ("FLA scan kernel", fla_scan, [q0, k0, v0, g0]),
        ("scan epilogue (D skip, fp32)", scan_post, [scan_out_bf, x, m.D]),
        ("gated group RMSNorm", gated_norm, [scan_out32, gate, m.norm.weight]),
        ("out_proj GEMM", lambda: m.out_proj(normed), [normed, m.out_proj.weight]),
        ("residual add", lambda: residual + normed[..., : m.hidden_size], [residual, normed]),
        ("WHOLE BLOCK", whole_block, [hidden, *block.parameters()]),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, nargs="+", default=[1024, 4096, 16384])
    parser.add_argument("--reps", type=int, default=15)
    args = parser.parse_args()
    device = torch.device("cuda")
    apply_nemotron_h_patches()
    block = build_block(device)
    for tokens in args.tokens:
        print(f"\n== {tokens} tokens ==")
        rows = []
        for name, function, leaves in stage_table(block, tokens, device):
            forward, backward = time_stage(function, leaves, args.reps)
            rows.append((name, forward, backward))
        total = rows[-1]
        parts = rows[:-1]
        # Recompute under checkpointing: forward twice, backward once.
        checkpointed = lambda row: 2 * row[1][0] + row[2][0]  # noqa: E731
        parts_sum = sum(checkpointed(r) for r in parts)
        print(f"{'op group':38s} {'fwd ms':>14s} {'bwd ms':>14s} {'2fwd+bwd':>9s} {'share':>6s}")
        for name, fwd, bwd in rows:
            share = checkpointed((name, fwd, bwd)) / parts_sum * 100
            print(f"{name:38s} {fwd[0]:7.3f}+-{fwd[1]:5.3f} {bwd[0]:7.3f}+-{bwd[1]:5.3f} {checkpointed((name, fwd, bwd)):9.3f} {share:5.1f}%")
        print(f"sum of op groups 2fwd+bwd {parts_sum:.3f} ms, whole block {checkpointed(total):.3f} ms")


if __name__ == "__main__":
    main()
