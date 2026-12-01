#!/usr/bin/env python
"""Where one Nemotron-H Mamba block's time goes at Lightning's width, op group by op group, forward and backward, and
the fused pointwise kernels against the ops they replace: ms per call (median and spread), on one GPU.

    python tests/gpu/profiling/benchmark_mamba_pointwise.py --tokens 1024 4096 16384
"""

import argparse
import contextlib
import statistics
from collections.abc import Callable, Sequence

import torch
import torch.nn.functional as F
from fla.ops.simple_gla import chunk_simple_gla
from transformers import NemotronHConfig
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.kernels.mamba2_conv import causal_conv1d_silu
from halo.kernels.mamba2_fla_inputs import fla_scan_inputs
from halo.kernels.mamba2_gated_norm import gated_group_rms_norm
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from tests.common.nemotron_eager_mixer import eager_mixer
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


def _kernels(run: Callable[[], object]) -> tuple[int, float]:
    """Kernel launches and their summed device time (ms) of one call, from the profiler."""
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        run()
        torch.cuda.synchronize()
    events = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    return len(events), sum(e.device_time for e in events) / 1e3


def time_stage(function: Callable[..., object], leaves: Sequence[torch.Tensor], reps: int, calls: int) -> dict:
    """Forward and backward of ``function``: ms per call back to back (median and spread of ``reps`` batches of
    ``calls``), and kernels and device ms of one call. ``leaves`` are the tensors the gradient is taken against."""
    leaves = [leaf for leaf in leaves if leaf.requires_grad]

    def outputs_of(result):
        outs = [result] if isinstance(result, torch.Tensor) else list(result)
        return [out for out in outs if out.requires_grad]

    outputs = outputs_of(function())
    cotangents = [torch.randn_like(out) for out in outputs]

    def forward():
        function()

    def backward():
        torch.autograd.grad(outputs, leaves, cotangents, retain_graph=True, allow_unused=True)

    result = {}
    for phase, run in (("fwd", forward), ("bwd", backward)):
        for _ in range(_WARMUP):
            run()
        batches = [_event_ms(lambda: [run() for _ in range(calls)]) / calls for _ in range(reps)]
        result[phase] = _spread(batches)
        result[f"{phase}_kernels"] = _kernels(run)
    return result


def build_block(device: torch.device) -> nemotron_modeling.NemotronHBlock:
    torch.manual_seed(_SEED)
    config = NemotronHConfig(**nemotron_h_lightning_config())
    config._attn_implementation = "sdpa"
    index = next(i for i, kind in enumerate(config.layers_block_type) if kind == "linear_attention")
    block = nemotron_modeling.NemotronHBlock(config, layer_idx=index)
    return block.to(device=device, dtype=torch.bfloat16).train()


def stage_table(block: nemotron_modeling.NemotronHBlock, tokens: int, device: torch.device):
    """``(name, variant, builder)`` per op group of the block; a builder allocates the group's inputs and returns
    ``(function, leaves)``, so one group's tensors are freed before the next is built."""
    m = block.mixer
    heads, head_dim, state, groups = m.num_heads, m.head_dim, m.ssm_state_size, m.n_groups
    inner, conv_dim = m.intermediate_size, m.conv_dim
    lo, hi = m.time_step_limit
    repeats = heads // groups
    group_size = inner // groups

    def leaf(*shape, dtype=torch.bfloat16, scale=1.0):
        return (torch.randn(*shape, device=device, dtype=dtype) * scale).requires_grad_(True)

    def block_norm():
        hidden = leaf(1, tokens, m.hidden_size)
        return lambda: block.norm(hidden.to(block.norm.weight.dtype)), [hidden]

    def in_proj():
        hidden = leaf(1, tokens, m.hidden_size)
        return lambda: m.in_proj(hidden), [hidden, m.in_proj.weight]

    def conv():
        projected = leaf(1, tokens, inner + conv_dim + heads)

        def run():
            out = nemotron_modeling.causal_conv1d_fn(
                projected[..., inner : inner + conv_dim].transpose(1, 2),
                m.conv1d.weight.squeeze(1),
                m.conv1d.bias,
                activation=m.activation,
            )
            return torch.split(out.transpose(1, 2), [inner, groups * state, groups * state], dim=-1)

        return run, [projected, m.conv1d.weight, m.conv1d.bias]

    def conv_fused():
        projected = leaf(1, tokens, inner + conv_dim + heads)

        def run():
            out = causal_conv1d_silu(
                projected[..., inner : inner + conv_dim], m.conv1d.weight.squeeze(1), m.conv1d.bias
            )
            return torch.split(out, [inner, groups * state, groups * state], dim=-1)

        return run, [projected, m.conv1d.weight, m.conv1d.bias]

    def prep_inputs():
        return (
            leaf(1, tokens, heads, head_dim),
            leaf(1, tokens, heads, scale=0.5),
            leaf(1, tokens, groups, state),
            leaf(1, tokens, groups, state),
        )

    def scan_prep_unfused():
        x, dt_raw, b, c = prep_inputs()
        A = -torch.exp(m.A_log.float())

        def run():
            dt = torch.clamp(F.softplus(dt_raw + m.dt_bias.to(dt_raw.dtype)), min=lo, max=hi).float()
            q, k = (t.to(x.dtype).repeat_interleave(repeats, dim=2) for t in (c, b))
            return q, k, (x.float() * dt[..., None]).to(x.dtype), A.float() * dt

        return run, [dt_raw, x, b, c, m.dt_bias]

    def scan_prep_fused():
        x, dt_raw, b, c = prep_inputs()
        A = -torch.exp(m.A_log.float())
        return lambda: fla_scan_inputs(x, dt_raw, A, m.dt_bias, b, c, True, (lo, hi)), [dt_raw, x, b, c, m.dt_bias]

    def fla_scan():
        q, k, v = (leaf(1, tokens, heads, width) for width in (state, state, head_dim))
        g = (-torch.rand(1, tokens, heads, device=device) * 0.1).requires_grad_(True)
        return lambda: chunk_simple_gla(q, k, v, g=g, scale=1.0, output_final_state=False, state_v_first=True)[0], [
            q,
            k,
            v,
            g,
        ]

    def epilogue_unfused():
        scan_out, x = leaf(1, tokens, heads, head_dim), leaf(1, tokens, heads, head_dim)
        return lambda: scan_out.float() + m.D[..., None] * x.float(), [scan_out, x, m.D]

    def gated_norm_unfused():
        scan_out32, gate = leaf(1, tokens, heads, head_dim, dtype=torch.float32), leaf(1, tokens, inner)
        return lambda: m.norm(scan_out32.reshape(1, tokens, -1), gate).to(torch.bfloat16), [
            scan_out32,
            gate,
            m.norm.weight,
        ]

    def epilogue_fused():
        scan_out, x = leaf(1, tokens, heads, head_dim), leaf(1, tokens, heads, head_dim)
        gate = leaf(1, tokens, inner)
        return lambda: gated_group_rms_norm(
            scan_out,
            gate,
            m.norm.weight,
            m.norm.variance_epsilon,
            group_size,
            torch.bfloat16,
            skip_input=x,
            skip_scale=m.D,
            head_dim=head_dim,
        ), [scan_out, x, gate, m.D, m.norm.weight]

    def out_proj():
        normed = leaf(1, tokens, inner)
        return lambda: m.out_proj(normed), [normed, m.out_proj.weight]

    def residual_add():
        residual, out = leaf(1, tokens, m.hidden_size), leaf(1, tokens, m.hidden_size)
        return lambda: residual + out, [residual, out]

    def whole_block(fused):
        def build():
            hidden = leaf(1, tokens, m.hidden_size)

            def run():
                with contextlib.nullcontext() if fused else eager_mixer():
                    return block(hidden)

            return run, [hidden, *block.parameters()]

        return build

    return [
        ("block norm (RMSNorm fp32)", "unfused", block_norm),
        ("in_proj GEMM", "unfused", in_proj),
        ("conv + silu + split", "unfused", conv),
        ("conv + silu + split", "fused", conv_fused),
        ("scan prep (dt, v, g, repeat B/C)", "unfused", scan_prep_unfused),
        ("scan prep (dt, v, g, repeat B/C)", "fused", scan_prep_fused),
        ("FLA scan kernel", "unfused", fla_scan),
        ("D skip add (fp32)", "unfused", epilogue_unfused),
        ("gated group RMSNorm", "unfused", gated_norm_unfused),
        ("D skip + gated group RMSNorm", "fused", epilogue_fused),
        ("out_proj GEMM", "unfused", out_proj),
        ("residual add", "unfused", residual_add),
        ("WHOLE BLOCK", "unfused", whole_block(False)),
        ("WHOLE BLOCK", "fused", whole_block(True)),
    ]


def _fmt(pair: tuple[float, float]) -> str:
    return f"{pair[0]:7.3f}+-{pair[1]:5.3f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, nargs="+", default=[1024, 4096, 16384])
    parser.add_argument("--reps", type=int, default=9)
    parser.add_argument("--calls", type=int, default=5)
    args = parser.parse_args()
    device = torch.device("cuda")
    apply_nemotron_h_patches()
    block = build_block(device)
    free, total = torch.cuda.mem_get_info()
    print(f"{torch.cuda.get_device_name()}: {free / 2**30:.1f} of {total / 2**30:.1f} GiB free")
    for tokens in args.tokens:
        print(f"\n== {tokens} tokens ==")
        results = {}
        for name, variant, builder in stage_table(block, tokens, device):
            function, leaves = builder()
            results[name, variant] = time_stage(function, leaves, args.reps, args.calls)
            del function, leaves
            torch.cuda.empty_cache()
        unfused = {key: r for key, r in results.items() if key[1] == "unfused" and key[0] != "WHOLE BLOCK"}

        def step(r):
            return 2 * r["fwd"][0] + r["bwd"][0]

        total = sum(step(r) for r in unfused.values())
        print(
            f"{'op group':34s} {'variant':8s} {'fwd ms':>14s} {'bwd ms':>14s} {'kernels f/b':>11s} {'dev f/b ms':>12s} {'2f+b ms':>8s} {'share':>6s}"
        )
        for (name, variant), r in results.items():
            share = f"{step(r) / total * 100:5.1f}%" if (name, variant) in unfused else ""
            print(
                f"{name:34s} {variant:8s} {_fmt(r['fwd'])} {_fmt(r['bwd'])} {r['fwd_kernels'][0]:5d}/{r['bwd_kernels'][0]:<5d} "
                f"{r['fwd_kernels'][1]:5.2f}/{r['bwd_kernels'][1]:<6.2f} {step(r):8.3f} {share:>6s}"
            )
        print(f"sum of the unfused op groups, 2 fwd + bwd: {total:.3f} ms")


if __name__ == "__main__":
    main()
