#!/usr/bin/env python
"""One ``ep8`` rank's Nemotron 3.5 Lightning expert compute, forward and backward on one GPU.

The routed block (sort, permute, ``up``, ``relu2``, ``down``, weighted unpermute) over 16 local experts at top 6, so a
rank of ``T`` tokens computes the ``6T`` rows it would receive, the shared expert over the ``T`` tokens, each GEMM of
the FFN on torch's kernel and on ours, and the whole ``EPNemotronHMoELayer`` at ``ep_size`` 1 over 16 experts. Each
variant prints one ``E13 {json}`` line: time, peak memory, the bytes autograd saves, and its error against fp32.
"""

import argparse
import json
import statistics
from contextlib import nullcontext

import torch
import torch.nn.functional as F
import triton
from torch import nn
from transformers import NemotronHConfig
from transformers.activations import ACT2FN
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHMoE

from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.kernels.expert_gemm import expert_gemm
from halo.kernels.gateless_expert_ffn import HOPPER_TILES, FfnTiles, GemmTile, gateless_expert_ffn, grouped_gemm
from halo.kernels.moe_permute import MoEGatherPermute, MoEWeightedUnpermute
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.kernels.relu_squared import FusedReLUSquared
from halo.kernels.relu_squared import _launch as relu_squared_launch
from tests.common.nemotron_h import nemotron_h_lightning_config
from tests.common.parallelism import single_process_ep_config

HIDDEN, WIDTH, SHARED_WIDTH, EXPERTS, TOP_K = 2688, 1856, 3712, 16, 6
TOKENS = (1024, 2048, 4096, 8192, 16384, 32768, 49152)
SECTIONS = ("shared", "routed", "layer")
LAYER_ROUNDS = 5
fused_relu2 = FusedReLUSquared()
# Tiles of the two fused GEMMs (rows, columns, contraction, warps, stages, descriptor loads), within an H100's shared
# memory. The pointer tiles are the fastest four of the first H100 sweep (competition/notes/e13/h100-run1.jsonl).
GEMM_TILES = (
    GemmTile(128, 256, 64, 8, 3),
    GemmTile(256, 128, 64, 8, 3),
    GemmTile(128, 128, 64, 8, 4),
    GemmTile(128, 128, 128, 8, 3),
    GemmTile(128, 256, 64, 8, 3, tma=True),
    GemmTile(128, 256, 64, 8, 4, tma=True),
    GemmTile(256, 128, 64, 8, 3, tma=True),
    GemmTile(128, 128, 64, 8, 4, tma=True),
    GemmTile(128, 128, 64, 4, 5, tma=True),
    GemmTile(128, 256, 32, 8, 5, tma=True),
)


def time_ms(fn, warmup: int = 3, iters: int = 15) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples)


def peak_extra_mib(fn) -> float:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / 2**20


def saved_mib(fwd, exclude: list[torch.Tensor]) -> float:
    """Bytes of the distinct storages the forward saves for its backward, inputs and weights left out."""
    skip = {t.untyped_storage().data_ptr() for t in exclude}
    seen: dict[int, int] = {}

    def pack(t):
        storage = t.untyped_storage()
        if storage.data_ptr() not in skip:
            seen[storage.data_ptr()] = storage.nbytes()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = fwd()
    del out
    return sum(seen.values()) / 2**20


def rel_err(actual: torch.Tensor, reference: torch.Tensor) -> float:
    return ((actual.float() - reference.float()).norm() / reference.float().norm()).item()


def emit(**fields) -> None:
    print("E13 " + json.dumps(fields), flush=True)


def routing(tokens: int, skew: bool, generator: torch.Generator):
    """Top 6 of 16 local experts per token; ``skew`` draws them from Zipf-like popularities instead of uniformly."""
    logits = torch.randn(tokens, EXPERTS, device="cuda", generator=generator)
    if skew:
        logits = logits + 2.0 * torch.log(1.0 / torch.arange(1, EXPERTS + 1, device="cuda"))
    probs, idx = torch.topk(torch.softmax(logits, -1), TOP_K, dim=-1)
    return idx, (2.5 * probs / probs.sum(-1, keepdim=True)).requires_grad_()


def sort_tokens(x, idx, w):
    """``_sort_tokens_for_grouped_mm`` at ``ep_size`` 1: sorted rows, group ends, row sources, weights, ``inv_map``."""
    token_idx, weights, _, offs, inv_map = sort_routing_by_expert(idx, w, EXPERTS, None)
    return MoEGatherPermute.apply(x, token_idx, inv_map), offs, token_idx, weights, inv_map


def routed_block(ffn):
    """``_compute_experts_grouped`` at ``ep_size`` 1 around ``ffn(tokens, offs)``."""

    def run(x, idx, w):
        tokens, offs, token_idx, weights, inv_map = sort_tokens(x, idx, w)
        y = ffn(tokens, offs)
        return MoEWeightedUnpermute.apply(y.contiguous(), weights.to(y.dtype), token_idx, inv_map)

    return run


def grouped_ffn(act, up, down):
    def ffn(tokens, offs):
        u = expert_gemm(tokens, up, offs=offs)
        with torch.amp.autocast("cuda", enabled=False):
            h = act(u)
        return expert_gemm(h, down, offs=offs)

    return ffn


def reference_block(x, idx, w, up, down):
    """fp32, one expert at a time."""
    out = torch.zeros(x.shape, device=x.device, dtype=torch.float32)
    for e in range(EXPERTS):
        token, slot = torch.where(idx == e)
        h = torch.relu(x[token].float() @ up[e].float()) ** 2
        out.index_add_(0, token, (h @ down[e].float()) * w[token, slot].float().unsqueeze(-1))
    return out


@torch.no_grad()
def bench_gemms(tokens: int, x, idx, w, up, down) -> dict:
    """The two fused GEMMs on our kernel per tile against torch's GEMM plus the fused ``relu2`` pass; returns the best
    tile of each."""
    sorted_tokens, offs, *_ = sort_tokens(x, idx, w)
    h = fused_relu2(F.grouped_mm(sorted_tokens, up, offs=offs))
    grad_y = torch.randn_like(sorted_tokens)

    def torch_dgrad():
        grad_h = F.grouped_mm(grad_y, down.transpose(-2, -1), offs=offs)
        grad_u = torch.empty_like(grad_h)
        relu_squared_launch(h, grad_h, grad_u, backward=True)
        return grad_u

    flops = 2 * sorted_tokens.shape[0] * HIDDEN * WIDTH
    cases = {
        "up": (
            lambda: fused_relu2(F.grouped_mm(sorted_tokens, up, offs=offs)),
            lambda t: grouped_gemm(sorted_tokens, up, offs, t, epilogue=1),
        ),
        "down_dgrad": (torch_dgrad, lambda t: grouped_gemm(grad_y, down.transpose(1, 2), offs, t, epilogue=2, aux=h)),
    }
    best = {}
    for name, (torch_fn, ours) in cases.items():
        torch_ms = time_ms(torch_fn)
        emit(kind="gemm", tokens=tokens, gemm=name, impl="torch", ms=torch_ms, tflops=flops / torch_ms / 1e9)
        reference = torch_fn().float()
        timed = []
        for tile in GEMM_TILES:
            try:
                ms = time_ms(lambda tile=tile: ours(tile))
                err = rel_err(ours(tile), reference)
            except Exception as error:  # a tile over the device's shared memory refuses to launch
                emit(kind="gemm", tokens=tokens, gemm=name, impl="triton", tile=list(tile), error=str(error)[:300])
                continue
            timed.append((ms, tile))
            fields = {"ms": ms, "tflops": flops / ms / 1e9, "rel_err_vs_torch": err}
            emit(kind="gemm", tokens=tokens, gemm=name, impl="triton", tile=list(tile), **fields)
        best[name] = min(timed)[1]
    return best


def bench_routed(tokens: int, skew: bool, generator) -> None:
    x = torch.randn(tokens, HIDDEN, device="cuda", dtype=torch.bfloat16, generator=generator).requires_grad_()
    idx, w = routing(tokens, skew, generator)
    up = (torch.randn(EXPERTS, HIDDEN, WIDTH, device="cuda", generator=generator) / HIDDEN**0.5).bfloat16()
    down = (torch.randn(EXPERTS, WIDTH, HIDDEN, device="cuda", generator=generator) / WIDTH**0.5).bfloat16()
    up.requires_grad_()
    down.requires_grad_()
    grad = torch.randn(tokens, HIDDEN, device="cuda", dtype=torch.bfloat16, generator=generator)
    label = f"{tokens}{'skew' if skew else ''}"
    best = bench_gemms(tokens, x, idx, w, up, down)
    emit(kind="tiles", tokens=label, tiles={k: list(v) for k, v in best.items()})
    best_tiles = FfnTiles(best["up"], best["down_dgrad"])

    variants = {
        "base": (routed_block(grouped_ffn(ACT2FN["relu2"], up, down)), [up, down]),
        "relu2_fused": (routed_block(grouped_ffn(fused_relu2, up, down)), [up, down]),
        "triton_ffn": (routed_block(lambda t, o: gateless_expert_ffn(t, up, down, o, HOPPER_TILES)), [up, down]),
        "triton_ffn_best": (routed_block(lambda t, o: gateless_expert_ffn(t, up, down, o, best_tiles)), [up, down]),
    }
    reference = None
    if tokens <= 8192:
        leaves = [t.detach().clone().requires_grad_() for t in (x, w, up, down)]
        reference_out = reference_block(leaves[0], idx, leaves[1], leaves[2], leaves[3])
        reference_out.backward(grad.float())
        reference = [reference_out.detach()] + [t.grad for t in (leaves[0], leaves[2], leaves[3])]
    for name, (block, weights) in variants.items():
        params = [x, w, *weights]

        def fwd(block=block):
            return block(x, idx, w)

        def fwd_bwd(fwd=fwd, params=params):
            for p in params:
                p.grad = None
            fwd().backward(grad)

        with torch.no_grad():
            fwd_ms = time_ms(fwd)
        fields = {
            "fwd_ms": fwd_ms,
            "fwd_bwd_ms": time_ms(fwd_bwd),
            "peak_extra_mib": peak_extra_mib(fwd_bwd),
            "saved_mib": saved_mib(fwd, [x, w, up, down]),
        }
        if reference is not None:
            fwd_bwd()
            got = [fwd().detach(), x.grad, weights[0].grad, weights[1].grad]
            fields["rel_err_fp32"] = [rel_err(a, b) for a, b in zip(got, reference, strict=True)]
        emit(kind="routed", tokens=label, variant=name, **fields)


def bench_shared(tokens: int, generator) -> None:
    x = torch.randn(tokens, HIDDEN, device="cuda", dtype=torch.bfloat16, generator=generator).requires_grad_()
    grad = torch.randn(tokens, HIDDEN, device="cuda", dtype=torch.bfloat16, generator=generator)
    up = torch.nn.Linear(HIDDEN, SHARED_WIDTH, bias=False, device="cuda", dtype=torch.bfloat16)
    down = torch.nn.Linear(SHARED_WIDTH, HIDDEN, bias=False, device="cuda", dtype=torch.bfloat16)
    for autocast in (False, True):
        for name, act in (("base", ACT2FN["relu2"]), ("relu2_fused", fused_relu2)):
            context = torch.autocast("cuda", dtype=torch.bfloat16) if autocast else nullcontext()

            def fwd(act=act, context=context):
                with context:
                    return down(act(up(x)))

            def fwd_bwd(fwd=fwd):
                for p in (x, up.weight, down.weight):
                    p.grad = None
                fwd().backward(grad)

            with torch.no_grad():
                fwd_ms = time_ms(fwd)
            emit(
                kind="shared",
                tokens=tokens,
                variant=name,
                autocast=autocast,
                fwd_ms=fwd_ms,
                fwd_bwd_ms=time_ms(fwd_bwd),
                peak_extra_mib=peak_extra_mib(fwd_bwd),
                saved_mib=saved_mib(fwd, [x, up.weight, down.weight]),
            )


def build_layer() -> EPNemotronHMoELayer:
    """Lightning's MoE layer with 16 experts, all local: the GEMM shapes of one ``ep8`` rank, with no dispatch."""
    torch.manual_seed(0)
    block = NemotronHMoE(
        NemotronHConfig(**{**nemotron_h_lightning_config(), "n_routed_experts": EXPERTS}), layer_idx=1
    )
    for parameter in block.parameters():
        nn.init.normal_(parameter, std=0.02)
    layer = EPNemotronHMoELayer(block.to(torch.bfloat16), single_process_ep_config(EXPERTS, use_grouped_gemm=True))
    return layer.cuda()


def bench_layer(tokens: int, generator) -> None:
    """``before`` puts transformers' ``relu2`` back on the routed and the shared expert, ``after`` keeps the fused
    ``relu2`` around torch's GEMMs, ``after_ffn`` takes the Triton FFN at every size. ``ckpt_ms`` is the row's
    reentrant-checkpoint pattern, a no-grad forward then a forward and backward."""
    layer = build_layer()
    shared = getattr(layer, layer._shared_expert_attr)
    fused = (layer.act_fn, shared.act_fn)
    assert all(isinstance(act, FusedReLUSquared) for act in fused), [type(act) for act in fused]
    x = torch.randn(1, tokens, HIDDEN, device="cuda", dtype=torch.bfloat16, generator=generator).requires_grad_()
    grad = torch.randn(1, tokens, HIDDEN, device="cuda", dtype=torch.bfloat16, generator=generator)
    params = list(layer.parameters())
    variants = {
        "before": (ACT2FN["relu2"], ACT2FN["relu2"], False),
        "after": (*fused, False),
        "after_ffn": (*fused, True),
    }

    def configure(name):
        routed_act, shared_act, ffn = variants[name]
        layer.act_fn, shared.act_fn = routed_act, shared_act
        layer.FUSED_FFN_MIN_ROWS = 0 if ffn else 1 << 62

    def fwd():
        with torch.no_grad():
            layer(x)

    def fwd_bwd():
        for p in (x, *params):
            p.grad = None
        layer(x).backward(grad)

    def ckpt():
        fwd()
        fwd_bwd()

    # Interleaved rounds, so clock and allocator drift reach every variant alike; the medians are reported.
    rounds = {name: {"fwd_ms": [], "fwd_bwd_ms": [], "ckpt_ms": []} for name in variants}
    for _ in range(LAYER_ROUNDS):
        for name, timings in rounds.items():
            configure(name)
            for key, fn in (("fwd_ms", fwd), ("fwd_bwd_ms", fwd_bwd), ("ckpt_ms", ckpt)):
                timings[key].append(time_ms(fn))
    outputs = {}
    for name, timings in rounds.items():
        configure(name)
        fields = {key: statistics.median(values) for key, values in timings.items()}
        fields["ckpt_rounds_ms"] = timings["ckpt_ms"]
        fields["peak_extra_mib"] = peak_extra_mib(fwd_bwd)
        fields["saved_mib"] = saved_mib(lambda: layer(x), [x, *params])
        fwd_bwd()
        outputs[name] = [layer(x).detach(), x.grad.clone(), layer.up_proj.grad.clone(), layer.down_proj.grad.clone()]
        fields["rel_diff_vs_before"] = [rel_err(a, b) for a, b in zip(outputs[name], outputs["before"], strict=True)]
        emit(kind="layer", tokens=tokens, variant=name, **fields)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, nargs="+", default=list(TOKENS))
    parser.add_argument("--sections", nargs="+", choices=SECTIONS, default=list(SECTIONS))
    args = parser.parse_args()
    emit(kind="meta", device=torch.cuda.get_device_name(), torch=torch.__version__, triton=triton.__version__)
    generator = torch.Generator(device="cuda").manual_seed(0)
    for tokens in args.tokens:
        if "shared" in args.sections:
            bench_shared(tokens, generator)
        if "routed" in args.sections:
            bench_routed(tokens, False, generator)
            if tokens == 8192:
                bench_routed(tokens, True, generator)
        if "layer" in args.sections:
            bench_layer(tokens, generator)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
