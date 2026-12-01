#!/usr/bin/env python
"""Time Lightning MoE operators with a synthetic one-rank DeepEP receive and no grouped GEMM."""

import argparse
import importlib.util
import json
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from halo.kernels import moe_permute, moe_route_sort
from halo.kernels.nemotron_gate_weights import nemotron_gate_weights
from halo.kernels.relu_squared import FusedReLUSquared

CONFIG = Path(__file__).resolve().parents[2] / "common/nemotron_h_lightning_config.json"


def samples(fn):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True, external=True)
    end = torch.cuda.Event(enable_timing=True, external=True)
    graph = torch.cuda.CUDAGraph()
    iterations = 4
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        start.record()
        for _ in range(iterations):
            fn()
        end.record()
    times = []
    for _ in range(17):
        graph.replay()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000 / iterations)
    times.sort()
    return [round(x, 2) for x in (statistics.median(times), times[1], times[-2])]


def measure(forward, inputs, output_index=None, grad_row_stride=None):
    output = forward()
    if output_index is not None:
        output = output[output_index]
    fwd = samples(forward)
    if not output.requires_grad:
        return {"forward_us": fwd}
    if grad_row_stride is None:
        dy = torch.randn_like(output)
    else:
        dy = torch.randn((output.shape[0], grad_row_stride), device=output.device, dtype=output.dtype)
        dy = dy[:, : output.shape[1]]
    return {
        "forward_us": fwd,
        "backward_us": samples(lambda: torch.autograd.grad(output, inputs, dy, retain_graph=True)),
    }


def profile(tokens, cfg, candidates, route_sort, permute):
    hidden = cfg["hidden_size"]
    expert_width = cfg["moe_intermediate_size"]
    shared_width = cfg["moe_shared_expert_intermediate_size"]
    expert_count = cfg["n_routed_experts"]
    top_k = cfg["num_experts_per_tok"]
    local_experts = expert_count // 8
    wire_hidden = (hidden + 255) // 256 * 256
    generator = torch.Generator().manual_seed(7)
    global_routes = torch.rand(8 * tokens, expert_count, generator=generator).topk(top_k, sorted=False).indices
    belongs = global_routes < local_experts
    host_ids = global_routes.masked_fill(~belongs, -1)[belongs.any(dim=1)].contiguous()
    counts = tuple(torch.bincount(host_ids[host_ids >= 0], minlength=local_experts).tolist())
    ids = host_ids.cuda()

    def tensor(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, device="cuda", dtype=dtype, requires_grad=True)

    x = tensor(tokens, hidden)
    gate = tensor(expert_count, hidden)
    logits = F.linear(x.float(), gate.float()).detach().mul_(0.025).requires_grad_()
    bias = torch.randn(expert_count, device="cuda") * 0.02
    scores = logits.sigmoid().detach().requires_grad_()
    selected = (scores.detach() + bias).topk(top_k, sorted=False).indices
    w = tensor(*ids.shape, dtype=torch.float32)
    recv = tensor(ids.shape[0], wire_hidden)[:, :hidden].detach().requires_grad_()
    token_ids, weights, _, _, inverse = route_sort.sort_routing_by_expert(ids, w, local_experts, counts)
    expert_out = tensor(sum(counts), hidden)
    expert_up = tensor(sum(counts), expert_width)
    shared_up_weight, shared_down_weight = tensor(shared_width, hidden), tensor(hidden, shared_width)
    shared_up = tensor(tokens, shared_width)
    shared_out, routed_out = tensor(tokens, hidden), tensor(tokens, hidden)

    def top_weights():
        weights = scores.gather(1, selected)
        return weights / (weights.sum(-1, keepdim=True) + 1e-20) * cfg["routed_scaling_factor"]

    def shared_activation(activation):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return activation(shared_up)

    def local_sort(module):
        return measure(lambda: module.sort_routing_by_expert(ids, w, local_experts, counts), (w,), 1)

    def token_permute(module):
        return measure(lambda: module.MoEGatherPermute.apply(recv, token_ids, inverse), (recv,))

    def weighted_unpermute(module):
        return measure(
            lambda: module.MoEWeightedUnpermute.apply(expert_out, weights.to(expert_out.dtype), token_ids, inverse),
            (expert_out, weights),
            grad_row_stride=wire_hidden,
        )

    result = {
        "tokens": tokens,
        "receive_rows": ids.shape[0],
        "valid_slots": sum(counts),
        "ops": {
            "router projection and casts": measure(lambda: F.linear(x.float(), gate.float()), (x, gate)),
            "router sigmoid": measure(logits.sigmoid, (logits,)),
            "router bias and top-k": measure(lambda: (scores.detach() + bias).topk(top_k, sorted=False).values, ()),
            "router gather and normalize": measure(top_weights, (scores,)),
            "receive local sort": local_sort(route_sort),
            "token permute": token_permute(permute),
            "routed relu squared": measure(lambda: F.relu(expert_up).square(), (expert_up,)),
            "weighted unpermute and cast": weighted_unpermute(permute),
            "shared up projection": measure(lambda: F.linear(x, shared_up_weight), (x, shared_up_weight)),
            "shared relu squared": measure(lambda: shared_activation(lambda x: F.relu(x).square()), (shared_up,)),
            "shared down projection": measure(
                lambda: F.linear(shared_up, shared_down_weight), (shared_up, shared_down_weight)
            ),
            "shared plus routed": measure(lambda: shared_out + routed_out, (shared_out, routed_out)),
        },
    }
    if candidates:
        relu2 = FusedReLUSquared()

        def eager_gate():
            scores = logits.sigmoid()
            indices = (scores.detach() + bias).topk(top_k, sorted=False).indices
            picked = scores.gather(1, indices)
            return picked / (picked.sum(-1, keepdim=True) + 1e-20) * cfg["routed_scaling_factor"]

        def fused_gate():
            scores = logits.detach().sigmoid()
            indices = (scores + bias).topk(top_k, sorted=False).indices.contiguous()
            return nemotron_gate_weights(logits, scores, indices, cfg["routed_scaling_factor"], 1e-20, True)

        result["candidates"] = {
            "receive local sort": local_sort(moe_route_sort),
            "token permute": token_permute(moe_permute),
            "weighted unpermute and cast": weighted_unpermute(moe_permute),
            "routed relu squared": measure(lambda: relu2(expert_up), (expert_up,)),
            "shared relu squared": measure(lambda: shared_activation(relu2), (shared_up,)),
            "eager gate": measure(eager_gate, (logits,)),
            "fused gate": measure(fused_gate, (logits,)),
        }
    return result


def load_baseline(root, name):
    spec = importlib.util.spec_from_file_location(f"e9_baseline_{name}", root / "halo/kernels" / f"{name}.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load the baseline {name} under {root}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokens", type=int, nargs="*", default=[1024, 4096, 16384])
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--baseline-root", type=Path, help="Baseline checkout for route sort and permute")
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text())
    torch.manual_seed(7)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_per_process_memory_fraction(0.65)
    route_sort = load_baseline(args.baseline_root, "moe_route_sort") if args.baseline_root else moe_route_sort
    permute = load_baseline(args.baseline_root, "moe_permute") if args.baseline_root else moe_permute
    print(
        json.dumps({"device": torch.cuda.get_device_name(), "torch": torch.__version__, "timer": "cuda_graph"}),
        flush=True,
    )
    stream = torch.cuda.Stream()
    for tokens in args.tokens:
        with torch.cuda.stream(stream):
            row = profile(tokens, config, not args.baseline_only, route_sort, permute)
        print(json.dumps(row), flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
