#!/usr/bin/env python
"""Time Lightning MoE operators with a synthetic one-rank DeepEP receive and no grouped GEMM."""

import argparse
import json
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

from halo.kernels.moe_permute import MoEGatherPermute, MoEWeightedUnpermute
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.kernels.nemotron_gate_weights import nemotron_gate_weights
from halo.kernels.relu_squared import FusedReLUSquared

CONFIG = Path(__file__).resolve().parents[2] / "common/nemotron_h_lightning_config.json"


def samples(fn):
    for _ in range(5):
        fn()
    pairs = []
    for _ in range(17):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        pairs.append((start, end))
    pairs[-1][1].synchronize()
    times = sorted(start.elapsed_time(end) * 1000 for start, end in pairs)
    return [round(x, 2) for x in (statistics.median(times), times[1], times[-2])]


def measure(forward, inputs, output_index=None):
    output = forward()
    if output_index is not None:
        output = output[output_index]
    fwd = samples(forward)
    if not output.requires_grad:
        return {"forward_us": fwd}
    dy = torch.randn_like(output)
    return {
        "forward_us": fwd,
        "backward_us": samples(lambda: torch.autograd.grad(output, inputs, dy, retain_graph=True)),
    }


def profile(tokens, cfg, candidates):
    hidden = cfg["hidden_size"]
    expert_width = cfg["moe_intermediate_size"]
    shared_width = cfg["moe_shared_expert_intermediate_size"]
    expert_count = cfg["n_routed_experts"]
    top_k = cfg["num_experts_per_tok"]
    local_experts = expert_count // 8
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
    recv = tensor(ids.shape[0], hidden)
    token_ids, weights, _, _, inverse = sort_routing_by_expert(ids, w, local_experts, counts)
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

    result = {
        "tokens": tokens,
        "receive_rows": ids.shape[0],
        "valid_slots": sum(counts),
        "ops": {
            "router projection and casts": measure(lambda: F.linear(x.float(), gate.float()), (x, gate)),
            "router sigmoid": measure(logits.sigmoid, (logits,)),
            "router bias and top-k": measure(lambda: (scores.detach() + bias).topk(top_k, sorted=False).values, ()),
            "router gather and normalize": measure(top_weights, (scores,)),
            "receive local sort": measure(lambda: sort_routing_by_expert(ids, w, local_experts, counts), (w,), 1),
            "token permute": measure(lambda: MoEGatherPermute.apply(recv, token_ids, inverse), (recv,)),
            "routed relu squared": measure(lambda: F.relu(expert_up).square(), (expert_up,)),
            "weighted unpermute and cast": measure(
                lambda: MoEWeightedUnpermute.apply(expert_out, weights.to(expert_out.dtype), token_ids, inverse),
                (expert_out, weights),
            ),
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
            "routed relu squared": measure(lambda: relu2(expert_up), (expert_up,)),
            "shared relu squared": measure(lambda: shared_activation(relu2), (shared_up,)),
            "eager gate": measure(eager_gate, (logits,)),
            "fused gate": measure(fused_gate, (logits,)),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokens", type=int, nargs="+", default=[1024, 4096, 16384])
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text())
    torch.manual_seed(7)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_per_process_memory_fraction(0.65)
    print(json.dumps({"device": torch.cuda.get_device_name(), "torch": torch.__version__}), flush=True)
    for tokens in args.tokens:
        print(json.dumps(profile(tokens, config, not args.baseline_only)), flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
