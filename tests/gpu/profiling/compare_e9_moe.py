#!/usr/bin/env python
"""Old against new MoE route sort, permute, unpermute, gate weights and ReLU squared, parity and CUDA Graph time.

The old kernels are the files of the base commit, read through git, so one checkout holds both. One synthetic EP8
receive per token count gives 16 local experts and six slots per token across 128 experts, no grouped GEMM.
"""

import argparse
import importlib.util
import json
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
import triton

from halo.kernels import moe_permute, moe_route_sort
from halo.kernels.nemotron_gate_weights import nemotron_gate_weights
from halo.kernels.relu_squared import FusedReLUSquared, _relu_squared_kernel

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "tests/common/nemotron_h_lightning_config.json"
BASE_COMMIT = "2ffbfc15"


def load_old(ref):
    """The base commit's moe_permute and moe_route_sort; the old sort binds the old permute's inv_map builder."""
    tmp = Path(tempfile.mkdtemp(prefix="e9-old-"))
    modules = {}
    for name in ("moe_permute", "moe_route_sort"):
        source = subprocess.run(
            ["git", "-c", "safe.directory=*", "show", f"{ref}:halo/kernels/{name}.py"],
            cwd=ROOT,
            check=True,
            capture_output=True,
        ).stdout
        path = tmp / f"old_{name}.py"
        path.write_bytes(source)
        spec = importlib.util.spec_from_file_location(f"old_{name}", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        saved = sys.modules.get("halo.kernels.moe_permute")
        if name == "moe_route_sort":
            sys.modules["halo.kernels.moe_permute"] = modules["moe_permute"]
        try:
            spec.loader.exec_module(module)
        finally:
            if saved is not None:
                sys.modules["halo.kernels.moe_permute"] = saved
        modules[name] = module
    return modules["moe_route_sort"], modules["moe_permute"]


def graph_time(fn, iterations=4, replays=17):
    """Median, second smallest and second largest microseconds of one call, from CUDA Graph replays."""
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True, external=True)
    end = torch.cuda.Event(enable_timing=True, external=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        start.record()
        for _ in range(iterations):
            fn()
        end.record()
    times = []
    for _ in range(replays):
        graph.replay()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000 / iterations)
    times.sort()
    return [round(statistics.median(times), 2), round(times[1], 2), round(times[-2], 2)]


def timed(forward, inputs, dy_stride=None, output_index=None):
    output = forward()
    if output_index is not None:
        output = output[output_index]
    row = {"fwd": graph_time(forward)}
    if output.requires_grad:
        if dy_stride is None:
            dy = torch.randn_like(output)
        else:
            dy = torch.randn((output.shape[0], dy_stride), device=output.device, dtype=output.dtype)[
                :, : output.shape[1]
            ]
        row["bwd"] = graph_time(lambda: torch.autograd.grad(output, inputs, dy, retain_graph=True))
    return row


def diff(a, b):
    """0 for bit equal tensors, else the largest absolute difference, inf for a shape or NaN mismatch."""
    if a.shape != b.shape:
        return float("inf")
    if torch.equal(a, b):
        return 0.0
    a, b = a.double(), b.double()
    if torch.isnan(a).ne(torch.isnan(b)).any():
        return float("inf")
    return (a - b).abs().nan_to_num().max().item()


def case(tokens, cfg, old_sort, old_perm):
    hidden = cfg["hidden_size"]
    width = cfg["moe_intermediate_size"]
    shared_width = cfg["moe_shared_expert_intermediate_size"]
    experts = cfg["n_routed_experts"]
    top_k = cfg["num_experts_per_tok"]
    scale = cfg["routed_scaling_factor"]
    local = experts // 8
    wire = (hidden + 255) // 256 * 256
    gen = torch.Generator(device="cuda").manual_seed(7)
    routes = torch.rand(8 * tokens, experts, device="cuda", generator=gen).topk(top_k, sorted=False).indices
    belongs = routes < local
    ids = routes.masked_fill(~belongs, -1)[belongs.any(dim=1)].contiguous()
    counts = tuple(torch.bincount(ids[ids >= 0], minlength=local).tolist())
    del routes, belongs
    n_valid = sum(counts)

    def rand(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, device="cuda", dtype=dtype, requires_grad=True)

    w = rand(*ids.shape, dtype=torch.float32)
    recv = rand(ids.shape[0], wire)[:, :hidden].detach().requires_grad_()
    out = {"tokens": tokens, "receive_rows": ids.shape[0], "valid_slots": n_valid, "parity": {}, "time": {}}
    parity, time = out["parity"], out["time"]

    # Sort: five integer or exact outputs, three ways, then the weight gradient.
    old = old_sort.sort_routing_by_expert(ids, w, local, counts)
    new = moe_route_sort.sort_routing_by_expert(ids, w, local, counts)
    ref = moe_route_sort._argsort_routing(ids, w, local, counts)
    names = ("token_idx", "weights", "expert_ids", "offsets", "inv_map")
    for i, name in enumerate(names):
        parity[f"sort.{name} new vs old"] = diff(new[i], old[i])
        parity[f"sort.{name} new vs torch argsort"] = diff(new[i], ref[i])
    g = torch.randn_like(new[1])
    parity["sort.weight grad new vs old"] = diff(*(torch.autograd.grad(r[1], w, g)[0] for r in (new, old)))
    token_old, inv_old = old[0], old[4]
    token_new, weights_new, inv_new = new[0], new[1], new[4]

    time["sort old"] = timed(lambda: old_sort.sort_routing_by_expert(ids, w, local, counts), (w,), output_index=1)
    time["sort new"] = timed(
        lambda: moe_route_sort.sort_routing_by_expert(ids, w, local, counts), (w,), output_index=1
    )

    # Permute: forward exact, gradient of the receive.
    po, pn = (
        old_perm.MoEGatherPermute.apply(recv, token_old, inv_old),
        moe_permute.MoEGatherPermute.apply(recv, token_new, inv_new),
    )
    gp = torch.randn_like(po)
    parity["permute.out new vs old"] = diff(pn, po)
    parity["permute.grad new vs old"] = diff(*(torch.autograd.grad(r, recv, gp)[0] for r in (pn, po)))
    time["permute old"] = timed(lambda: old_perm.MoEGatherPermute.apply(recv, token_old, inv_old), (recv,))
    time["permute new"] = timed(lambda: moe_permute.MoEGatherPermute.apply(recv, token_new, inv_new), (recv,))

    # Unpermute: output and both gradients, against the old kernel and a float32 reference.
    expert_out = rand(n_valid, hidden)
    wts = weights_new.detach().to(torch.bfloat16).requires_grad_()
    uo = old_perm.MoEWeightedUnpermute.apply(expert_out, wts, token_old, inv_old)
    un = moe_permute.MoEWeightedUnpermute.apply(expert_out, wts, token_new, inv_new)
    ref_out = torch.zeros(ids.shape[0], hidden, device="cuda", dtype=torch.float32).index_add_(
        0, token_new, expert_out.float() * wts.float().unsqueeze(-1)
    )
    gu = torch.randn((uo.shape[0], wire), device="cuda", dtype=uo.dtype)[:, :hidden]
    parity["unpermute.out new vs old"] = diff(un, uo)
    parity["unpermute.out new vs fp32 reference"] = diff(un.float(), ref_out.to(un.dtype).float())
    for label, a, b in zip(
        ("expert grad", "weight grad"),
        torch.autograd.grad(un, (expert_out, wts), gu),
        torch.autograd.grad(uo, (expert_out, wts), gu),
        strict=True,
    ):
        parity[f"unpermute.{label} new vs old"] = diff(a, b)
    del ref_out, uo, un
    time["unpermute old"] = timed(
        lambda: old_perm.MoEWeightedUnpermute.apply(expert_out, wts, token_old, inv_old), (expert_out, wts), wire
    )
    time["unpermute new"] = timed(
        lambda: moe_permute.MoEWeightedUnpermute.apply(expert_out, wts, token_new, inv_new), (expert_out, wts), wire
    )

    # The layer slice around the expert GEMMs: sort, permute, identity expert, weighted unpermute.
    def layer_slice(sort_mod, perm_mod):
        def run():
            tok, wgt, _, _, inv = sort_mod.sort_routing_by_expert(ids, w, local, counts)
            permuted = perm_mod.MoEGatherPermute.apply(recv, tok, inv)
            return perm_mod.MoEWeightedUnpermute.apply(permuted, wgt.to(torch.bfloat16), tok, inv)

        return run

    so, sn = layer_slice(old_sort, old_perm), layer_slice(moe_route_sort, moe_permute)
    gs = torch.randn((ids.shape[0], wire), device="cuda", dtype=torch.bfloat16)[:, :hidden]
    ro, rn = torch.autograd.grad(so(), (recv, w), gs), torch.autograd.grad(sn(), (recv, w), gs)
    parity["slice.out new vs old"] = diff(sn(), so())
    parity["slice.recv grad new vs old"] = diff(rn[0], ro[0])
    parity["slice.weight grad new vs old"] = diff(rn[1], ro[1])
    time["slice old"] = timed(so, (recv, w), wire)
    time["slice new"] = timed(sn, (recv, w), wire)
    del po, pn

    # Gate weights: sigmoid, bias, top-k, then gather, normalize, scale. Tolerance, not exact.
    x = torch.randn(tokens, hidden, device="cuda")
    gate = torch.randn(experts, hidden, device="cuda")
    logits = F.linear(x, gate).mul_(0.025).requires_grad_()
    bias = torch.randn(experts, device="cuda") * 0.02

    def eager_gate():
        scores = logits.sigmoid()
        idx = (scores.detach() + bias).topk(top_k, sorted=False).indices
        picked = scores.gather(1, idx)
        return picked / (picked.sum(-1, keepdim=True) + 1e-20) * scale

    def fused_gate():
        scores = logits.detach().sigmoid()
        idx = (scores + bias).topk(top_k, sorted=False).indices.contiguous()
        return nemotron_gate_weights(logits, scores, idx, scale, 1e-20, True)

    ge, gf = eager_gate(), fused_gate()
    gg = torch.randn_like(ge)
    parity["gate.weights new vs eager"] = diff(gf, ge)
    parity["gate.logit grad new vs eager"] = diff(*(torch.autograd.grad(r, logits, gg)[0] for r in (gf, ge)))
    time["gate eager"] = timed(eager_gate, (logits,))
    time["gate fused"] = timed(fused_gate, (logits,))

    # ReLU squared (overlaps E13): the routed expert activation and the shared one under autocast.
    relu2 = FusedReLUSquared()
    up = rand(n_valid, width)
    shared_up = rand(tokens, shared_width)

    def shared(act):
        def run():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return act(shared_up)

        return run

    eager_act = lambda t: F.relu(t).square()  # noqa: E731
    for label, fn_e, fn_f, inp in (
        ("routed relu2", lambda: eager_act(up), lambda: relu2(up), up),
        ("shared relu2", shared(eager_act), shared(relu2), shared_up),
    ):
        ye, yf = fn_e(), fn_f()
        gr = torch.randn_like(ye)
        parity[f"{label} out new vs eager"] = diff(yf, ye)
        parity[f"{label} grad new vs eager"] = diff(*(torch.autograd.grad(r, inp, gr)[0] for r in (yf, ye)))
        time[f"{label} eager"] = timed(fn_e, (inp,))
        time[f"{label} fused"] = timed(fn_f, (inp,))
    out["sweep"] = relu2_sweep(up, eager_act(up))
    return out


def relu2_sweep(up, expected):
    """Device time of the routed ReLU squared kernel per tile and warp count, against a plain HBM copy."""
    n = up.numel()
    dst = torch.empty_like(up)
    dy = torch.randn_like(up)
    slope = up.detach().float() * 2.0
    expected_dx = torch.where(up.detach() <= 0, 0.0, slope * dy.float()).to(up.dtype)
    sweep = {"copy_us": graph_time(lambda: dst.copy_(up))[0], "bytes": 2 * up.numel() * up.element_size()}
    for block in (1024, 2048, 4096, 8192):
        for warps in (4, 8):
            grid = (triton.cdiv(n, block),)
            kernel = _relu_squared_kernel[grid]

            def forward(kernel=kernel, block=block, warps=warps):
                kernel(up, up, dst, n, BACKWARD=False, CAST_SQUARE=False, BLOCK=block, num_warps=warps)

            def backward(kernel=kernel, block=block, warps=warps):
                kernel(up, dy, dst, n, BACKWARD=True, CAST_SQUARE=False, BLOCK=block, num_warps=warps)

            forward()
            exact_fwd = diff(dst, expected)
            backward()
            sweep[f"{block}x{warps}"] = {
                "fwd_us": graph_time(forward)[0],
                "bwd_us": graph_time(backward)[0],
                "fwd_diff": exact_fwd,
                "bwd_diff": diff(dst, expected_dx),
            }
    return sweep


# A float result may differ in the last bit or two; integer routing and exact kernels must be bit equal.
EXACT = ("sort.", "permute.", "relu2")
FLOAT_TOLERANCE = {"unpermute.": 0.0, "gate.": 5e-6, "slice.": 0.0}


def verdict(name, value):
    if any(key in name for key in EXACT):
        return value == 0.0
    for key, tol in FLOAT_TOLERANCE.items():
        if name.startswith(key):
            return value <= tol if "fp32 reference" not in name else value <= 0.0625
    return value == 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokens", type=int, nargs="*", default=[1024, 2048, 4096, 8192, 16384, 32768])
    parser.add_argument("--base", default=BASE_COMMIT)
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text())
    torch.manual_seed(7)
    torch.set_float32_matmul_precision("highest")
    old_sort, old_perm = load_old(args.base)
    print(
        json.dumps({"device": torch.cuda.get_device_name(), "torch": torch.__version__, "base": args.base}), flush=True
    )
    failed = []
    stream = torch.cuda.Stream()
    for tokens in args.tokens:
        with torch.cuda.stream(stream):
            row = case(tokens, cfg, old_sort, old_perm)
        for name, value in row["parity"].items():
            if not verdict(name, value):
                failed.append((tokens, name, value))
        print("E9ROW " + json.dumps(row), flush=True)
        torch.cuda.empty_cache()
    for tokens, name, value in failed:
        print(f"PARITY FAIL tokens={tokens} {name} diff={value}", flush=True)
    print("PARITY " + ("FAIL" if failed else "OK"), flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
