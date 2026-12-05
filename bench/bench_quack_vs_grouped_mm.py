#!/usr/bin/env python3
# ruff: noqa: T201, PLC0415, B023, B007
"""One GPU microbenchmark: quack varlen grouped GEMM against the head's F.grouped_mm expert path.

Compares, for one gpt-oss-20b expert layer on one EP8 rank (4 local experts, hidden 2880, intermediate 2880):
  (a) current: F.grouped_mm (halo.kernels.grouped_mm) for gate, up, down, per expert bias through MoEExpertBiasGather,
      the Triton GluCombine.gptoss GLU, backward by autograd (the two backward GEMMs per projection);
  (b) quack 0.6.4 (Apache-2.0, https://github.com/Dao-AILab/quack, installed in the image, nothing reimplemented):
      varlen_m gemm with the interleaved [gate|up] weight, a forward gated epilogue with the gpt-oss clamp (limit 7.0,
      alpha 1.702, expert bias in the epilogue), quack's own dswiglu_oai_moe_mod backward epilogue (activation
      recomputed, router score and fc1 bias gradients), varlen_k weight gradients.
  (c) hybrid_fwdepi_plaingemm_bwd: the production path of halo.kernels.quack_expert (HALO_EP_QUACK_GEMM=hybrid): the
      forward gate+up epilogue GEMM, plain quack varlen GEMMs for the down projection and the whole backward around the
      head's Triton GLU backward and one hot bias gradient (none of quack's backward epilogue);
  (d) plain_all: the same Functions with a plain quack GEMM (bias in the epilogue) and the head's Triton GLU forward too.
  (e) hybrid_recompute: (c) with the expert activation recompute (HALO_EP_QUACK_GEMM=hybrid with
      HALO_EP_RECOMPUTE_EXPERT_ACT on): the GLU output is dropped after the down GEMM and recomputed from the saved
      preactivation in backward. Every point also reads the memory held for backward (allocated bytes after the forward
      and the saved tensor storages) of (a), (a) with the head's recompute, (c) and (e).
Both (c) and (d) include the per call layout cost (interleave the weights, split the weight gradient back).
Reports ms and TF/s per GEMM role and per layer, errors against an fp32 reference, bitwise equality against the
current path, first call cost, and whether a new row count triggers a recompile or an autotune.
One JSON line on stdout (also written to --out). Needs 1 CUDA GPU (H200), torch, halo (this checkout) and quack.
`--dry-run` needs only numpy-free stdlib: it prints the shape plan and exits.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
import traceback

HIDDEN, INTER, EXPERTS = 2880, 2880, 4
ALPHA, LIMIT = 1.702, 7.0
# Rows per EP rank after dispatch: tokens per rank x top_k 4 (win-plan section 2, fanout-3 section 1).
POINTS = {"8192x2": 16384 * 4, "4096x5": 20480 * 4, "2048x1": 2048 * 4, "1024x1": 1024 * 4}
# Fractions of the mean load per local expert. skew13: busiest 1.3x mean after placement (status.md, lever-audit row 93).
DISTS = {
    "balanced": [1.0, 1.0, 1.0, 1.0],
    "skew13": [1.3, 1.0, 0.9, 0.8],
    "zero_group": [1.6, 1.4, 1.0, 0.0],
}


def group_sizes(total: int, fracs: list[float]) -> list[int]:
    """Integer group sizes summing to ``total`` (largest remainder), proportional to ``fracs``."""
    scale = total / sum(fracs)
    raw = [f * scale for f in fracs]
    sizes = [int(math.floor(r)) for r in raw]
    order = sorted(range(len(raw)), key=lambda i: raw[i] - sizes[i], reverse=True)
    for i in order[: total - sum(sizes)]:
        sizes[i] += 1
    return sizes


def gemm_flops(rows: int, k: int, n: int) -> float:
    return 2.0 * rows * k * n


def plan(points: dict, dists: dict) -> dict:
    """The shape plan, no torch: sizes per distribution, FLOPs per role, tile waste of 128 and 192 wide N tiles."""
    out = {}
    for pname, rows in points.items():
        h, m = HIDDEN, INTER
        roles = {
            "fwd_gate_up": gemm_flops(rows, h, 2 * m),
            "fwd_down": gemm_flops(rows, m, h),
            "dgrad_down": gemm_flops(rows, h, m),
            "dgrad_gate_up": gemm_flops(rows, 2 * m, h),
            "wgrad_down": gemm_flops(rows, m, h),
            "wgrad_gate_up": gemm_flops(rows, h, 2 * m),
        }
        out[pname] = {
            "rows": rows,
            "layer_tflop_fwd_bwd": sum(roles.values()) / 1e12,
            "role_tflop": {k: v / 1e12 for k, v in roles.items()},
            "sizes": {d: group_sizes(rows, f) for d, f in dists.items()},
            "n_tile_waste_pct": {
                f"N{n}_tile{t}": 100.0 * (math.ceil(n / t) * t - n) / n for n in (2880, 5760) for t in (128, 192, 256)
            },
        }
    return out


def die(msg: str, code: int = 2):
    print(f"bench_quack_vs_grouped_mm: {msg}", file=sys.stderr)
    sys.exit(code)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", default="8192x2,4096x5", help="comma list of " + ",".join(POINTS))
    ap.add_argument("--dists", default="balanced,skew13", help="comma list of " + ",".join(DISTS))
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=20, help="timed samples, median reported")
    ap.add_argument("--inner", type=int, default=3, help="back to back calls per sample (hides host launch cost)")
    ap.add_argument("--act-scale", type=float, default=2.0, help="preactivation std, 2.0 makes the clamp fire")
    ap.add_argument(
        "--tuned",
        default="default",
        choices=["both", "tuned", "default"],
        help="default: quack's fixed heuristic config (no autotune, safe under changing row counts); "
        "tuned: autotune per shape (cold cost of minutes per shape)",
    )
    ap.add_argument(
        "--variants",
        default="quack,hybrid_fwdepi_plaingemm_bwd,plain_all,hybrid_recompute",
        help="comma list of the quack variants to run next to the current path",
    )
    ap.add_argument("--exposure", action="store_true", help="also run the short input, empty group and churn probes")
    ap.add_argument("--smoke", action="store_true", help="2048 rows, 3 iters: checks every variant compiles and runs")
    ap.add_argument("--dry-run", action="store_true", help="print the shape plan, no GPU, no torch")
    ap.add_argument("--out", default=None, help="also write the JSON here")
    args = ap.parse_args()

    variants = set(args.variants.split(","))
    points = {k: POINTS[k] for k in args.points.split(",")}
    dists = {k: DISTS[k] for k in args.dists.split(",")}
    if args.smoke:
        points, args.warmup, args.iters, args.inner = {"smoke": 2048}, 1, 3, 1
    if args.dry_run:
        print(json.dumps({"dry_run": True, "plan": plan(points, dists)}))
        return

    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        die(f"torch is not importable ({exc!r}); run on the Hopper image, or use --dry-run")
    if not torch.cuda.is_available():
        die("no CUDA device; this benchmark needs one H200")
    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    sys.path.insert(0, repo)
    try:
        import quack
        from quack.epilogue.library import dswiglu_oai_moe_mod
        from quack.gemm_interface import gemm
    except Exception as exc:  # noqa: BLE001
        die(
            f"quack-kernels 0.6.4 is not importable ({exc!r}). The Hopper image installs it with its last pip step; "
            f"pip install quack-kernels==0.6.4 nvidia-cutlass-dsl==4.6.2 (Apache-2.0)."
        )
    try:
        import torch.nn.functional as F  # noqa: F401

        from halo.kernels import quack_expert as qe
        from halo.kernels.fused_glu import GluCombine, interleaved_glu_backward, interleaved_glu_forward
        from halo.kernels.grouped_mm import grouped_mm
        from halo.kernels.moe_permute import MoEExpertBiasGather, expert_bias_grad
    except Exception as exc:  # noqa: BLE001
        die(
            f"the head's expert kernels are not importable from {repo} ({exc!r}); run inside the  checkout"
        )
    swiglu_oai_limit_bias_mod = qe.swiglu_oai_limit_bias_mod

    dev = torch.device("cuda")
    bf16, f32 = torch.bfloat16, torch.float32
    torch.backends.cuda.matmul.allow_tf32 = False
    cap = torch.cuda.get_device_capability(dev)
    meta = {
        "gpu": torch.cuda.get_device_name(dev),
        "capability": list(cap),
        "torch": torch.__version__,
        "quack": getattr(quack, "__version__", "?"),
        "quack_license": "Apache-2.0 (LICENSE in the 0.6.4 wheel)",
        "repo_head": os.popen(f"git -C {repo} rev-parse --short HEAD").read().strip(),
        "quack_cache_dir": os.environ.get("QUACK_CACHE_DIR", "<default>"),
        "quack_cache_autotuning": os.environ.get("QUACK_CACHE_AUTOTUNING", "0"),
    }
    if cap[0] != 9:
        print(f"WARNING: capability {cap} is not Hopper (9.x); numbers do not transfer", file=sys.stderr)
    if meta["quack"] != "0.6.4":
        print(f"WARNING: quack {meta['quack']} differs from the image's 0.6.4", file=sys.stderr)

    # ---------------------------------------------------------------- helpers
    def bench(fn, warmup=args.warmup, iters=args.iters, inner=args.inner):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        samples = []
        for _ in range(iters):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(inner):
                fn()
            e.record()
            e.synchronize()
            samples.append(s.elapsed_time(e) / inner)
        samples.sort()
        return {
            "median_ms": statistics.median(samples),
            "min_ms": samples[0],
            "p90_ms": samples[int(0.9 * (len(samples) - 1))],
        }

    def timed_once(fn):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        r = fn()
        torch.cuda.synchronize()
        return time.perf_counter() - t0, r

    def safe(label, fn, sink):
        """Run one variant, never let it abort the others: errors go to the JSON with the last traceback lines."""
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            sink[label] = {"error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc().splitlines()[-6:]}
            print(f"[variant failed] {label}: {type(exc).__name__}: {exc}", file=sys.stderr)
            return None

    def err(a, ref):
        a, ref = a.float(), ref.float()
        d = (a - ref).abs()
        return {
            "max_abs": d.max().item(),
            "rel_fro": (d.pow(2).sum().sqrt() / ref.pow(2).sum().sqrt().clamp_min(1e-30)).item(),
        }

    def bitwise(a, b):
        eq = a.view(torch.int16) == b.view(torch.int16) if a.dtype == bf16 else a == b
        return {"bitwise_equal": bool(eq.all().item()), "frac_unequal": 1.0 - eq.float().mean().item()}

    def interleave(g, u):  # [E,H,M] x2 -> [E,H,2M] with g0,u0,g1,u1,... as HF stores gate_up_proj
        return torch.stack([g, u], dim=-1).reshape(*g.shape[:-1], 2 * g.shape[-1]).contiguous()

    # ---------------------------------------------------------------- per layer inputs
    def make_inputs(rows, sizes, seed=0):
        gen = torch.Generator(device=dev).manual_seed(seed)

        def rnd(*shape, std):
            return (torch.randn(*shape, device=dev, dtype=f32, generator=gen) * std).to(bf16)

        s_h, s_m = 1.0 / math.sqrt(HIDDEN), 1.0 / math.sqrt(INTER)
        d = {
            "x": rnd(rows, HIDDEN, std=args.act_scale),
            "Wg": rnd(EXPERTS, HIDDEN, INTER, std=s_h),
            "Wu": rnd(EXPERTS, HIDDEN, INTER, std=s_h),
            "Wd": rnd(EXPERTS, INTER, HIDDEN, std=s_m),
            "bg": rnd(EXPERTS, INTER, std=0.5),
            "bu": rnd(EXPERTS, INTER, std=0.5),
            "bd": rnd(EXPERTS, HIDDEN, std=0.5),
            "dO": rnd(rows, HIDDEN, std=0.1),
            "score": (torch.rand(rows, device=dev, dtype=f32, generator=gen) * 0.9 + 0.1).to(bf16),
        }
        sz = torch.tensor(sizes, device=dev, dtype=torch.int64)
        d["eids"] = torch.repeat_interleave(torch.arange(EXPERTS, device=dev), sz)
        cu = torch.zeros(EXPERTS + 1, device=dev, dtype=torch.int32)
        cu[1:] = torch.cumsum(sz, 0).to(torch.int32)
        d["cu"], d["offs"] = cu, cu[1:].contiguous()
        d["Wgu"] = interleave(d["Wg"], d["Wu"])
        d["bgu"] = torch.stack([d["bg"], d["bu"]], dim=-1).reshape(EXPERTS, 2 * INTER).contiguous()
        # The gradient the expert sees after the weighted unpermute: router score folded in, bf16 rounded.
        d["g_out"] = (d["dO"].float() * d["score"].float().unsqueeze(-1)).to(bf16)
        return d

    # ---------------------------------------------------------------- reference, fp32, per expert loop
    def reference(d, sizes):
        leaf = {k: d[k].float().detach().requires_grad_(True) for k in ("x", "Wg", "Wu", "Wd", "bg", "bu", "bd")}
        outs, start = [], 0
        for e, n in enumerate(sizes):
            xe = leaf["x"][start : start + n]
            g = xe @ leaf["Wg"][e] + leaf["bg"][e]
            u = xe @ leaf["Wu"][e] + leaf["bu"][e]
            gc, uc = g.clamp(max=LIMIT), u.clamp(min=-LIMIT, max=LIMIT)
            y = (uc + 1) * (gc * torch.sigmoid(gc * ALPHA))
            outs.append(y @ leaf["Wd"][e] + leaf["bd"][e])
            start += n
        o = torch.cat(outs)
        g_out32 = d["dO"].float() * d["score"].float().unsqueeze(-1)  # exact, not the bf16 rounded one
        names = list(leaf)
        grads = torch.autograd.grad(o, [leaf[k] for k in names], g_out32)
        res = {k: v.detach() for k, v in zip(names, grads, strict=False)}
        res["o"] = o.detach()
        bd_rows = d["bd"].float()[d["eids"]]
        res["dscore_full"] = ((o.detach()) * d["dO"].float()).sum(-1)
        res["bias_dot"] = (bd_rows * d["dO"].float()).sum(-1)
        return res

    # ---------------------------------------------------------------- (a) current path
    glu = GluCombine.gptoss(ALPHA, LIMIT)

    def current_forward(d, leaves, recompute=False):
        x, Wg, Wu, Wd, bg, bu, bd = leaves
        g = grouped_mm(x, Wg, offs=d["offs"]) + MoEExpertBiasGather.apply(bg, d["eids"])
        u = grouped_mm(x, Wu, offs=d["offs"]) + MoEExpertBiasGather.apply(bu, d["eids"])
        if recompute:  # the head's expert activation recompute: the halves are saved, the GLU output is not
            return glu.then_grouped_mm(g, u, Wd, d["offs"]) + MoEExpertBiasGather.apply(bd, d["eids"])
        y = glu(g, u).to(bf16)
        return grouped_mm(y, Wd, offs=d["offs"]) + MoEExpertBiasGather.apply(bd, d["eids"])

    def run_current(d):
        leaves = [d[k].detach().requires_grad_(True) for k in ("x", "Wg", "Wu", "Wd", "bg", "bu", "bd")]
        with torch.enable_grad():
            o = current_forward(d, leaves)
        grads = torch.autograd.grad(o, leaves, d["g_out"])
        return o, dict(zip(("x", "Wg", "Wu", "Wd", "bg", "bu", "bd"), grads, strict=False))

    def time_current(d):
        leaves = [d[k].detach().requires_grad_(True) for k in ("x", "Wg", "Wu", "Wd", "bg", "bu", "bd")]
        fwd_ms, bwd_ms = [], []
        for i in range(args.warmup + args.iters):
            s0, e0, e1 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
            s0.record()
            with torch.enable_grad():
                o = current_forward(d, leaves)
            e0.record()
            torch.autograd.grad(o, leaves, d["g_out"])
            e1.record()
            e1.synchronize()
            if i >= args.warmup:
                fwd_ms.append(s0.elapsed_time(e0))
                bwd_ms.append(e0.elapsed_time(e1))
        f, b = statistics.median(fwd_ms), statistics.median(bwd_ms)
        return {"fwd_ms": f, "bwd_ms": b, "total_ms": f + b}

    # ---------------------------------------------------------------- (b) quack path
    def q_gemm(a, b, tuned, **kw):
        return gemm(a, b, tuned=tuned, **kw)

    def quack_forward(d, tuned):
        cu = d["cu"]
        mod = swiglu_oai_limit_bias_mod
        h = torch.empty(d["x"].shape[0], 2 * INTER, device=dev, dtype=bf16)
        y = torch.empty(d["x"].shape[0], INTER, device=dev, dtype=bf16)
        mod(d["x"], d["Wgu"], None, out={"D": h, "postact": y}, cu_seqlens_m=cu, tuned=tuned, bias=d["bgu"])
        o = q_gemm(y, d["Wd"], tuned, bias=d["bd"], cu_seqlens_m=cu)
        return h, y, o

    def quack_backward(d, h, y, tuned):
        cu, score = d["cu"], d["score"].float().contiguous()
        h.shape[0]
        dh = torch.empty_like(h)
        ys = torch.empty_like(y)
        res = dswiglu_oai_moe_mod(
            d["dO"],
            d["Wd"].transpose(-2, -1),
            h,
            out={"D": dh, "postact": ys},
            cu_seqlens_m=cu,
            tuned=tuned,
            score=score,
        )
        dx = q_gemm(dh, d["Wgu"].transpose(-2, -1), tuned, cu_seqlens_m=cu)
        dWgu = q_gemm(d["x"].transpose(0, 1), dh, tuned, cu_seqlens_k=cu)
        dWd = q_gemm(ys.transpose(0, 1), d["dO"], tuned, cu_seqlens_k=cu)
        # down bias gradient: sum over each expert's rows of score * dO, one small GEMM as the head's one hot does
        onehot = (torch.arange(EXPERTS, device=dev).unsqueeze(1) == d["eids"]).to(bf16) * d["score"]
        dbd = onehot @ d["dO"]
        return {
            "x": dx,
            "dWgu": dWgu,
            "Wd": dWd,
            "bd": dbd,
            "dscore": res.get("dscore"),
            "dbias_g": res.get("dbias_g"),
            "dbias_u": res.get("dbias_u"),
        }

    def run_quack(d, tuned):
        h, y, o = quack_forward(d, tuned)
        return o, quack_backward(d, h, y, tuned), h, y

    def time_quack(d, tuned):
        fwd, bwd = [], []
        for i in range(args.warmup + args.iters):
            s0, e0, e1 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
            s0.record()
            h, y, _ = quack_forward(d, tuned)
            e0.record()
            quack_backward(d, h, y, tuned)
            e1.record()
            e1.synchronize()
            if i >= args.warmup:
                fwd.append(s0.elapsed_time(e0))
                bwd.append(e0.elapsed_time(e1))
        f, b = statistics.median(fwd), statistics.median(bwd)
        return {"fwd_ms": f, "bwd_ms": b, "total_ms": f + b}

    # ---------------------------------------------------------------- (c), (d) hybrid and plain_all: the production Functions
    # name -> (fused forward epilogue, expert activation recompute)
    hybrid_variants = {
        "hybrid_fwdepi_plaingemm_bwd": (True, False),
        "plain_all": (False, False),
        "hybrid_recompute": (True, True),
    }
    leaf_names = ("x", "Wg", "Wu", "Wd", "bg", "bu", "bd")

    def hybrid_forward(d, leaves, mode, tuned):
        fused, recompute = mode
        x, Wg, Wu, Wd, bg, bu, bd = leaves
        out = qe.quack_expert_ffn(
            x, Wg, Wu, Wd, bg, bu, d["offs"], d["eids"], glu, fused_epilogue=fused, tuned=tuned, recompute=recompute
        )
        return out + MoEExpertBiasGather.apply(bd, d["eids"])

    def run_hybrid(d, mode, tuned):
        leaves = [d[k].detach().requires_grad_(True) for k in leaf_names]
        with torch.enable_grad():
            o = hybrid_forward(d, leaves, mode, tuned)
        return o, dict(zip(leaf_names, torch.autograd.grad(o, leaves, d["g_out"]), strict=False))

    def memory_probe(d, forward):
        """Bytes one layer holds for backward: allocated bytes after the forward beyond the inputs and the output
        (``forward(leaves)`` builds the graph), the distinct storages autograd saved, and the backward's extra peak."""
        leaves = [d[k].detach().requires_grad_(True) for k in leaf_names]
        seen = {}

        def pack(t):
            st = t.untyped_storage()
            seen[st.data_ptr()] = st.nbytes()
            return t

        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        before = torch.cuda.memory_allocated()
        with torch.enable_grad(), torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            o = forward(leaves)
        torch.cuda.synchronize()
        held = torch.cuda.memory_allocated() - before - o.numel() * o.element_size()
        after = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        torch.autograd.grad(o, leaves, d["g_out"])
        torch.cuda.synchronize()
        return {
            "held_after_forward_bytes": held,
            "saved_storage_bytes": sum(seen.values()),
            "backward_extra_peak_bytes": torch.cuda.max_memory_allocated() - after,
        }

    def time_hybrid(d, mode, tuned):
        leaves = [d[k].detach().requires_grad_(True) for k in leaf_names]
        fwd_ms, bwd_ms = [], []
        for i in range(args.warmup + args.iters):
            s0, e0, e1 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
            s0.record()
            with torch.enable_grad():
                o = hybrid_forward(d, leaves, mode, tuned)
            e0.record()
            torch.autograd.grad(o, leaves, d["g_out"])
            e1.record()
            e1.synchronize()
            if i >= args.warmup:
                fwd_ms.append(s0.elapsed_time(e0))
                bwd_ms.append(e0.elapsed_time(e1))
        f, b = statistics.median(fwd_ms), statistics.median(bwd_ms)
        return {"fwd_ms": f, "bwd_ms": b, "total_ms": f + b}

    def hybrid_breakdown(d, mode, tuned):
        """Per kernel ms of one hybrid layer: what the layout, the Triton GLU and each GEMM cost on their own."""
        fused = mode[0]
        x, Wg, Wu, Wd, bg, bu = (d[k] for k in ("x", "Wg", "Wu", "Wd", "bg", "bu"))
        cu, eids, _rows = d["cu"], d["eids"], d["x"].shape[0]
        w_int, b_int = qe.interleave_gate_up(Wg, Wu), qe.interleave_gate_up(bg, bu)
        h = qe.varlen_m_gemm(x, w_int, cu, bias=b_int, tuned=tuned)
        y = interleaved_glu_forward(h, glu)
        dy = d["g_out"][:, :INTER].contiguous()
        dh = interleaved_glu_backward(h, dy, glu)
        dW = qe.varlen_k_gemm(x.transpose(0, 1), dh, cu, tuned=tuned)
        quick = {"warmup": 3, "iters": 10, "inner": 1}
        pieces = {
            "layout_interleave_weights": lambda: qe.interleave_gate_up(Wg, Wu),
            "fwd_gate_up_epilogue" if fused else "fwd_gate_up_plain_bias": (
                (lambda: qe.gate_up_epilogue(x, w_int, cu, b_int, tuned=tuned))
                if fused
                else (lambda: qe.varlen_m_gemm(x, w_int, cu, bias=b_int, tuned=tuned))
            ),
            "fwd_glu_triton": lambda: interleaved_glu_forward(h, glu),
            "fwd_down": lambda: qe.varlen_m_gemm(y, Wd, cu, tuned=tuned),
            "bwd_glu_triton": lambda: interleaved_glu_backward(h, dy, glu),
            "bwd_dgrad_down": lambda: qe.varlen_m_gemm(d["g_out"], Wd.transpose(-2, -1), cu, tuned=tuned),
            "bwd_wgrad_down": lambda: qe.varlen_k_gemm(y.transpose(0, 1), d["g_out"], cu, tuned=tuned),
            "bwd_dgrad_gate_up": lambda: qe.varlen_m_gemm(dh, w_int.transpose(-2, -1), cu, tuned=tuned),
            "bwd_wgrad_gate_up": lambda: qe.varlen_k_gemm(x.transpose(0, 1), dh, cu, tuned=tuned),
            "bwd_layout_split_wgrad": lambda: qe.split_interleaved(dW),
            "bwd_bias_grad_gate_up": lambda: expert_bias_grad(dh, eids, EXPERTS),
            "bwd_bias_grad_down": lambda: expert_bias_grad(d["g_out"], eids, EXPERTS),
        }
        if fused:
            pieces.pop("fwd_glu_triton")  # inside the epilogue
        if mode[1]:  # the recompute reruns the stride 2 GLU forward in backward, right before the down wgrad
            pieces["bwd_recompute_glu_triton"] = lambda: interleaved_glu_forward(h, glu)
        out = {}
        for name, fn in pieces.items():
            r = safe(f"breakdown.{name}", lambda fn=fn: bench(fn, **quick), out)
            if r is not None:
                out[name] = r["median_ms"]
        return out

    def layer_churn_probe(runner, tuned):
        """The WHOLE layer, forward and backward, over seven row counts (odd ones included) after the layer is warm."""
        lat = []
        base = 20000
        for rows in [base, base + 1, base + 13, base + 997, base + 4096, base + 4097, 2 * base - 5]:
            sizes = group_sizes(rows, [1.3, 1.0, 0.9, 0.8])
            dd = make_inputs(rows, sizes, seed=2)
            t, _ = timed_once(lambda: runner(dd, tuned))
            lat.append({"rows": rows, "first_call_s": t})
            dd = None
        return {
            "calls": lat,
            "max_s": max(c["first_call_s"] for c in lat[1:]),
            "max_incl_first_s": max(c["first_call_s"] for c in lat),
        }

    # ---------------------------------------------------------------- per role GEMM timings
    def role_table(d, rows, tuned):
        cu, offs = d["cu"], d["offs"]
        h = HIDDEN
        m = INTER
        dg = torch.randn(rows, m, device=dev, dtype=f32).to(bf16)  # the gate half of d(preactivation)
        du = torch.randn(rows, m, device=dev, dtype=f32).to(bf16)
        dh = torch.randn(rows, 2 * m, device=dev, dtype=f32).to(bf16)
        y = torch.randn(rows, m, device=dev, dtype=f32).to(bf16)
        x, Wg, Wu, Wd, Wgu = d["x"], d["Wg"], d["Wu"], d["Wd"], d["Wgu"]
        gmm = torch.nn.functional.grouped_mm
        roles = {
            "fwd_gate_up": (
                lambda: (gmm(x, Wg, offs=offs), gmm(x, Wu, offs=offs)),
                lambda: q_gemm(x, Wgu, tuned, cu_seqlens_m=cu),
                gemm_flops(rows, h, 2 * m),
            ),
            "fwd_down": (
                lambda: gmm(y, Wd, offs=offs),
                lambda: q_gemm(y, Wd, tuned, cu_seqlens_m=cu),
                gemm_flops(rows, m, h),
            ),
            "dgrad_down": (
                lambda: gmm(d["g_out"], Wd.transpose(-2, -1), offs=offs),
                lambda: q_gemm(d["g_out"], Wd.transpose(-2, -1), tuned, cu_seqlens_m=cu),
                gemm_flops(rows, h, m),
            ),
            "dgrad_gate_up": (
                lambda: (gmm(dg, Wg.transpose(-2, -1), offs=offs), gmm(du, Wu.transpose(-2, -1), offs=offs)),
                lambda: q_gemm(dh, Wgu.transpose(-2, -1), tuned, cu_seqlens_m=cu),
                gemm_flops(rows, 2 * m, h),
            ),
            "wgrad_down": (
                lambda: gmm(y.transpose(0, 1), d["g_out"], offs=offs),
                lambda: q_gemm(y.transpose(0, 1), d["g_out"], tuned, cu_seqlens_k=cu),
                gemm_flops(rows, m, h),
            ),
            "wgrad_gate_up": (
                lambda: (gmm(x.transpose(0, 1), dg, offs=offs), gmm(x.transpose(0, 1), du, offs=offs)),
                lambda: q_gemm(x.transpose(0, 1), dh, tuned, cu_seqlens_k=cu),
                gemm_flops(rows, h, 2 * m),
            ),
        }
        table = {}
        for name, (cur, qk, flops) in roles.items():
            cell = {"tflop": flops / 1e12}
            cell["current"] = safe(f"{name}.current", lambda cur=cur: bench(cur), cell)
            first_s, _ = timed_once(qk)
            cell["quack_first_call_s"] = first_s
            cell["quack"] = safe(f"{name}.quack", lambda qk=qk: bench(qk), cell)
            for who in ("current", "quack"):
                if isinstance(cell.get(who), dict) and "median_ms" in cell[who]:
                    cell[who]["tflops"] = flops / (cell[who]["median_ms"] * 1e9)
            if (
                isinstance(cell.get("current"), dict)
                and isinstance(cell.get("quack"), dict)
                and "tflops" in cell["quack"]
            ):
                cell["quack_over_current"] = cell["quack"]["tflops"] / cell["current"]["tflops"]
            table[name] = cell
        # plain GEMM outputs, bitwise check on the two roles that produce the same tensor
        chk = {}
        safe(
            "bitwise.fwd_down",
            lambda: chk.update(fwd_down=bitwise(gmm(y, Wd, offs=offs), q_gemm(y, Wd, tuned, cu_seqlens_m=cu))),
            chk,
        )
        safe(
            "bitwise.dgrad_down",
            lambda: chk.update(
                dgrad_down=bitwise(
                    gmm(d["g_out"], Wd.transpose(-2, -1), offs=offs),
                    q_gemm(d["g_out"], Wd.transpose(-2, -1), tuned, cu_seqlens_m=cu),
                )
            ),
            chk,
        )
        safe(
            "bitwise.wgrad_down",
            lambda: chk.update(
                wgrad_down=bitwise(
                    gmm(y.transpose(0, 1), d["g_out"], offs=offs),
                    q_gemm(y.transpose(0, 1), d["g_out"], tuned, cu_seqlens_k=cu),
                )
            ),
            chk,
        )
        table["bitwise_vs_grouped_mm"] = chk
        return table

    # ---------------------------------------------------------------- exposure probes
    def exposure_probe(tuned_flags):
        """Short rows, empty groups, row counts that are not tile multiples, and row count churn (recompile?)."""
        out = {}
        gen = torch.Generator(device=dev).manual_seed(1)
        cases = {
            "rows_0": [0, 0, 0, 0],
            "rows_1": [0, 1, 0, 0],
            "rows_4_one_each": [1, 1, 1, 1],
            "rows_7_odd": [3, 2, 1, 1],
            "rows_129_127": [129, 127, 0, 1],
            "rows_1000_empty_two": [1000, 0, 0, 24],
            "rows_8191_odd": [4095, 2048, 1024, 1024],
        }
        for tuned in tuned_flags:
            tag = "tuned" if tuned else "default"
            res = {}
            for cname, sizes in cases.items():
                rows = sum(sizes)

                def one(rows=rows, sizes=sizes):
                    if rows == 0:
                        x = torch.zeros(0, HIDDEN, device=dev, dtype=bf16)
                    else:
                        x = (torch.randn(rows, HIDDEN, device=dev, dtype=f32, generator=gen)).to(bf16)
                    cu = torch.zeros(EXPERTS + 1, device=dev, dtype=torch.int32)
                    cu[1:] = torch.cumsum(torch.tensor(sizes, device=dev), 0).to(torch.int32)
                    W = (torch.randn(EXPERTS, HIDDEN, INTER, device=dev, dtype=f32, generator=gen) * 0.02).to(bf16)
                    t, o = timed_once(lambda: q_gemm(x, W, tuned, cu_seqlens_m=cu))
                    ref = torch.zeros(rows, INTER, device=dev, dtype=f32)
                    s = 0
                    for e, n in enumerate(sizes):
                        ref[s : s + n] = x[s : s + n].float() @ W[e].float()
                        s += n
                    # wgrad with an empty group must write zeros for it
                    g = (torch.randn(rows, INTER, device=dev, dtype=f32, generator=gen)).to(bf16)
                    dW = q_gemm(x.transpose(0, 1), g, tuned, cu_seqlens_k=cu) if rows else None
                    wg_ok = None
                    if dW is not None:
                        refW = torch.zeros(EXPERTS, HIDDEN, INTER, device=dev, dtype=f32)
                        s = 0
                        for e, n in enumerate(sizes):
                            if n:
                                refW[e] = x[s : s + n].float().T @ g[s : s + n].float()
                            s += n
                        wg_ok = err(dW, refW)
                    return {
                        "first_call_s": t,
                        "fwd_err": err(o, ref) if rows else {"max_abs": 0.0},
                        "wgrad_err": wg_ok,
                        "nan": bool(torch.isnan(o).any().item()) if rows else False,
                    }

                safe_sink = {}
                r = safe(cname, one, safe_sink)
                res[cname] = r if r is not None else safe_sink[cname]
            # churn: the same layer over many different row counts, warm kernels. Latency spikes = recompile or autotune.
            lat = []
            base = 20000
            W = (torch.randn(EXPERTS, HIDDEN, INTER, device=dev, dtype=f32) * 0.02).to(bf16)
            for i, rows in enumerate([base, base + 1, base + 13, base + 997, base + 4096, base + 4097, 2 * base - 5]):
                sizes = group_sizes(rows, [1.3, 1.0, 0.9, 0.8])
                x = torch.randn(rows, HIDDEN, device=dev, dtype=f32).to(bf16)
                cu = torch.zeros(EXPERTS + 1, device=dev, dtype=torch.int32)
                cu[1:] = torch.cumsum(torch.tensor(sizes, device=dev), 0).to(torch.int32)
                t, _ = timed_once(lambda: q_gemm(x, W, tuned, cu_seqlens_m=cu))
                lat.append({"rows": rows, "first_call_s": t})
            res["row_count_churn"] = {
                "calls": lat,
                "max_s": max(c["first_call_s"] for c in lat[1:]),
                "note": "the first call compiles; a later call above ~0.5 s means a recompile or an autotune per new row count",
            }
            layer_runners = {}
            if "quack" in variants:
                layer_runners["quack"] = lambda dd, tuned: run_quack(dd, tuned)
            for vname, mode in hybrid_variants.items():
                if vname in variants:
                    layer_runners[vname] = lambda dd, tuned, mode=mode: run_hybrid(dd, mode, tuned)
            res["layer_row_count_churn"] = {}
            for vname, runner in layer_runners.items():
                churn = safe(f"layer_churn.{vname}", lambda runner=runner: layer_churn_probe(runner, tuned), res)
                res["layer_row_count_churn"][vname] = churn if churn is not None else res.get(f"layer_churn.{vname}")
            out[tag] = res
        return out

    # ---------------------------------------------------------------- main loop
    tuned_flags = {"both": (False, True), "tuned": (True,), "default": (False,)}[args.tuned]
    result = {"meta": meta, "args": vars(args), "plan": plan(points, dists), "runs": {}}
    layout_cost = {}
    for pname, rows in points.items():
        for dname, fracs in dists.items():
            sizes = group_sizes(rows, fracs)
            tag = f"{pname}/{dname}"
            run = {"rows": rows, "sizes": sizes}
            d = make_inputs(rows, sizes)

            # layout cost of interleaving gate and up per layer, and splitting the weight gradient back
            if not layout_cost:
                interleave_t = bench(lambda: interleave(d["Wg"], d["Wu"]))
                dWgu_dummy = torch.empty(EXPERTS, HIDDEN, 2 * INTER, device=dev, dtype=bf16)
                split_t = bench(lambda: (dWgu_dummy[..., 0::2].contiguous(), dWgu_dummy[..., 1::2].contiguous()))
                layout_cost = {
                    "interleave_weights_ms": interleave_t["median_ms"],
                    "split_wgrad_ms": split_t["median_ms"],
                    "note": "per layer; skipped if the parameters are stored interleaved as HF does",
                }
            ref = safe("reference", lambda: reference(d, sizes), run)
            cur = safe("current.run", lambda: run_current(d), run)
            if ref is not None and cur is not None:
                o_c, g_c = cur
                run["current_err_vs_fp32"] = {"o": err(o_c, ref["o"]), **{k: err(g_c[k], ref[k]) for k in g_c}}
            run["current"] = safe("current.time", lambda: time_current(d), run)
            run["memory"] = {}
            memory_runs = {
                "current": lambda leaves: current_forward(d, leaves),
                "current_recompute": lambda leaves: current_forward(d, leaves, recompute=True),
            }
            for vname, mode in hybrid_variants.items():
                if vname in variants and vname != "plain_all":
                    memory_runs[vname] = lambda leaves, mode=mode: hybrid_forward(d, leaves, mode, tuned_flags[0])
            for mname, forward in memory_runs.items():
                run["memory"][mname] = safe(f"memory.{mname}", lambda forward=forward: memory_probe(d, forward), run)
            run["quack"] = {}
            for tuned in tuned_flags if "quack" in variants else ():
                qt = "tuned" if tuned else "default"
                q = {}
                first_s, qres = timed_once(lambda tuned=tuned: safe(f"quack.{qt}.run", lambda: run_quack(d, tuned), q))
                q["first_run_s"] = first_s
                if qres is not None:
                    o_q, g_q, h_q, y_q = qres
                    if ref is not None:
                        gu_g, gu_u = g_q["dWgu"][..., 0::2], g_q["dWgu"][..., 1::2]
                        corr = ref["bias_dot"]
                        q["err_vs_fp32"] = {
                            "o": err(o_q, ref["o"]),
                            "x": err(g_q["x"], ref["x"]),
                            "Wg": err(gu_g, ref["Wg"]),
                            "Wu": err(gu_u, ref["Wu"]),
                            "Wd": err(g_q["Wd"], ref["Wd"]),
                            "bd": err(g_q["bd"], ref["bd"]),
                            "bg": err(g_q["dbias_g"], ref["bg"]) if g_q["dbias_g"] is not None else None,
                            "bu": err(g_q["dbias_u"], ref["bu"]) if g_q["dbias_u"] is not None else None,
                            "dscore_plus_bias_dot": err(g_q["dscore"].float() + corr, ref["dscore_full"])
                            if g_q["dscore"] is not None
                            else None,
                        }
                    if cur is not None:
                        o_c, g_c = cur
                        q["vs_current"] = {
                            "o": {**bitwise(o_q, o_c), **err(o_q, o_c)},
                            "x_grad": {**bitwise(g_q["x"], g_c["x"]), **err(g_q["x"], g_c["x"])},
                            "Wd_grad": {**bitwise(g_q["Wd"], g_c["Wd"]), **err(g_q["Wd"], g_c["Wd"])},
                            "Wg_grad": err(g_q["dWgu"][..., 0::2], g_c["Wg"]),
                            "Wu_grad": err(g_q["dWgu"][..., 1::2], g_c["Wu"]),
                        }
                    q["layer"] = safe(f"quack.{qt}.time", lambda tuned=tuned: time_quack(d, tuned), q)
                    if (
                        isinstance(q.get("layer"), dict)
                        and isinstance(run.get("current"), dict)
                        and "total_ms" in run["current"]
                    ):
                        q["layer"]["speedup_vs_current"] = run["current"]["total_ms"] / q["layer"]["total_ms"]
                        q["layer"]["plus_layout_ms"] = (
                            q["layer"]["total_ms"]
                            + layout_cost["interleave_weights_ms"]
                            + layout_cost["split_wgrad_ms"]
                        )
                    q["roles"] = safe(f"quack.{qt}.roles", lambda tuned=tuned: role_table(d, rows, tuned), q)
                run["quack"][qt] = q
            run["hybrid"] = {}
            for tuned in tuned_flags:
                qt = "tuned" if tuned else "default"
                run["hybrid"][qt] = {}
                for vname, mode in hybrid_variants.items():
                    if vname not in variants:
                        continue
                    q = {}
                    first_s, hres = timed_once(
                        lambda: safe(f"{vname}.{qt}.run", lambda: run_hybrid(d, mode, tuned), q)
                    )
                    q["first_run_s"] = first_s
                    if hres is not None:
                        o_h, g_h = hres
                        if ref is not None:
                            q["err_vs_fp32"] = {"o": err(o_h, ref["o"]), **{k: err(g_h[k], ref[k]) for k in g_h}}
                        if cur is not None:
                            o_c, g_c = cur
                            q["vs_current"] = {
                                "o": {**bitwise(o_h, o_c), **err(o_h, o_c)},
                                **{k: {**bitwise(g_h[k], g_c[k]), **err(g_h[k], g_c[k])} for k in g_h},
                            }
                        q["layer"] = safe(f"{vname}.{qt}.time", lambda: time_hybrid(d, mode, tuned), q)
                        if (
                            isinstance(q.get("layer"), dict)
                            and isinstance(run.get("current"), dict)
                            and "total_ms" in run["current"]
                        ):
                            q["layer"]["speedup_vs_current"] = run["current"]["total_ms"] / q["layer"]["total_ms"]
                        q["breakdown_ms"] = safe(
                            f"{vname}.{qt}.breakdown", lambda: hybrid_breakdown(d, mode, tuned), q
                        )
                    run["hybrid"][qt][vname] = q
            result["runs"][tag] = run
            d = None
            torch.cuda.empty_cache()
    result["layout_cost"] = layout_cost
    if args.exposure or args.smoke:
        result["exposure"] = safe("exposure", lambda: exposure_probe(tuned_flags), result)

    # headline: layer fwd+bwd, x24 layers, per rank, against the 375 ms expert GEMM line of win-plan section 2
    head = {}
    for tag, run in result["runs"].items():
        cur = run.get("current")
        if not isinstance(cur, dict) or "total_ms" not in cur:
            continue
        head[tag] = {"current_layer_ms": cur["total_ms"], "current_24_layers_ms": 24 * cur["total_ms"]}
        for qt, q in run.get("quack", {}).items():
            lay = q.get("layer")
            if isinstance(lay, dict) and "total_ms" in lay:
                head[tag][f"quack_{qt}_layer_ms"] = lay["total_ms"]
                head[tag][f"quack_{qt}_24_layers_ms"] = 24 * lay["total_ms"]
                head[tag][f"quack_{qt}_saves_24_layers_ms"] = 24 * (cur["total_ms"] - lay["total_ms"])
        for qt, variants_run in run.get("hybrid", {}).items():
            for vname, q in variants_run.items():
                lay = q.get("layer")
                if isinstance(lay, dict) and "total_ms" in lay:
                    head[tag][f"{vname}_{qt}_layer_ms"] = lay["total_ms"]
                    head[tag][f"{vname}_{qt}_saves_24_layers_ms"] = 24 * (cur["total_ms"] - lay["total_ms"])
    # the go criteria of 2026-12-05-quack-hybrid.md: B speed (A and D are read off the JSON by eye), C whole layer churn
    go = {}
    for key in {
        k[: -len("_saves_24_layers_ms")] for h in head.values() for k in h if k.endswith("_saves_24_layers_ms")
    }:
        b_8192 = head.get("8192x2/skew13", {}).get(f"{key}_saves_24_layers_ms")
        b_4096 = head.get("4096x5/skew13", {}).get(f"{key}_saves_24_layers_ms")
        go[key] = {
            "saves_8192x2_skew13_ms": b_8192,
            "saves_ge_40_ms_at_8192x2": None if b_8192 is None else b_8192 >= 40.0,
            "saves_4096x5_skew13_ms": b_4096,
            "saves_gt_0_ms_at_4096x5": None if b_4096 is None else b_4096 > 0.0,
        }
    # the recompute variant: at least 40 ms saved at 4096x5 skew 1.3 and the memory it frees within 5 percent of what the
    # head's own recompute frees (both against their saved-y twin), read off the allocated bytes after the forward
    if "hybrid_recompute_default" in go:
        go["hybrid_recompute_default"]["saves_ge_40_ms_at_4096x5"] = (
            go["hybrid_recompute_default"]["saves_4096x5_skew13_ms"] or 0
        ) >= 40.0
        for tag, run in result["runs"].items():
            mem = run.get("memory") or {}

            def held(name, mem=mem):
                r = mem.get(name)
                return r.get("held_after_forward_bytes") if isinstance(r, dict) else None

            freed_hybrid = (
                None
                if None in (held("hybrid_fwdepi_plaingemm_bwd"), held("hybrid_recompute"))
                else (held("hybrid_fwdepi_plaingemm_bwd") - held("hybrid_recompute"))
            )
            freed_plain = (
                None
                if None in (held("current"), held("current_recompute"))
                else (held("current") - held("current_recompute"))
            )
            go["hybrid_recompute_default"].setdefault("memory_by_point", {})[tag] = {
                "freed_by_hybrid_recompute_bytes": freed_hybrid,
                "freed_by_plain_recompute_bytes": freed_plain,
                "within_5_percent": None
                if freed_hybrid is None or not freed_plain
                else abs(freed_hybrid - freed_plain) <= 0.05 * freed_plain,
            }
    churn = (
        (result.get("exposure") or {}).get("default", {}).get("layer_row_count_churn", {})
        if isinstance(result.get("exposure"), dict)
        else {}
    )
    for vname, c in churn.items():
        if isinstance(c, dict) and "max_s" in c:
            go.setdefault(vname + "_default", {})["layer_churn_max_s"] = c["max_s"]
            go[vname + "_default"]["layer_churn_lt_0_5_s"] = c["max_s"] < 0.5
    result["go_criteria"] = go
    result["headline"] = head
    # what a warmed quack compile cache holds (the .o files are what a run would have to compile or ship)
    import tempfile

    cache_root = os.environ.get("QUACK_CACHE_DIR") or os.path.join(
        tempfile.gettempdir(), os.environ.get("USER", "user"), "quack_cache"
    )
    files = [os.path.join(r, f) for r, _, fs in os.walk(cache_root) for f in fs] if os.path.isdir(cache_root) else []
    result["quack_cache"] = {
        "dir": cache_root,
        "files": len(files),
        "o_files": sum(f.endswith(".o") for f in files),
        "bytes": sum(os.path.getsize(f) for f in files),
    }

    line = json.dumps(result)
    if args.out:
        with open(args.out, "w") as f:
            f.write(line + "\n")
    print(line)


if __name__ == "__main__":
    main()
