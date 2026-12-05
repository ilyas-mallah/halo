#!/usr/bin/env python
# ruff: noqa: T201, PLC0415, E731, BLE001
"""Probe of the production quack expert layer (halo/kernels/quack_expert.py, not the bench), one H200, one JSON line.

Per case it prints which path ran (fused epilogue, plain GEMM with bias, varlen m and k launches) and compares the output
and the six gradients with an fp32 per group reference. Rows 1, E, 2M (5,760), 129 a group, 8192x2 (16,384 tokens, 65,536
rows) and 4096x5 (20,480 tokens, 81,920 rows) at E=4 local experts and top_k 4, each with and without the recompute
Function. Then the layer's own warm-up at the production width, the pinned ``RowVecLoad`` epilogue beside the guard, and
the layer class's warm-up path with ``HALO_EP_QUACK_GEMM=auto`` (the default). Run: python bench/probe_quack_production_layer.py --out probe.json"""

import argparse
import json
import logging
import os
import time

os.environ.setdefault("HALO_EP_QUACK_GEMM", "auto")
import torch

from halo.kernels import quack_expert as qe
from halo.kernels.fused_glu import GluCombine

GLU = GluCombine.gptoss(1.702, 7.0)
HID = WID = 2880
E = 4
TOP_K = 4
CALLS = {"epilogue": 0, "plain_bias": 0, "varlen_m": 0, "varlen_k": 0}
_REAL = (qe.swiglu_oai_limit_bias_mod, qe.varlen_m_gemm, qe.varlen_k_gemm)
# Pass limits: the c4 bench read 0.0046 to 0.0053 against the head (final-c4 report).
LIMIT_OUT, LIMIT_GRAD = 0.01, 0.02


def _count_mod(*a, **k):
    CALLS["epilogue"] += 1
    return _REAL[0](*a, **k)


def _count_m(a, b, cu, *, bias=None, tuned=False):
    CALLS["varlen_m"] += 1
    CALLS["plain_bias"] += bias is not None
    return _REAL[1](a, b, cu, bias=bias, tuned=tuned)


def _count_k(*a, **k):
    CALLS["varlen_k"] += 1
    return _REAL[2](*a, **k)


def rel_fro(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def reference(x, gate, up, down, bg, bu, sizes):
    """fp32 per group: GLU(x @ [Wg|Wu] + b) @ Wd, the head's clamped GLU."""
    outs, lo = [], 0
    for e, n in enumerate(sizes):
        xe = x[lo : lo + n].float()
        g, u = xe @ gate[e].float() + bg[e].float(), xe @ up[e].float() + bu[e].float()
        outs.append(GLU._eager(g, u) @ down[e].float())
        lo += n
    return torch.cat(outs)


def expected_path(rows):
    """What the guard of ``gate_up_epilogue`` sends the call to: the plain GEMM at rows == E or rows == 2M."""
    return "plain_bias" if rows in (E, 2 * WID) else "epilogue"


def run_case(name, sizes, recompute, dev):
    rows = sum(sizes)
    torch.manual_seed(0)
    mk = lambda *s: (torch.randn(*s, device=dev) * 0.05).to(torch.bfloat16).requires_grad_(True)
    x, gate, up, down, bg, bu = (
        mk(rows, HID),
        mk(E, HID, WID),
        mk(E, HID, WID),
        mk(E, WID, HID),
        mk(E, WID),
        mk(E, WID),
    )
    offs = torch.cumsum(torch.tensor(sizes, device=dev), 0).to(torch.int32)
    eids = torch.repeat_interleave(torch.arange(E, device=dev), torch.tensor(sizes, device=dev))
    leaves = [x, gate, up, down, bg, bu]
    case = {"case": name, "rows": rows, "tokens": rows // TOP_K, "recompute": recompute}
    before = dict(CALLS)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        out = qe.quack_expert_ffn(x, gate, up, down, bg, bu, offs, eids, GLU, recompute=recompute)
        grads = torch.autograd.grad(out.float().square().sum(), leaves)
        torch.cuda.synchronize()
    except Exception as exc:  # the probe reports, it never hides a failure
        return {**case, "error": f"{type(exc).__name__}: {exc}"[:300]}
    ms = (time.perf_counter() - t0) * 1e3
    ref_leaves = [t.detach().clone().requires_grad_(True) for t in leaves]
    ref = reference(*ref_leaves, sizes)
    ref_grads = torch.autograd.grad(ref.square().sum(), ref_leaves)
    names = ("x", "Wg", "Wu", "Wd", "bg", "bu")
    path = {k: CALLS[k] - before[k] for k in CALLS}
    rel = {"o": rel_fro(out, ref), **{n: rel_fro(g, r) for n, g, r in zip(names, grads, ref_grads, strict=True)}}
    took = expected_path(rows)
    path_ok = path[took] == 1 and path["epilogue" if took == "plain_bias" else "plain_bias"] == 0
    num_ok = rel["o"] <= LIMIT_OUT and all(v <= LIMIT_GRAD for k, v in rel.items() if k != "o")
    return {
        **case,
        "path": path,
        "path_ok": path_ok,
        "rel_fro": rel,
        "numbers_ok": num_ok,
        "first_call_ms": round(ms, 1),
    }


def warm_production_width(dev):
    """``warm_quack_expert`` itself at the production width (its first size set is rows == E), recompute off and on."""
    res = {}
    for recompute in (False, True):
        before = dict(CALLS)
        t0 = time.perf_counter()
        try:
            qe.warm_quack_expert(dev, torch.bfloat16, HID, WID, E, GLU, recompute=recompute)
            res[f"recompute={recompute}"] = {
                "ok": True,
                "s": round(time.perf_counter() - t0, 1),
                "path": {k: CALLS[k] - before[k] for k in CALLS},
            }
        except Exception as exc:
            res[f"recompute={recompute}"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
    return res


def pinned_epilogue(dev):
    """The same epilogue with the bias pinned as a row vector (quack's own library does this), one call at each colliding
    row count: if all three work the pin can replace the guard, else the guard stays."""
    from quack.epilogue.frontend import gemm_epilogue
    from quack.epilogue.ops import RowVecLoad

    @gemm_epilogue(outputs=("postact",), mode="acc_pair", ops={"bias": RowVecLoad("bias")})
    def pinned_mod(acc, bias):
        g, u = qe.unpack(acc + bias)
        return {"D": qe.pack(g, u), "postact": qe.swiglu_oai(g, u, limit=7.0)}

    res = {}
    for rows in (E, 2 * WID, 129 * E):
        x = torch.randn(rows, HID, device=dev).to(torch.bfloat16)
        w = torch.randn(E, HID, 2 * WID, device=dev).to(torch.bfloat16)
        b = torch.randn(E, 2 * WID, device=dev).to(torch.bfloat16)
        sizes = [rows // E] * (E - 1) + [rows - rows // E * (E - 1)]
        cu = (
            torch.cat([torch.zeros(1, dtype=torch.int64), torch.cumsum(torch.tensor(sizes), 0)])
            .to(dev)
            .to(torch.int32)
        )
        h, y = torch.empty(rows, 2 * WID, device=dev, dtype=x.dtype), torch.empty(rows, WID, device=dev, dtype=x.dtype)
        try:
            pinned_mod(x, w, None, out={"D": h, "postact": y}, cu_seqlens_m=cu, tuned=False, bias=b)
            torch.cuda.synchronize()
            hr = _REAL[1](x, w, cu, bias=b)
            res[rows] = {"ok": True, "rel_fro_h": rel_fro(h, hr)}
        except Exception as exc:
            res[rows] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:200]}
    return res


def layer_warm(dev):
    """The production layer class: built with the switch on, then its own warm-up path (`_warm_expert_kernels`), which
    runs ``_try_quack_warm`` and ``_warm_expert_gemm`` (one row per local expert). Tiny test widths, the real class."""
    from halo.distributed.expert_parallel.families import gpt_oss as fam
    from tests.common.grouped_gemm_layers import gemm_layer

    records = []

    class Catch(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage()[:400])

    handler = Catch(level=logging.WARNING)
    logging.getLogger(fam.__name__).addHandler(handler)
    try:
        layer = gemm_layer("gpt_oss", "ep1", "defaults", device=dev)
        layer._warm_expert_kernels(dev, torch.bfloat16, layer.hidden_dim, layer.top_k)
    finally:
        logging.getLogger(fam.__name__).removeHandler(handler)
    return {
        "quack_active": bool(getattr(layer, "_quack_active", False)),
        "experts": layer.experts_per_rank,
        "fell_back": any("FELL BACK" in r for r in records),
        "log": records[:6],
    }


def verdict(result):
    """One line: every case on its expected path inside the numeric limits, the warm-ups ok, the layer active."""
    cases = result["cases"]
    warm = result.get("warm_production_width", {})
    layer = result.get("layer_warm", {})
    pinned = result.get("pinned_epilogue", {})
    return {
        "no_error": not any("error" in c for c in cases) and not any("error" in v for v in (layer, pinned)),
        "paths_ok": all(c.get("path_ok") for c in cases),
        "numbers_ok": all(c.get("numbers_ok") for c in cases),
        "warm_ok": bool(warm) and all(v.get("ok") for v in warm.values()),
        "layer_active": bool(layer.get("quack_active")) and not layer.get("fell_back", True),
        "pin_replaces_guard": bool(pinned) and all(v.get("ok") for v in pinned.values() if isinstance(v, dict)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="probe.json")
    out = parser.parse_args().out
    dev = torch.device("cuda")
    qe.swiglu_oai_limit_bias_mod, qe.varlen_m_gemm, qe.varlen_k_gemm = _count_mod, _count_m, _count_k
    cases = [
        ("rows=1", [1, 0, 0, 0]),
        ("rows=E", [1] * E),
        ("rows=2M=5760", [2 * WID // E] * E),
        ("129 a group", [129] * E),
        ("8192x2 balanced", [16384] * E),
        ("8192x2 skew", [21299, 16384, 14746, 13107]),
        ("4096x5 balanced", [20480] * E),
        ("4096x5 skew", [26624, 20480, 18432, 16384]),
    ]
    result = {
        "quack": qe.quack_version(),
        "validated_environment": qe.validated_environment(dev),
        "import_error": qe.QUACK_IMPORT_ERROR,
        "torch": torch.__version__,
        "cases": [],
    }
    for recompute in (False, True):
        for name, sizes in cases:
            result["cases"].append(run_case(name, sizes, recompute, dev))
    for key, fn in (("warm_production_width", warm_production_width),):
        try:
            result[key] = fn(dev)
        except Exception as exc:
            result[key] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
    qe.swiglu_oai_limit_bias_mod, qe.varlen_m_gemm, qe.varlen_k_gemm = _REAL
    for key, fn in (("pinned_epilogue", pinned_epilogue), ("layer_warm", layer_warm)):
        try:
            result[key] = fn(dev)
        except Exception as exc:
            result[key] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
    result["verdict"] = verdict(result)
    line = json.dumps(result)
    print("PROBE " + line)
    with open(out, "w", encoding="utf-8") as handle:
        handle.write(line)


if __name__ == "__main__":
    main()
