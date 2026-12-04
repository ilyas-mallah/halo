"""Produce the shipped GEMM plan table: for every shape the row's decoder issues, time cuBLASLt's heuristic
candidates against torch's own GEMM, keep the fastest candidate inside bf16 accumulation noise, and write the table
with a per-shape report. One GPU, no tokens, and every output outside the repository tree."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn as nn

from halo.kernels import cublaslt_gemm, gemm_plans
from halo.kernels.lowp.spec import ATTENTION_PROJECTIONS, MLP_PROJECTIONS
from halo.model_loading.gemm_plan_decoder import install_qwen3_gemm_plans

# The pre flight asks for the seconds before the first measured step on every arm, so a fast step cannot hide a slow
# start. This process's own clock starts here, at import.
PROCESS_START = time.perf_counter()

# The probe's measured step and its GEMM pool at the two points it traced (analysis-16384x1.json, analysis-4096x4.json),
# here only to turn a saved microsecond into a share of a step. The table does not need them.
BASE_STEP_MS = {16384: 1184.6, 24576: None}
BASE_GEMM_MS = {16384: 548.3, 24576: None}
WARMUP = 2
REPEAT = 5
# The cuBLASLt workspace values the job tries, in KiB, since the variable is a KiB count: torch's own default of 1 MiB,
# then the sizes up to the row's 64 MiB ceiling. The knob is global per process and read at handle creation, so every
# value is its own pass, and the plan path allocates the same number of bytes itself.
WORKSPACE_KIBS = (1024, 8192, 16384, 32768, 65536)


def elapsed_s() -> float:
    """Seconds since this process began, which is the number the pre flight wants next to every arm's result."""
    return round(time.perf_counter() - PROCESS_START, 3)


def report_line(prefix: str, payload: dict) -> None:
    """One line, written and flushed as its measurement finishes: a cut job still returns every candidate it timed."""
    print(prefix + json.dumps(payload, sort_keys=True), flush=True)


def gpu_identity() -> dict:
    """The SKU, UUID and driver of the card this arm ran on, as nvidia-smi reports them, with torch as the fallback.
    The pre flight records all three so a different SKU voids the arm instead of quietly becoming the result."""
    query = "name,uuid,driver_version"
    try:
        done = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        done = None
    if done is not None and done.returncode == 0 and done.stdout.strip():
        name, uuid, driver = (part.strip() for part in done.stdout.strip().splitlines()[0].split(","))
        return {"name": name, "uuid": uuid, "driver": driver, "source": "nvidia-smi"}
    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(0)
        return {
            "name": properties.name,
            "uuid": str(getattr(properties, "uuid", "unread")),
            "driver": "unread",
            "source": "torch",
        }
    return {"name": "no cuda device", "uuid": "none", "driver": "none", "source": "none"}


def start_arm(arm: str, out: Path, workspace_bytes: int) -> float:
    """Announce an arm's identity and start clock, and record it beside the arm's numbers."""
    startup = {
        "arm": arm,
        "gpu": gpu_identity(),
        "workspace_bytes": workspace_bytes,
        "startup_s": elapsed_s(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cublaslt_version": cublaslt_gemm.version(),
        "pid": os.getpid(),
    }
    report_line("S6_STARTUP ", startup)
    out.mkdir(parents=True, exist_ok=True)
    (out / "arm.json").write_text(json.dumps(startup, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return elapsed_s()


@dataclass(frozen=True)
class Shape:
    """One row of the inventory, with the extents the three operands take in memory."""

    key: str
    op_a: str
    op_b: str
    m: int
    n: int
    k: int


def parse_shape(key: str) -> Shape:
    """``NT|16384|4096|2560`` back into a GEMM's memory and extent description."""
    ops, *extents = key.split("|")
    m, n, k = (int(value) for value in extents)
    return Shape(key=key, op_a=ops[0], op_b=ops[1], m=m, n=n, k=k)


def median_us(launch, repeat: int = REPEAT) -> float:
    """Median device time of one launch, in microseconds, after two warmup launches."""
    for _ in range(WARMUP):
        launch()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeat):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        launch()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1e3)
    return statistics.median(samples)


def worst_relative_error(planned: torch.Tensor, reference: torch.Tensor) -> float:
    """The largest elementwise divergence from torch's own bf16 result, over a row sample: at most 256 rows, so a
    head plane at 24,576 tokens never needs a second copy of itself in fp32."""
    stride = max(1, planned.shape[0] // 256)
    difference = planned[::stride].float() - reference[::stride].float()
    scale = reference[::stride].float().abs().max().clamp_min(torch.finfo(torch.float32).tiny)
    return float(difference.abs().max() / scale)


def _buffers(shape: Shape, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    a = torch.randn(
        (shape.m, shape.k) if shape.op_a == "N" else (shape.k, shape.m), device=device, dtype=torch.bfloat16
    )
    b = torch.randn(
        (shape.k, shape.n) if shape.op_b == "N" else (shape.n, shape.k), device=device, dtype=torch.bfloat16
    )
    out = torch.empty((shape.m, shape.n), device=device, dtype=torch.bfloat16)
    return a, b, out


def measure_stock(shape: Shape) -> float:
    """torch's own GEMM for this shape, which is the number a plan has to beat."""
    a, b, _ = _buffers(shape, torch.device("cuda"))
    left = a.t() if shape.op_a == "T" else a
    right = b.t() if shape.op_b == "T" else b
    return median_us(lambda: torch.mm(left, right))


def sweep_shape(shape: Shape, workspace_bytes: int, limit: int, min_gain: float) -> dict:
    """Every candidate the heuristic offers for this shape, timed and checked, with the row's verdict."""
    device = torch.device("cuda")
    a, b, out = _buffers(shape, device)
    left = a.t() if shape.op_a == "T" else a
    right = b.t() if shape.op_b == "T" else b
    reference = left @ right
    stock = median_us(lambda: torch.mm(left, right))
    call = cublaslt_gemm.GemmCall(
        op_a=shape.op_a,
        op_b=shape.op_b,
        m=shape.m,
        n=shape.n,
        k=shape.k,
        a=a.data_ptr(),
        b=b.data_ptr(),
        d=out.data_ptr(),
        stream=torch.cuda.current_stream(device).cuda_stream,
    )
    workspace = torch.empty(workspace_bytes, dtype=torch.uint8, device=device)
    # A refused heuristic is this shape's verdict, not the pass's: the stock time is already measured, so the shape is
    # recorded as having no plan and the sweep goes on to the next one.
    try:
        candidates = cublaslt_gemm.enumerate_candidates(call, workspace_bytes, limit=limit)
        refused_heuristic = None
    except cublaslt_gemm.CublasLtError as exc:
        candidates, refused_heuristic = [], str(exc)
        report_line(
            "S6_REFUSED ",
            {"shape": shape.key, "stage": "heuristic", "reason": refused_heuristic, "elapsed_s": elapsed_s()},
        )
    rows = []
    for index, candidate in enumerate(candidates):
        try:
            cublaslt_gemm.run(call, candidate.algo, workspace=workspace.data_ptr(), workspace_bytes=workspace_bytes)
        except cublaslt_gemm.CublasLtError as exc:
            rows.append({"candidate": index, "us": None, "max_rel_err": None, "refused": str(exc)})
            report_line(
                "S6_CANDIDATE ",
                {
                    "shape": shape.key,
                    "candidate": index,
                    "waves": candidate.waves,
                    "refused": str(exc),
                    "elapsed_s": elapsed_s(),
                },
            )
            continue
        torch.cuda.synchronize()
        error = worst_relative_error(out, reference)
        us = median_us(
            lambda algo=candidate.algo: cublaslt_gemm.run(
                call, algo, workspace=workspace.data_ptr(), workspace_bytes=workspace_bytes
            )
        )
        rows.append({"candidate": index, "us": us, "max_rel_err": error, "refused": None, "waves": candidate.waves})
        report_line(
            "S6_CANDIDATE ",
            {
                "shape": shape.key,
                "candidate": index,
                "us": round(us, 3),
                "max_rel_err": error,
                "stock_us": round(stock, 3),
                "waves": candidate.waves,
                "within_tolerance": error <= gemm_plans.NUMERIC_TOLERANCE,
                "elapsed_s": elapsed_s(),
            },
        )
    valid = [row for row in rows if row["us"] is not None and row["max_rel_err"] <= gemm_plans.NUMERIC_TOLERANCE]
    best = min(valid, key=lambda row: row["us"]) if valid else None
    gain = 0.0 if best is None else (stock - best["us"]) / stock
    keep = best is not None and gain >= min_gain
    report_line(
        "S6_SHAPE ",
        {
            "shape": shape.key,
            "stock_us": round(stock, 3),
            "best_us": None if best is None else round(best["us"], 3),
            "gain": round(gain, 5),
            "kept": keep,
            "candidates": len(rows),
            "refused": sum(1 for row in rows if row["us"] is None),
            "elapsed_s": elapsed_s(),
        },
    )
    return {
        "key": shape.key,
        "stock_us": stock,
        "refused": refused_heuristic,
        "best_us": None if best is None else best["us"],
        "best_candidate": None if best is None else best["candidate"],
        "algo": None if best is None else [int(word) for word in candidates[best["candidate"]].algo],
        "max_rel_err": None if best is None else best["max_rel_err"],
        "gain": gain,
        "kept": keep,
        "candidates": rows,
    }


def refused_result(shape: Shape, reason: str, stock_us: float) -> dict:
    """The result a shape gets when cuBLASLt will not plan it at all: the stock time it already measured stands, and the
    shape keeps no plan entry, so the table stays a table of real wins."""
    return {
        "key": shape.key,
        "stock_us": stock_us,
        "refused": reason,
        "best_us": None,
        "best_candidate": None,
        "algo": None,
        "max_rel_err": None,
        "gain": 0.0,
        "kept": False,
        "candidates": [],
    }


def _report(results: list[dict], counts: dict[str, int], tokens_of: dict[str, int], workspace_bytes: int) -> dict:
    """The per-shape table and the estimate, so a reader sees what each shape bought and what the row would get."""
    saved_us = 0.0
    by_point: dict[int, float] = {}
    lines = []
    for result in results:
        calls = counts.get(result["key"], 0)
        saved = 0.0 if not result["kept"] else calls * (result["stock_us"] - result["best_us"])
        saved_us += saved
        tokens = tokens_of.get(result["key"])
        if tokens is not None:
            by_point[tokens] = by_point.get(tokens, 0.0) + saved
        best = "-" if result["best_us"] is None else f"{result['best_us']:.1f}"
        error = "-" if result["max_rel_err"] is None else f"{result['max_rel_err']:.1e}"
        lines.append(
            f"{result['key']:<24} stock {result['stock_us']:8.1f} us  best {best:>8} us  "
            f"gain {100 * result['gain']:6.2f}%  err {error:>8}  calls {calls:4d}  {'keep' if result['kept'] else '-'}"
        )
    per_point = []
    for tokens in sorted(by_point):
        step = BASE_STEP_MS.get(tokens)
        share = "" if step is None else f"  {100 * by_point[tokens] / (1000 * step):5.2f}% of a {step:.1f} ms step"
        per_point.append(f"  {tokens:6d} tokens a step: {by_point[tokens] / 1000:7.2f} ms saved{share}")
    gemm = BASE_GEMM_MS.get(16384)
    return {
        "workspace_bytes": workspace_bytes,
        "saved_us_per_step": saved_us,
        "kept": sum(1 for result in results if result["kept"]),
        "shapes": len(results),
        "lines": lines,
        "per_point": per_point,
        "saved_us_by_point": {str(tokens): by_point[tokens] for tokens in sorted(by_point)},
        "gemm_share_note": (
            "the decoder GEMM pool is 548.3 ms of the 1184.6 ms step at 16,384 tokens"
            if gemm
            else "no traced anchor for this point"
        ),
    }


def build_table(fingerprint: gemm_plans.DeviceFingerprint, results: list[dict]) -> dict:
    """The JSON the repository carries: only the shapes that beat torch, each with the measurement behind it. Call
    counts stay with the model's inventory, which the loader attaches, so the table never claims a per-step number."""
    entries = {}
    for result in results:
        if not result["kept"]:
            continue
        entry = gemm_plans.PlanEntry(
            key=result["key"],
            algo=tuple(result["algo"]),
            us=result["best_us"],
            stock_us=result["stock_us"],
            max_rel_err=result["max_rel_err"],
        )
        entries[result["key"]] = entry.to_json()
    return {
        "schema": gemm_plans.SCHEMA,
        "tuned": True,
        "provenance": {
            "row": "qwen3-4b-sft-1gpu",
            "sweep": "scripts/benchmarks/gemm_plans/run.sh",
            "measured": "one process per workspace on one GPU, median of five launches after two warmups",
        },
        "fingerprint": fingerprint.to_json(),
        "entries": entries,
    }


def arm_workspace_bytes(args: argparse.Namespace) -> int:
    """The workspace this arm's cuBLAS handle was built with: the environment value the shell set, since torch reads
    it once at handle creation, and the flag only when the shell set none."""
    declared = gemm_plans.workspace_env_bytes(os.environ.get(gemm_plans.WORKSPACE_ENV))
    return args.workspace_bytes if declared is None else declared


def run_workspaces(args: argparse.Namespace) -> int:
    """The workspace values the job measures, one KiB count per line, so the shell's loop and this module cannot
    drift apart."""
    print(" ".join(str(kib) for kib in WORKSPACE_KIBS))
    return 0


def run_matrix(args: argparse.Namespace) -> int:
    """Price the workspace knob alone: torch's own time for every shape under each workspace the job measured, the
    total per step, and the value the table should be tuned with. One line, ``WORKSPACE_KIB <kib>``, names the winner
    so the job's shell can read it back."""
    root = Path(args.out)
    measured: dict[int, dict[str, float]] = {}
    for directory in sorted(root.glob("stock-w*k")):
        digits = directory.name[len("stock-w") : -1]
        path = directory / "stock.json"
        if digits.isdigit() and path.is_file():
            measured[int(digits) * 1024] = json.loads(path.read_text(encoding="utf-8"))
    if not measured:
        print(f"no stock-w*k/stock.json under {root}: run the stock passes first", file=sys.stderr)
        return 2
    counts = gemm_plans.inventory(args.tokens)
    tokens_of = gemm_plans.tokens_per_shape(args.tokens)
    baseline = 1024 * 1024
    rows = []
    for workspace, times in sorted(measured.items()):
        per_step = sum(counts.get(key, 0) * us for key, us in times.items())
        at_anchor = sum(counts.get(key, 0) * us for key, us in times.items() if tokens_of.get(key) == 16384)
        rows.append({"workspace_bytes": workspace, "us_per_step": per_step, "us_at_16384": at_anchor})
    base = next((row for row in rows if row["workspace_bytes"] == baseline), None)
    for row in rows:
        change = (
            ""
            if base is None or row is base
            else f"{100 * (base['us_per_step'] - row['us_per_step']) / base['us_per_step']:+6.2f}%"
        )
        step = BASE_STEP_MS.get(16384)
        share = (
            ""
            if step is None
            else f"  {100 * row['us_at_16384'] / (1000 * step):5.2f}% of a {step:.1f} ms step at 16,384"
        )
        print(f"{row['workspace_bytes']:>9} bytes  {row['us_per_step'] / 1000:8.2f} ms per step  {change:>7}{share}")
    winner = min(rows, key=lambda row: row["us_per_step"])
    (root / "matrix.json").write_text(json.dumps({"rows": rows, "winner": winner}, indent=2) + "\n", encoding="utf-8")
    memory = 2 * winner["workspace_bytes"] / 2**20
    print(
        f"the row's points that fit at 16,384 tokens have 43 GiB free and the 24,576 ones 7 to 8.5 GiB, so {memory:.1f} MiB"
    )
    print("(torch's handle workspace plus the plan's own tensor) is a rounding error there")
    print(f"WORKSPACE_KIB {winner['workspace_bytes'] // 1024}")
    return 0


def _descriptor(shape: Shape) -> dict:
    """The descriptor a refused heuristic would come with, read back out of the library. Best effort: this line exists
    to make a failure diagnosable, so a failure to read it must not be the failure that costs the pass."""
    try:
        return cublaslt_gemm.descriptor_report(
            cublaslt_gemm.GemmCall(
                op_a=shape.op_a, op_b=shape.op_b, m=shape.m, n=shape.n, k=shape.k, a=0, b=0, d=0, stream=0
            )
        )
    except cublaslt_gemm.CublasLtError as exc:
        return {"error": str(exc)}


def run_table(args: argparse.Namespace) -> int:
    """The full sweep: inventory, candidates, verdicts, table and report."""
    if not torch.cuda.is_available():
        print("no CUDA device: the sweep needs the row's GPU", file=sys.stderr)
        return 2
    workspace = args.workspace_bytes
    fingerprint = gemm_plans.observed_fingerprint(workspace)
    if fingerprint is None:
        print("no fingerprint: the sweep needs the row's GPU", file=sys.stderr)
        return 2
    counts = gemm_plans.inventory(args.tokens)
    priced = gemm_plans.priced_only(tuple(tokens for tokens in args.tokens if tokens <= 16384))
    shapes = [parse_shape(key) for key in list(counts) + list(priced)]
    out = Path(args.out)
    started = start_arm("candidates", out, workspace)
    print(f"device {fingerprint.device_name} sm{fingerprint.sm_count} torch {fingerprint.torch_version}")
    print(f"cuBLASLt {fingerprint.cublaslt_version}, workspace {workspace} bytes, {len(shapes)} shapes")
    print("S6_DESCRIPTOR " + json.dumps(_descriptor(shapes[0]), sort_keys=True), flush=True)
    results = []
    for index, shape in enumerate(shapes, 1):
        try:
            result = sweep_shape(shape, workspace, args.limit, args.min_gain)
        except cublaslt_gemm.CublasLtError as exc:
            # Anything cuBLASLt refuses before the heuristic, a descriptor or a workspace it will not take, is this
            # shape's verdict too: one shape never costs the other 104 their measurement.
            report_line(
                "S6_REFUSED ", {"shape": shape.key, "stage": "sweep", "reason": str(exc), "elapsed_s": elapsed_s()}
            )
            result = refused_result(shape, str(exc), measure_stock(shape))
        results.append(result)
        print(
            f"[{index}/{len(shapes)}] {result['key']:<24} stock {result['stock_us']:8.1f} us"
            f" gain {100 * result['gain']:6.2f}%{' kept' if result['kept'] else ''}",
            flush=True,
        )
    report = _report(results, counts, gemm_plans.tokens_per_shape(args.tokens), workspace)
    report["startup_s"] = started
    report["gpu"] = gpu_identity()
    table = build_table(fingerprint, results)
    out.mkdir(parents=True, exist_ok=True)
    (out / "table.json").write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out / "shapes.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (out / "stock.json").write_text(
        json.dumps({result["key"]: result["stock_us"] for result in results}, indent=2) + "\n", encoding="utf-8"
    )
    print()
    for line in report["lines"]:
        print(line)
    print()
    for line in report["per_point"]:
        print(line)
    refused = [result["key"] for result in results if result.get("refused")]
    print(f"\n{report['kept']} of {report['shapes']} shapes kept, {report['gemm_share_note']}")
    if refused:
        print(
            f"{len(refused)} shapes had no heuristic candidate: {', '.join(refused[:5])}"
            f"{' and more' if len(refused) > 5 else ''}"
        )
    print(f"table {out / 'table.json'}, report {out / 'report.json'}")
    return 0


def run_stock(args: argparse.Namespace) -> int:
    """torch's own time for every shape under this process's workspace, which is what a workspace A/B compares."""
    if not torch.cuda.is_available():
        print("no CUDA device: the sweep needs the row's GPU", file=sys.stderr)
        return 2
    counts = gemm_plans.inventory(args.tokens)
    priced = gemm_plans.priced_only(tuple(tokens for tokens in args.tokens if tokens <= 16384))
    out = Path(args.out)
    started = start_arm(f"stock-w{arm_workspace_bytes(args) // 1024}k", out, arm_workspace_bytes(args))
    measured = {}
    for key in list(counts) + list(priced):
        measured[key] = measure_stock(parse_shape(key))
        report_line(
            "S6_STOCK ",
            {"shape": key, "us": round(measured[key], 3), "elapsed_s": elapsed_s()},
        )
    out.mkdir(parents=True, exist_ok=True)
    (out / "stock.json").write_text(json.dumps(measured, indent=2) + "\n", encoding="utf-8")
    print(f"{len(measured)} shapes timed with torch, stock.json in {out}, {started:.1f} s before the first shape")
    return 0


def run_summary(args: argparse.Namespace) -> int:
    """One machine-readable line for the job's ledger: what the table kept, on which card, and what it claims per
    point, so the orchestrator reads the verdict without opening the report."""
    out = Path(args.out)
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    table = json.loads((out / "table.json").read_text(encoding="utf-8"))
    fingerprint = dict(table.get("fingerprint", {}))
    payload = {
        "tuned": bool(table.get("tuned")),
        "entries": len(dict(table.get("entries", {}))),
        "shapes": report["shapes"],
        "kept": report["kept"],
        "saved_ms_per_step": round(report["saved_us_per_step"] / 1000.0, 2),
        "saved_ms_by_point": {tokens: round(us / 1000.0, 2) for tokens, us in report["saved_us_by_point"].items()},
        "workspace_bytes": report["workspace_bytes"],
        "device": fingerprint.get("device_name"),
        "sm_count": fingerprint.get("sm_count"),
        "cublaslt_version": fingerprint.get("cublaslt_version"),
    }
    print("S6_GEMM_PLANS " + json.dumps(payload, sort_keys=True))
    return 0


def run_compare(args: argparse.Namespace) -> int:
    """Which shapes a larger cuBLASLt workspace alone moved, and by how much."""
    left = json.loads((Path(args.left) / "stock.json").read_text(encoding="utf-8"))
    right = json.loads((Path(args.right) / "stock.json").read_text(encoding="utf-8"))
    print(f"{'shape':<24} {'left us':>10} {'right us':>10} {'moved':>8}")
    moved = 0
    for key in sorted(set(left) & set(right)):
        change = (left[key] - right[key]) / left[key]
        moved += abs(change) >= 0.005
        print(f"{key:<24} {left[key]:10.1f} {right[key]:10.1f} {100 * change:7.2f}%")
    print(f"\n{moved} of {len(set(left) & set(right))} shapes move by 0.5 percent or more")
    return 0


class _SelftestAttention(nn.Module):
    """Qwen3's four attention projections at a width a CPU host runs in milliseconds."""

    def __init__(self, hidden: int):
        super().__init__()
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)


class _SelftestMlp(nn.Module):
    """Qwen3's three MLP projections, the same way."""

    def __init__(self, hidden: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, hidden, bias=False)
        self.up_proj = nn.Linear(hidden, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, hidden, bias=False)


class _SelftestLayer(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.self_attn = _SelftestAttention(hidden)
        self.mlp = _SelftestMlp(hidden)


class _SelftestModel(nn.Module):
    """A two-attribute stand-in for the row's model: the projection names the installer walks, and the family the
    entry point checks. It holds no weights of the real model, so it costs nothing to build on the job's node."""

    config: Any
    layers: nn.ModuleList

    def __init__(self, hidden: int = 8, layers: int = 1):
        super().__init__()
        self.config = type("Config", (), {"model_type": "qwen3"})()
        self.layers = nn.ModuleList([_SelftestLayer(hidden) for _ in range(layers)])

    def get_decoder(self) -> _SelftestModel:
        return self


def _selftest_table(hidden: int) -> gemm_plans.PlanTable:
    """One entry for the stand-in's own geometry, usable on whatever machine this runs: the selftest proves the install
    path executes, and leaves the shipped table's verdict to the ``shipped_*`` fields beside it."""
    key = gemm_plans.plan_key("N", "T", hidden, hidden, hidden)
    entry = gemm_plans.PlanEntry(key=key, algo=tuple(range(1, 9)), us=1.0, stock_us=2.0, max_rel_err=1e-4)
    live = gemm_plans.observed_fingerprint(1024 * 1024)
    fingerprint = (
        live
        if live is not None
        else gemm_plans.DeviceFingerprint(
            torch_version=torch.__version__,
            cuda_version=torch.version.cuda,
            cublaslt_version=cublaslt_gemm.version() or 0,
            device_name="no cuda device",
            capability=(0, 0),
            sm_count=0,
            dtype="bfloat16",
            workspace_bytes=1024 * 1024,
        )
    )
    return gemm_plans.PlanTable(entries={key: entry}, fingerprint=fingerprint, usable=True, reason="")


def run_selftest(args: argparse.Namespace) -> int:
    """The pre flight's positive line about the configuration the job reads, runnable on a host without a GPU: read the
    table the training entry reads, time the read and the install, and print both with the shipped verdict. A job that
    stops after this line has spent seconds, not minutes, on a configuration that would have converted nothing."""
    started = time.perf_counter()
    shipped = gemm_plans.load_plan_table()
    load_ms = round(1e3 * (time.perf_counter() - started), 3)
    hidden, layers = 8, 1
    stub = _SelftestModel(hidden=hidden, layers=layers)
    installing = time.perf_counter()
    converted = install_qwen3_gemm_plans(cast(Any, stub), table=_selftest_table(hidden))
    install_ms = round(1e3 * (time.perf_counter() - installing), 3)
    expected = layers * (len(ATTENTION_PROJECTIONS) + len(MLP_PROJECTIONS))
    report_line(
        "S6_SELFTEST ",
        {
            "shipped_usable": shipped.usable,
            "shipped_reason": shipped.reason,
            "shipped_entries": len(shipped.entries),
            "shipped_summary": shipped.summary(),
            "converted": converted,
            "expected_converted": expected,
            "workspace_env": os.environ.get(gemm_plans.WORKSPACE_ENV),
            "workspace_env_bytes": gemm_plans.workspace_env_bytes(os.environ.get(gemm_plans.WORKSPACE_ENV)),
            "cublaslt_available": cublaslt_gemm.available(),
            "cublaslt_version": cublaslt_gemm.version(),
            "gpu": gpu_identity(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "load_ms": load_ms,
            "install_ms": install_ms,
            "elapsed_s": elapsed_s(),
        },
    )
    if converted != expected:
        print(f"the installer converted {converted} projections, not the {expected} it walks", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", default="/tmp/s6-gemm-plans", help="directory for the table, the report and the shapes"
    )
    parser.add_argument(
        "--mode",
        choices=("table", "stock", "compare", "matrix", "workspaces", "summary", "selftest"),
        default="table",
    )
    parser.add_argument("--workspace-bytes", type=int, default=33554432)
    parser.add_argument("--limit", type=int, default=8, help="heuristic candidates to time per shape")
    parser.add_argument("--min-gain", type=float, default=0.005, help="per-shape gain a kept entry must clear")
    parser.add_argument("--tokens", type=int, nargs="+", default=list(gemm_plans.QWEN3_4B_TOKENS_PER_STEP))
    parser.add_argument("--left", default="/tmp/s6-gemm-plans/workspace-stock")
    parser.add_argument("--right", default="/tmp/s6-gemm-plans/workspace-tuned")
    args = parser.parse_args(argv)
    if args.mode == "stock":
        return run_stock(args)
    if args.mode == "compare":
        return run_compare(args)
    if args.mode == "workspaces":
        return run_workspaces(args)
    if args.mode == "matrix":
        return run_matrix(args)
    if args.mode == "summary":
        return run_summary(args)
    if args.mode == "selftest":
        return run_selftest(args)
    return run_table(args)


if __name__ == "__main__":
    raise SystemExit(main())
