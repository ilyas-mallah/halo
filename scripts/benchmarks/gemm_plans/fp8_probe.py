"""Four probes of the FP8 plan table that the sweep does not make: ``bringup``, a seconds-long check that the binding
runs an E4M3 product and applies both tensor scales; ``confirm``, which re-times each shape's best algorithms against
torch's, interleaved and each launch on a cold L2, because one process's median of five launches moved a shape's stock
time by 12 percent between two passes and warm operands flatter the gains; ``host``, what a product costs the host
through torch and through the table; and ``layers``, decoder blocks of ``FP8Linear`` run
forward and backward with the table off and on, the nearest thing to the row's FP8 slice a probe can time."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.kernels import cublaslt_gemm, gemm_plans
from halo.kernels.lowp import fp8_gemm_plans
from halo.kernels.lowp.fp8_linear import FP8Linear
from scripts.benchmarks.gemm_plans.sweep import (
    _report,
    build_table,
    elapsed_s,
    gpu_identity,
    inventories,
    make_operands,
    parse_shape,
    report_line,
    settings_or_error,
    start_arm,
    step_ms,
    worst_relative_error,
)

# Products small enough to run in a second and different enough to catch a wrong geometry: a narrow output, and the
# widest decoder input.
BRINGUP_SHAPES = ("NT|2048|1024|2560", "NT|4096|9728|2560")
BRINGUP_WORKSPACE_BYTES = 32 * 1024 * 1024
# A product that reuses one operand's scale for the other must move by at least this, or the check could not have
# seen a scale pointer the library ignores.
SCALE_DETECTION = 0.25
# The decoder's own widths, and how many blocks one probe iteration chains.
HIDDEN, QUERY, KEY_VALUE, INTERMEDIATE = 2560, 4096, 1024, 9728
BLOCKS = 6
# A confirmed entry beats torch's median by this much, and in this share of the interleaved rounds.
CONFIRM_MIN_GAIN = 0.015
CONFIRM_MIN_WIN_RATE = 0.7
# The table's launch costs the host about 4 microseconds more than torch's own call (S6_HOST: 18 to 21 against 15 to
# 17), so a product that saves less than twice that cannot win on a step the host bounds.
CONFIRM_MIN_SAVING_US = 8.0
# Larger than the card's 50 MB L2, so a write over it leaves nothing of the previous launch behind.
COLD_FLUSH_BYTES = 256 * 1024 * 1024
STEP_BLOCKS = gemm_plans.QWEN3_4B_FP8_LAYERS


def relative_difference(value: torch.Tensor, reference: torch.Tensor) -> float:
    """The L2 distance of two tensors over the reference's norm, the scale-free number a loss check cares about."""
    return float((value.float() - reference.float()).norm() / reference.float().norm().clamp_min(1e-30))


def run_bringup(args: argparse.Namespace) -> int:
    """For each shape, run the heuristic's first candidates through the binding against torch's own scaled matmul at the
    same scales, and once with the first operand's scale on both: the first must agree, the second must not, since the
    two scales differ. Exits 1 on any miss, so a job stops here, before the sweep spends minutes on a binding that
    computes something else."""
    if not torch.cuda.is_available():
        print("no CUDA device: the bring-up needs the row's GPU", file=sys.stderr)
        return 2
    device = torch.device("cuda")
    workspace = torch.empty(BRINGUP_WORKSPACE_BYTES, dtype=torch.uint8, device=device)
    failures = 0
    for key in BRINGUP_SHAPES:
        operands = make_operands(parse_shape(key), gemm_plans.FP8_DTYPE, device)
        reference = operands.stock().clone()
        row: dict = {"shape": key, "descriptor": cublaslt_gemm.descriptor_report(operands.call)}
        candidates = cublaslt_gemm.enumerate_candidates(operands.call, BRINGUP_WORKSPACE_BYTES, limit=2)
        row["candidates"] = len(candidates)
        if not candidates:
            failures += 1
        for index, candidate in enumerate(candidates):
            cublaslt_gemm.run(operands.call, candidate.algo, workspace.data_ptr(), workspace.numel())
            torch.cuda.synchronize()
            error = worst_relative_error(operands.out, reference)
            reused = replace(operands.call, scale_b=operands.call.scale_a)
            cublaslt_gemm.run(reused, candidate.algo, workspace.data_ptr(), workspace.numel())
            torch.cuda.synchronize()
            reuse_error = worst_relative_error(operands.out, reference)
            row[f"candidate_{index}"] = {
                "error_vs_torch": error,
                "error_with_one_scale_reused": reuse_error,
                "settings": settings_or_error(candidate.algo),
            }
            failures += error > gemm_plans.FP8_NUMERIC_TOLERANCE or reuse_error < SCALE_DETECTION
        report_line("S6_BRINGUP ", {**row, "elapsed_s": elapsed_s()})
    return 1 if failures else 0


def _cold_us(launch, flush: torch.Tensor) -> float:
    """Microseconds of one launch started on a cold L2: a write over ``flush`` evicts what the last launch left, as the
    casts and weights of a step's neighbours do, which repeated launches of one shape do not."""
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    flush.zero_()
    start.record()
    launch()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1e3


def confirm_shape(entry: dict, workspace: torch.Tensor, args: argparse.Namespace) -> dict:
    """Time torch's product and the best few distinct algorithms of one shape in rounds that alternate direction, and
    keep the algorithm with the lowest median only when it beats torch's median by ``CONFIRM_MIN_GAIN`` in at least
    ``CONFIRM_MIN_WIN_RATE`` of the rounds. A winner picked out of dozens of single timings is optimistic by itself."""
    shape = parse_shape(entry["key"])
    operands = make_operands(shape, gemm_plans.FP8_DTYPE, torch.device("cuda"))
    rows = sorted(
        (row for row in entry["candidates"] if row.get("us") is not None and row.get("within_tolerance")),
        key=lambda row: row["us"],
    )
    algos: list[tuple[int, ...]] = []
    for row in rows:
        algo = tuple(int(word) for word in row["algo"])
        if algo not in algos:
            algos.append(algo)
    algos = algos[: args.top]

    def plan(algo):
        return lambda: cublaslt_gemm.run(operands.call, algo, workspace.data_ptr(), workspace.numel())

    arms = [("stock", operands.stock), *((f"plan{index}", plan(algo)) for index, algo in enumerate(algos))]
    flush = torch.empty(COLD_FLUSH_BYTES, dtype=torch.uint8, device="cuda")
    for _, launch in arms:
        launch()
    torch.cuda.synchronize()
    samples: dict[str, list[float]] = {name: [] for name, _ in arms}
    for round_index in range(args.confirm_rounds):
        for name, launch in arms if round_index % 2 == 0 else reversed(arms):
            samples[name].append(_cold_us(launch, flush))
    stock = statistics.median(samples["stock"])
    scored = []
    for index, algo in enumerate(algos):
        times = samples[f"plan{index}"]
        wins = sum(1 for plan_us, stock_us in zip(times, samples["stock"], strict=True) if plan_us < stock_us)
        scored.append((statistics.median(times), wins / len(times), algo))
    best = min(scored, key=lambda item: item[0]) if scored else None
    gain = 0.0 if best is None else (stock - best[0]) / stock
    saving_us = 0.0 if best is None else stock - best[0]
    keep = (
        best is not None
        and gain >= CONFIRM_MIN_GAIN
        and best[1] >= CONFIRM_MIN_WIN_RATE
        and saving_us >= CONFIRM_MIN_SAVING_US
    )
    report_line(
        "S6_CONFIRM ",
        {
            "shape": entry["key"],
            "stock_us": round(stock, 3),
            "best_us": None if best is None else round(best[0], 3),
            "gain": round(gain, 5),
            "win_rate": None if best is None else best[1],
            "kept": keep,
            "arms": len(arms),
            "stock_spread_us": [round(min(samples["stock"]), 2), round(max(samples["stock"]), 2)],
            "elapsed_s": elapsed_s(),
        },
    )
    previous = next((row for row in rows if best is not None and tuple(row["algo"]) == best[2]), None)
    return {
        "key": entry["key"],
        "stock_us": stock,
        "best_us": None if best is None else best[0],
        "algo": None if best is None else list(best[2]),
        "max_rel_err": None if previous is None else previous["max_rel_err"],
        "gain": gain,
        "kept": keep,
        "win_rate": None if best is None else best[1],
        "candidates": [],
        "refused": None,
    }


def run_confirm(args: argparse.Namespace) -> int:
    """Re-time the sweep's best algorithms against torch's, interleaved, and write the table of the ones that hold:
    ``confirmed/{table,report,shapes}.json`` beside the sweep's shapes. This is the table to ship."""
    if not torch.cuda.is_available():
        print("no CUDA device: the confirmation needs the row's GPU", file=sys.stderr)
        return 2
    source = Path(args.shapes)
    if not source.is_file():
        print(f"no {source}: run the sweep first", file=sys.stderr)
        return 2
    fingerprint = gemm_plans.observed_fingerprint(args.workspace_bytes, dtype=gemm_plans.FP8_DTYPE)
    if fingerprint is None:
        print("no fingerprint: the confirmation needs the row's GPU", file=sys.stderr)
        return 2
    counts, _, tokens_of = inventories(argparse.Namespace(dtype=gemm_plans.FP8_DTYPE, tokens=args.tokens))
    out = source.parent / "confirmed"
    started = start_arm("confirm", out, args.workspace_bytes)
    workspace = torch.empty(args.workspace_bytes, dtype=torch.uint8, device="cuda")
    results = [confirm_shape(entry, workspace, args) for entry in json.loads(source.read_text(encoding="utf-8"))]
    report = _report(results, counts, tokens_of, args.workspace_bytes, step_ms(gemm_plans.FP8_DTYPE))
    report["startup_s"], report["gpu"] = started, gpu_identity()
    table = build_table(fingerprint, results, sweep="scripts/benchmarks/gemm_plans/fp8_probe.py --mode confirm")
    (out / "table.json").write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out / "shapes.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("\n".join(report["lines"]), "", *report["per_point"], sep="\n")
    print(f"\n{report['kept']} of {report['shapes']} shapes confirmed, table {out / 'table.json'}")
    return 0


HOST_SHAPES = ("NT|1024|1024|2560", "NT|4096|2560|1024", "NT|16384|4096|2560")
HOST_CALLS = 500


def run_host(args: argparse.Namespace) -> int:
    """The host's cost of one product through ``torch._scaled_mm`` and through the table's launch: the time to enqueue
    ``HOST_CALLS`` of them back to back, before the device catches up, in alternating rounds. A step that issues
    hundreds of products and is host bound feels this number and not the device time a sweep measures."""
    if not torch.cuda.is_available():
        print("no CUDA device: the host probe needs the row's GPU", file=sys.stderr)
        return 2
    table = gemm_plans.load_plan_table(
        args.table,
        calls=gemm_plans.fp8_inventory(),
        tolerance=gemm_plans.FP8_NUMERIC_TOLERANCE,
        switch=gemm_plans.FP8_ENABLE_ENV,
        default_on=True,
        bound_to_env=False,
    )
    report_line("S6_HOST_TABLE ", {"summary": table.summary(), "usable": table.usable})
    if not table.usable:
        return 1
    fp8_gemm_plans.configure(table)
    for key in HOST_SHAPES:
        a8, b8, scale_a, scale_b = make_operands(parse_shape(key), gemm_plans.FP8_DTYPE, torch.device("cuda")).keep
        b = b8.t()

        def stock(a=a8, b=b, sa=scale_a, sb=scale_b):
            return torch._scaled_mm(a, b, sa, sb, out_dtype=torch.bfloat16, use_fast_accum=True)  # pyright: ignore[reportPrivateImportUsage]

        def plan(a=a8, b=b, sa=scale_a, sb=scale_b):
            return fp8_gemm_plans.planned_scaled_mm(a, b, sa, sb)

        if plan() is None:
            report_line("S6_HOST ", {"shape": key, "planned": False})
            continue
        samples: dict[str, list[float]] = {"stock": [], "plan": []}
        for round_index in range(args.rounds):
            for name, launch in (
                (("stock", stock), ("plan", plan)) if round_index % 2 == 0 else (("plan", plan), ("stock", stock))
            ):
                torch.cuda.synchronize()
                start = time.perf_counter()
                for _ in range(HOST_CALLS):
                    launch()
                samples[name].append((time.perf_counter() - start) / HOST_CALLS * 1e6)
                torch.cuda.synchronize()
        report_line(
            "S6_HOST ",
            {
                "shape": key,
                "planned": True,
                "stock_host_us": round(statistics.median(samples["stock"]), 2),
                "plan_host_us": round(statistics.median(samples["plan"]), 2),
                "samples": {name: [round(v, 2) for v in values] for name, values in samples.items()},
            },
        )
    fp8_gemm_plans.configure(None)
    return 0


class _Block(nn.Module):
    """One decoder block's seven projections in the order a forward uses them, with the residual adds and the
    activation a step would run between them, so the products are timed beside the kernels that surround them."""

    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(HIDDEN, QUERY, bias=False)
        self.k_proj = nn.Linear(HIDDEN, KEY_VALUE, bias=False)
        self.v_proj = nn.Linear(HIDDEN, KEY_VALUE, bias=False)
        self.o_proj = nn.Linear(QUERY, HIDDEN, bias=False)
        self.gate_proj = nn.Linear(HIDDEN, INTERMEDIATE, bias=False)
        self.up_proj = nn.Linear(HIDDEN, INTERMEDIATE, bias=False)
        self.down_proj = nn.Linear(INTERMEDIATE, HIDDEN, bias=False)

    def projections(self) -> list[nn.Linear]:
        return [self.q_proj, self.k_proj, self.v_proj, self.o_proj, self.gate_proj, self.up_proj, self.down_proj]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = F.rms_norm(x, (HIDDEN,))
        repeat = QUERY // KEY_VALUE
        mixed = self.q_proj(normed) + self.k_proj(normed).repeat(1, repeat) + self.v_proj(normed).repeat(1, repeat)
        hidden = x + self.o_proj(mixed)
        normed = F.rms_norm(hidden, (HIDDEN,))
        return hidden + self.down_proj(F.silu(self.gate_proj(normed)) * self.up_proj(normed))


def _blocks(device: torch.device, seed: int) -> list[_Block]:
    torch.manual_seed(seed)
    blocks = [_Block().to(device=device, dtype=torch.bfloat16) for _ in range(BLOCKS)]
    for block in blocks:
        for projection in block.projections():
            FP8Linear.convert_(projection, fp8_backward=True)
    return blocks


def _reset_scales(blocks: list[_Block]) -> None:
    """Drop every projection's delayed scale, so two runs of the same input start from the same state."""
    for block in blocks:
        for projection in block.projections():
            projection.__dict__.pop("_fp8_state", None)


def _iterate(blocks: list[_Block], tokens: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """One forward and backward through the chain on a seeded input: the output, the input gradient and the weight
    gradients, which is what a loss and an optimizer step would see."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((tokens, HIDDEN), device="cuda", dtype=torch.bfloat16, generator=generator).requires_grad_(True)
    out = x
    for block in blocks:
        out = block(out)
    gradient = torch.randn(out.shape, device="cuda", dtype=out.dtype, generator=generator)
    for block in blocks:
        for projection in block.projections():
            projection.weight.grad = None
    out.backward(gradient)
    assert x.grad is not None
    grads = [p.weight.grad for block in blocks for p in block.projections() if p.weight.grad is not None]
    return out.detach(), x.grad, grads


def _timed_step_ms(blocks: list[_Block], tokens: int, repeat: int) -> float:
    for _ in range(2):
        _iterate(blocks, tokens, seed=1)
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeat):
        _iterate(blocks, tokens, seed=1)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / repeat


def run_layers(args: argparse.Namespace) -> int:
    """Chain ``BLOCKS`` decoder blocks of ``FP8Linear`` at each token count, forward and backward, with the table off, on
    and empty (the router runs and routes nothing), interleaved. The difference per block, scaled to the row's 34 FP8
    blocks, is the slice of a step the table moves in a stream with the casts and elementwise kernels around it. Also
    prints how far the table's answer is from the stock one on identical weights and inputs."""
    if not torch.cuda.is_available():
        print("no CUDA device: the layer probe needs the row's GPU", file=sys.stderr)
        return 2
    # The workspace the table was tuned with, set before the first GEMM as the training entry sets it, so torch's own
    # fallback products run under it too.
    gemm_plans.apply_workspace_env(args.table)
    table = gemm_plans.load_plan_table(
        args.table,
        calls=gemm_plans.fp8_inventory(),
        tolerance=gemm_plans.FP8_NUMERIC_TOLERANCE,
        switch=gemm_plans.FP8_ENABLE_ENV,
        default_on=True,
        bound_to_env=False,
    )
    report_line("S6_LAYERS_TABLE ", {"summary": table.summary(), "usable": table.usable, "gpu": gpu_identity()})
    if not table.usable:
        return 1
    blocks = _blocks(torch.device("cuda"), seed=0)
    summary = {}
    for tokens in args.tokens:
        fp8_gemm_plans.configure(None)
        _reset_scales(blocks)
        stock_out, stock_dx, stock_grads = _iterate(blocks, tokens, seed=2)
        fp8_gemm_plans.configure(table)
        _reset_scales(blocks)
        plan_out, plan_dx, plan_grads = _iterate(blocks, tokens, seed=2)
        numerics = {
            "output": relative_difference(plan_out, stock_out),
            "input_gradient": relative_difference(plan_dx, stock_dx),
            "weight_gradient_worst": max(
                relative_difference(a, b) for a, b in zip(plan_grads, stock_grads, strict=True)
            ),
        }
        tables = {"stock": None, "empty": replace(table, entries={}), "plan": table}
        timings: dict[str, list[float]] = {arm: [] for arm in tables}
        for _ in range(args.rounds):
            for arm in ("stock", "empty", "plan", "plan", "empty", "stock"):
                fp8_gemm_plans.configure(tables[arm])
                timings[arm].append(_timed_step_ms(blocks, tokens, args.iterations))
        stock_ms, empty_ms, plan_ms = (statistics.median(timings[arm]) for arm in ("stock", "empty", "plan"))
        per_step = (stock_ms - plan_ms) * STEP_BLOCKS / BLOCKS
        summary[tokens] = {"stock_ms": stock_ms, "plan_ms": plan_ms, "saved_ms_per_step": per_step}
        report_line(
            "S6_LAYERS ",
            {
                "tokens": tokens,
                "blocks": BLOCKS,
                "stock_ms_per_chain": round(stock_ms, 3),
                "plan_ms_per_chain": round(plan_ms, 3),
                "empty_table_ms_per_chain": round(empty_ms, 3),
                "gain": round((stock_ms - plan_ms) / stock_ms, 5),
                "saved_ms_per_34_blocks": round(per_step, 3),
                "samples": {arm: [round(v, 3) for v in values] for arm, values in timings.items()},
                "numerics_vs_stock": numerics,
                "elapsed_s": elapsed_s(),
            },
        )
    fp8_gemm_plans.configure(None)
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / "layers.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("bringup", "confirm", "host", "layers"), required=True)
    parser.add_argument(
        "--shapes", default=None, help="confirm: the sweep's shapes.json whose best algorithms to re-time"
    )
    parser.add_argument("--workspace-bytes", type=int, default=64 * 1024 * 1024)
    parser.add_argument("--top", type=int, default=5, help="confirm: distinct algorithms re-timed per shape")
    parser.add_argument("--confirm-rounds", type=int, default=40, help="confirm: interleaved rounds per shape")
    parser.add_argument(
        "--table",
        default=str(gemm_plans.DEFAULT_FP8_TABLE),
        help="layers: the table to route from, else the shipped one",
    )
    parser.add_argument("--tokens", type=int, nargs="+", default=[4096, 8192, 16384])
    parser.add_argument("--rounds", type=int, default=6, help="layers: stock and plan arms are interleaved this often")
    parser.add_argument("--iterations", type=int, default=4, help="layers: chain passes timed per arm and round")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    return {"bringup": run_bringup, "confirm": run_confirm, "host": run_host, "layers": run_layers}[args.mode](args)


if __name__ == "__main__":
    raise SystemExit(main())
