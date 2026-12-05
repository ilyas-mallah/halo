#!/usr/bin/env python
"""Host to device and device to host copy bandwidth of one GPU, alone and beside a GEMM loop.

    python scripts/profiling/pcie_overlap_probe.py --out DIR

Pinned host memory, blocks of 64 MiB to 2 GiB, on side streams while the main stream runs GEMMs (a dense 8192 cube and
the experts' ``[32768, 2304] x [2304, 2304]``, both bf16). It answers the two questions host offload of saved tensors
asks: does a copy slow the GEMM beside it, and does the GEMM slow the copy.

* alone: each direction by itself, then both together on two streams: GB/s of one block's copy, median of several;
* overlapped: the GEMM loop and the copies start from one event; every ``block`` GEMMs record an event, and so does
  each side of the copy window, so the GEMM's time per block inside the window is read against its time per block
  after the window, in the same run (no drift between two runs). The copy's GB/s is its bytes over its window.

GB/s are 1e9 bytes a second. Nothing here reads a model."""

# ruff: noqa: PLC0415
from __future__ import annotations

import argparse
import statistics
import subprocess

import _diag_common as common
import torch

MIB = 2**20
SIZES_MIB = (64, 256, 1024, 2048)
DIRECTIONS = ("d2h", "h2d", "both")
GEMMS = {"dense8192": (8192, 8192, 8192), "expert": (32768, 2304, 2304)}  # (M, K, N)


def gb_per_s(nbytes: float, ms: float) -> float:
    return nbytes / 1e9 / (ms * 1e-3) if ms > 0 else float("nan")


def plan_overlap(
    copy_ms: float, gemm_ms: float, window_share: float = 0.5, tail_share: float = 0.5, min_ms: float = 300.0
) -> dict:
    """How many copies and GEMM blocks one overlapped reading issues: the copies fill about ``window_share`` of a GEMM
    loop that lasts at least ``min_ms`` alone, and the loop runs a further ``tail_share`` after them for the reference
    blocks. Counts are at least 2 copies and 4 blocks."""
    loop_ms = max(min_ms, 4.0 * copy_ms)
    copies = max(2, int(window_share * loop_ms / max(copy_ms, 1e-6)))
    window_ms = copies * copy_ms
    blocks = max(4, int((window_ms * (1.0 + tail_share / window_share)) / max(gemm_ms, 1e-6)))
    return {"copies": copies, "blocks": blocks}


def window_slowdown(block_edges_ms: list[float], window: tuple[float, float]) -> dict:
    """The GEMM's time per block inside the copy window over its time per block after the window.

    ``block_edges_ms`` are the times (from the common start) the blocks ended at, starting with the loop's own start;
    ``window`` is (copy start, copy end) on the same clock. A block counts inside when it lies wholly in the window and
    as reference when it starts at or after the window's end. None when either set is empty."""
    inside, after = [], []
    for begin, end in zip(block_edges_ms, block_edges_ms[1:], strict=False):
        if begin >= window[0] and end <= window[1]:
            inside.append(end - begin)
        elif begin >= window[1]:
            after.append(end - begin)
    if not inside or not after:
        return {"slowdown": None, "inside_blocks": len(inside), "after_blocks": len(after)}
    return {
        "slowdown": statistics.mean(inside) / statistics.mean(after),
        "inside_ms_per_block": statistics.mean(inside),
        "after_ms_per_block": statistics.mean(after),
        "inside_blocks": len(inside),
        "after_blocks": len(after),
    }


def link_info() -> dict:
    """The PCIe link the driver reports for GPU 0, and the card's name."""
    query = "name,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max"
    try:
        text = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        ).stdout  # noqa: E501
        return dict(
            zip(query.split(","), [part.strip() for part in text.strip().splitlines()[0].split(",")], strict=False)
        )
    except Exception as error:  # noqa: BLE001
        return {"error": repr(error)}


class Copier:
    """Pinned host blocks and device blocks of one size, and the copies between them on a side stream."""

    def __init__(self, nbytes: int, directions: str) -> None:
        self.nbytes = nbytes
        self.dirs = ("d2h", "h2d") if directions == "both" else (directions,)
        self.device = {d: torch.empty(nbytes, dtype=torch.uint8, device="cuda") for d in self.dirs}
        self.host = {d: torch.empty(nbytes, dtype=torch.uint8, pin_memory=True) for d in self.dirs}
        self.streams = {d: torch.cuda.Stream() for d in self.dirs}
        for d in self.dirs:
            self.device[d].fill_(1)
            self.host[d].fill_(2)

    def issue(self, direction: str) -> None:
        with torch.cuda.stream(self.streams[direction]):
            if direction == "d2h":
                self.host[direction].copy_(self.device[direction], non_blocking=True)
            else:
                self.device[direction].copy_(self.host[direction], non_blocking=True)

    def total_bytes(self, copies: int) -> int:
        return self.nbytes * copies * len(self.dirs)


_COPIERS: dict[tuple[int, str], Copier] = {}


def copier_for(nbytes: int, directions: str) -> Copier:
    """One Copier per size and direction, kept so a 2 GiB pinned block is allocated once; a size change frees the rest."""
    key = (nbytes, directions)
    if key not in _COPIERS:
        for old in [k for k in _COPIERS if k[0] != nbytes]:
            del _COPIERS[old]
        _COPIERS[key] = Copier(nbytes, directions)
    return _COPIERS[key]


def copy_alone(nbytes: int, directions: str, repeats: int) -> dict:
    """GB/s of one block's copy (summed over the two directions of ``both``), the median of ``repeats`` timed copies."""
    copier = copier_for(nbytes, directions)
    for _ in range(2):
        for d in copier.dirs:
            copier.issue(d)
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start.record()
        for d in copier.dirs:
            copier.streams[d].wait_event(start)
            copier.issue(d)
        done = []
        for d in copier.dirs:
            event = torch.cuda.Event(enable_timing=True)
            event.record(copier.streams[d])
            done.append(event)
        torch.cuda.synchronize()
        samples.append(max(start.elapsed_time(event) for event in done))
    median = statistics.median(samples)
    return {
        "ms": median,
        "gb_s": gb_per_s(copier.total_bytes(1), median),
        "min_ms": min(samples),
        "max_ms": max(samples),
    }


def gemm_call(kind: str):
    m, k, n = GEMMS[kind]
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    return (lambda: torch.matmul(a, b, out=out)), 2.0 * m * k * n


def gemm_alone(kind: str, count: int = 40) -> dict:
    call, flop = gemm_call(kind)
    summary = common.time_cuda(lambda: [call() for _ in range(count)], 5, warmup=2)
    each = summary["median"] / count
    return {"ms_each": each, "tflops": flop / (each * 1e9), "spread": summary["spread"]}


def overlapped(kind: str, nbytes: int, directions: str, copy_ms: float, gemm_ms: float) -> dict:
    """One overlapped reading: the GEMM blocks and the copies start from one event."""
    plan = plan_overlap(copy_ms, gemm_ms * 8)  # a block is 8 GEMMs
    call, flop = gemm_call(kind)
    copier = copier_for(nbytes, directions)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    block_events = [torch.cuda.Event(enable_timing=True) for _ in range(plan["blocks"])]
    copy_begin = {d: torch.cuda.Event(enable_timing=True) for d in copier.dirs}
    copy_end = {d: torch.cuda.Event(enable_timing=True) for d in copier.dirs}
    start.record()
    for d in copier.dirs:
        copier.streams[d].wait_event(start)
        copy_begin[d].record(copier.streams[d])
        for _ in range(plan["copies"]):
            copier.issue(d)
        copy_end[d].record(copier.streams[d])
    for event in block_events:
        for _ in range(8):
            call()
        event.record()
    torch.cuda.synchronize()
    edges = [0.0] + [start.elapsed_time(event) for event in block_events]
    window = (
        min(start.elapsed_time(e) for e in copy_begin.values()),
        max(start.elapsed_time(e) for e in copy_end.values()),
    )
    seconds = (window[1] - window[0]) * 1e-3
    result = {
        "gemm": kind,
        "block_mib": nbytes // MIB,
        "directions": directions,
        "copies": plan["copies"],
        "gemm_blocks": plan["blocks"],
        "copy_window_ms": window[1] - window[0],
        "copy_gb_s": copier.total_bytes(plan["copies"]) / 1e9 / seconds if seconds > 0 else float("nan"),
        **window_slowdown(edges, window),
    }
    inside = result.get("inside_ms_per_block")
    if inside:
        result["gemm_tflops_inside"] = 8 * flop / (inside * 1e9)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", help="directory the JSON goes to")
    parser.add_argument(
        "--size-mib", type=int, action="append", help="a block size in MiB (default 64, 256, 1024, 2048)"
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--budget-s", type=float, default=180.0)
    parser.add_argument("--no-smoke", action="store_true", help="skip the tiny-shape run that comes first")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        print("This probe times CUDA copies: run it on a GPU machine.")
        return 1
    if not args.no_smoke:  # 8 MiB blocks, both GEMMs and every direction first, so a bug fails in seconds
        try:
            for kind in GEMMS:
                reference = gemm_alone(kind, count=4)
                for directions in DIRECTIONS:
                    mine = copy_alone(8 * MIB, directions, 2)
                    overlapped(kind, 8 * MIB, directions, mine["ms"], reference["ms_each"])
        except Exception as error:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            print(f"SMOKE_FAIL pcie: {type(error).__name__}: {error}"[:600], flush=True)
            return 3
        _COPIERS.clear()
        torch.cuda.empty_cache()
        print("SMOKE_OK pcie", flush=True)
    clock = common.Clock(args.budget_s)
    sizes = tuple(args.size_mib) if args.size_mib else SIZES_MIB
    report = common.Report(args.out, "pcie", {"link": link_info(), "torch": torch.__version__, "sizes_mib": sizes})
    alone: dict[tuple[int, str], dict] = {}
    for size in sizes:
        for directions in DIRECTIONS:
            if not clock.has(10):
                report.error(f"alone/{size}/{directions}", RuntimeError("skipped, the probe's budget is spent"))
                continue
            try:
                alone[(size, directions)] = copy_alone(size * MIB, directions, args.repeats)
                report.row("COPY_ALONE", {"block_mib": size, "directions": directions, **alone[(size, directions)]})
            except Exception as error:  # noqa: BLE001
                report.error(f"alone/{size}/{directions}", error)
    gemm_ref = {}
    for kind in GEMMS:
        try:
            gemm_ref[kind] = gemm_alone(kind)
            report.row("GEMM_ALONE", {"gemm": kind, **gemm_ref[kind]})
        except Exception as error:  # noqa: BLE001
            report.error(f"gemm/{kind}", error)
    for kind, reference in gemm_ref.items():
        for size in sizes:
            for directions in DIRECTIONS:
                if (size, directions) not in alone:
                    continue
                if not clock.has(15):
                    report.error(
                        f"overlap/{kind}/{size}/{directions}", RuntimeError("skipped, the probe's budget is spent")
                    )
                    continue
                try:
                    row = overlapped(
                        kind, size * MIB, directions, alone[(size, directions)]["ms"], reference["ms_each"]
                    )
                    row["copy_gb_s_alone"] = alone[(size, directions)]["gb_s"]
                    row["copy_ratio_vs_alone"] = row["copy_gb_s"] / row["copy_gb_s_alone"]
                    report.row("OVERLAP", row)
                except Exception as error:  # noqa: BLE001
                    report.error(f"overlap/{kind}/{size}/{directions}", error)
    report.set("seconds", clock.spent())
    report.finish("DIAG_PCIE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
