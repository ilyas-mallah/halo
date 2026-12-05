"""Small helpers the diagnostic benches of one HF job share: a deadline, CUDA event timing, JSON output.

Not a public module: ``inkling2_diag_layer.py``, ``inkling2_diag_gemm.py``, ``pcie_overlap_probe.py`` and
``inkling2_memsnap.py`` import it from their own directory, which Python puts first on ``sys.path`` for a script."""

# ruff: noqa: PLC0415
from __future__ import annotations

import json
import math
import statistics
import time
from pathlib import Path


class Clock:
    """A wall-clock deadline: ``left()`` seconds remain of the budget a bench was given."""

    def __init__(self, budget_s: float) -> None:
        self.start = time.monotonic()
        self.end = self.start + budget_s

    def left(self) -> float:
        return self.end - time.monotonic()

    def spent(self) -> float:
        return time.monotonic() - self.start

    def has(self, seconds: float) -> bool:
        return self.left() >= seconds


def summarize(samples: list[float]) -> dict[str, float]:
    """Median, min, max and relative spread (max - min over median) of repeated readings."""
    median = statistics.median(samples)
    if not median:
        return {"median": 0.0, "min": min(samples), "max": max(samples), "spread": 0.0, "n": len(samples)}
    return {
        "median": median,
        "min": min(samples),
        "max": max(samples),
        "spread": (max(samples) - min(samples)) / median if median else math.nan,
        "n": len(samples),
    }


def time_cuda(call, repeats: int, warmup: int = 2) -> dict[str, float]:
    """CUDA-event milliseconds of ``repeats`` calls after ``warmup`` calls, each call bracketed and synchronized."""
    import torch

    if not torch.cuda.is_available():  # a CPU run of the harness checks the code path, not a time
        call()
        return summarize([0.0, 0.0])
    for _ in range(warmup):
        call()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        call()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    return summarize(samples)


def geomean(values: list[float]) -> float:
    return math.exp(sum(math.log(v) for v in values) / len(values))


class Report:
    """Result rows printed one per line as ``TAG {json}`` and rewritten into ``<out>/<name>.json`` after every row, so
    a bench the job's timeout cuts short still leaves what it measured."""

    def __init__(self, out: str | None, name: str, header: dict) -> None:
        self.path = Path(out) / f"{name}.json" if out else None
        self.data: dict = {"header": header, "rows": [], "errors": []}
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._write()

    def _write(self) -> None:
        if self.path:
            self.path.write_text(json.dumps(self.data, indent=1, default=str))

    def row(self, tag: str, row: dict) -> None:
        self.data["rows"].append(row)
        print(f"{tag} {json.dumps(row, default=str)}", flush=True)
        self._write()

    def error(self, where: str, error: BaseException) -> None:
        message = {"where": where, "error": f"{type(error).__name__}: {error}"[:600]}
        self.data["errors"].append(message)
        print(f"ERROR {json.dumps(message)}", flush=True)
        self._write()

    def set(self, key: str, value) -> None:
        self.data[key] = value
        self._write()

    def finish(self, tag: str) -> None:
        self._write()
        print(f"{tag} {json.dumps(self.data, default=str)}", flush=True)
