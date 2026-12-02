"""``HALO_LOAD_PROBE=1`` splits a lazy load's wall time into its parts: the meta shell build, the checkpoint reads, and
the dtype cast plus assign. Each rank logs one line and writes ``load-rank<N>.json`` to ``HALO_ARM_OUT`` (a measurement
instrument, off unless the env is set)."""

from __future__ import annotations

import json
import logging
import os
import resource
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

PROBE_ENV = "HALO_LOAD_PROBE"
_seconds: dict[str, float] = defaultdict(float)
_calls: dict[str, int] = defaultdict(int)
_start: dict[str, float] = {}


def enabled() -> bool:
    return os.environ.get(PROBE_ENV) == "1"


def _proc_io() -> dict[str, int]:
    fields = {}
    try:
        for line in Path("/proc/self/io").read_text().splitlines():
            key, value = line.split(":")
            fields[key] = int(value)
    except OSError:
        pass
    return fields


def _counters() -> dict[str, float]:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return {"minflt": usage.ru_minflt, "majflt": usage.ru_majflt, **_proc_io()}


@contextmanager
def part(name: str):
    """Time one part of the load; the GPU is synchronized at both ends so a copy is charged to the part that issued it."""
    if not enabled():
        yield
        return
    if not _start:
        _start.update(_counters(), wall=time.perf_counter())
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        yield
    finally:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        _seconds[name] += time.perf_counter() - t0
        _calls[name] += 1


def finish() -> None:
    """Log and write the split once the stream has ended, then reset."""
    if not enabled() or not _start:
        return
    rank = int(os.environ.get("RANK", "0"))
    now = _counters()
    delta = {k: now[k] - _start[k] for k in now if k in _start}
    record = {
        "rank": rank,
        "seconds": dict(_seconds),
        "calls": dict(_calls),
        "span_s": time.perf_counter() - _start["wall"],
        "process": delta,
    }
    logger.info(f"[load_probe] {json.dumps(record)}")
    if out := os.environ.get("HALO_ARM_OUT"):
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / f"load-rank{rank}.json").write_text(json.dumps(record, indent=1))
    _seconds.clear()
    _calls.clear()
    _start.clear()
