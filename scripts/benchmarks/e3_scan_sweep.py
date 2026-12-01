"""Measure Nemotron Lightning scan time on the reference row's sequence lengths."""

import argparse
import gc
import json
import os
import statistics
from typing import TypedDict

import torch
import triton

from halo.kernels.mamba2_triton import mamba2_scan
from tests.common.nemotron_scan_oracle import grouped_chunk_scan
from tests.gpu.kernels.test_mamba2_triton import _LIMIT, _inputs

_LENGTHS = (1024, 2048, 4096, 8192, 16384, 32768)
_MAX_BATCH_TOKENS = 49152
_MEMORY_FRACTION = 0.80


class ScanTiming(TypedDict):
    forward: list[float]
    backward: list[float]
    total: list[float]
    allocated_mib: float
    reserved_mib: float


def einsum(x, dt, A, B, C, D, bias, softplus, limits):
    return grouped_chunk_scan(x, dt, A, B, C, 128, D, bias, None, softplus, limits)


def emit(**data):
    print(json.dumps(data), flush=True)


def measure(scan, batch, length, warmups, samples) -> ScanTiming:
    inputs, _ = _inputs("cuda", batch, length, False)
    values = tuple(t.detach().requires_grad_() for t in inputs.values())
    torch.manual_seed(20261201)
    dy = torch.randn_like(values[0], dtype=torch.float32)
    start, middle, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    wall = {"forward": [], "backward": [], "total": []}
    torch.cuda.reset_peak_memory_stats()
    for step in range(warmups + samples):
        start.record()
        y, _ = scan(*values, True, _LIMIT)
        middle.record()
        grads = torch.autograd.grad(y, values, dy)
        end.record()
        end.synchronize()
        if step >= warmups:
            wall["forward"].append(start.elapsed_time(middle))
            wall["backward"].append(middle.elapsed_time(end))
            wall["total"].append(start.elapsed_time(end))
        del y, grads
    result = {key: [statistics.median(times), min(times), max(times)] for key, times in wall.items()}
    return {
        "forward": result["forward"],
        "backward": result["backward"],
        "total": result["total"],
        "allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
    }


def attempt(name, scan, batch, length, probe=False):
    try:
        result = measure(scan, batch, length, 0 if probe else 3, 1 if probe else 7)
    except torch.cuda.OutOfMemoryError:
        result = {"oom": True}
    gc.collect()
    torch.cuda.empty_cache()
    emit(arm=name, batch=batch, length=length, probe=probe, **result)
    return not result.get("oom", False)


def find_max(name, scan, length, cap):
    if cap == 1:
        return 1
    if attempt(name, scan, cap, length, probe=True) and attempt(name, scan, cap, length):
        return cap
    lo, hi = 1, cap + 1
    while hi - lo > 1:
        batch = (lo + hi) // 2
        if attempt(name, scan, batch, length, probe=True):
            lo = batch
        else:
            hi = batch
    if lo > 1:
        for batch in range(lo, 1, -1):
            if attempt(name, scan, batch, length):
                return batch
    return 1


def sweep(length):
    arms = {"einsum": einsum, "E3": mamba2_scan}
    cap = _MAX_BATCH_TOKENS // length
    available, total = torch.cuda.mem_get_info()
    emit(
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        triton=triton.__version__,
        available_mib=available / 2**20,
        total_mib=total / 2**20,
        length=length,
        cap=cap,
        allocator=os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        memory_fraction=_MEMORY_FRACTION,
    )
    if available < total * (_MEMORY_FRACTION + 0.01):
        raise SystemExit("GPU free memory below the allocator budget plus 1% headroom")
    maxima = {name: 0 for name in arms}
    for name, scan in arms.items():
        if attempt(name, scan, 1, length):
            maxima[name] = find_max(name, scan, length, cap)
    common = min(maxima.values())
    for name, scan in arms.items():
        if common > 1 and common != maxima[name]:
            attempt(name, scan, common, length)
    emit(maxima=maxima, common=common, length=length)


def profile_scan():
    inputs, _ = _inputs("cuda", 1, 8192, False)
    values = tuple(t.detach().requires_grad_() for t in inputs.values())
    x, dt, decay, key, query, skip, bias = values
    dy = torch.ones_like(values[0], dtype=torch.float32)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profile:
        y, _ = mamba2_scan(x, dt, decay, key, query, skip, bias, True, _LIMIT)
        torch.autograd.grad(y, values, dy)
        torch.cuda.synchronize()
    events = sorted(profile.key_averages(), key=lambda event: event.self_device_time_total, reverse=True)
    emit(profile=[(event.key, event.count, event.self_device_time_total / 1e3) for event in events[:20]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("length", type=int, nargs="?", choices=_LENGTHS)
    length = parser.parse_args().length
    torch.set_float32_matmul_precision("highest")
    torch.cuda.memory.set_per_process_memory_fraction(_MEMORY_FRACTION)
    for point in (length,) if length is not None else _LENGTHS:
        sweep(point)
    if length is None:
        profile_scan()
