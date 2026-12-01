#!/usr/bin/env python
"""Nemotron-H's Mamba scan at Lightning's per layer shapes: the float64 checks of the Triton scan, then forward and
forward plus backward time of the einsum oracle, the FLA scan and the Triton scan over the 12 sweep points.
Takes no arguments, prints its table."""

import functools
import itertools
import statistics
import traceback

import torch
from torch.profiler import ProfilerActivity, profile

import halo.kernels.mamba2_scan as fla_scan
import halo.kernels.mamba2_ssd as triton_scan
from tests.common.nemotron_scan_oracle import grouped_chunk_scan
from tests.gpu.kernels import test_mamba2_scan as float64_checks

_HEADS, _GROUPS, _HEAD_DIM, _STATE, _CHUNK = 64, 8, 64, 128, 128
_LIMIT = (0.0, float("inf"))
_SEQUENCE_LENGTHS = (1024, 2048, 4096, 8192, 16384, 32768)
_BATCH_TOKEN_CAP = 49152
_REPEATS = 9
_KERNELS = {
    "scores": "_group_scores_kernel",
    "state_forward": "_state_forward_kernel",
    "scan_forward": "_scan_forward_kernel",
    "state_backward": "_state_backward_kernel",
    "head_backward": "_head_backward_kernel",
    "group_backward": "_group_backward_kernel",
}


def _inputs(device, rows: int, length: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator(device=device).manual_seed(0)

    def normal(*shape):
        return torch.randn(*shape, generator=generator, device=device)

    values = {
        "hidden_states": normal(rows, length, _HEADS, _HEAD_DIM).bfloat16(),
        "dt": (0.1 * normal(rows, length, _HEADS)).bfloat16(),
        "B": normal(rows, length, _GROUPS, _STATE).bfloat16(),
        "C": normal(rows, length, _GROUPS, _STATE).bfloat16(),
        "A_log": torch.empty(_HEADS, device=device).uniform_(0, 2.7, generator=generator),
        "D": torch.ones(_HEADS, device=device),
        "dt_bias": torch.full((_HEADS,), -2.0, device=device),
    }
    return {name: tensor.requires_grad_() for name, tensor in values.items()}


def _einsum(v):
    A = -torch.exp(v["A_log"])
    return grouped_chunk_scan(
        v["hidden_states"], v["dt"], A, v["B"], v["C"], _CHUNK, v["D"], v["dt_bias"], None, True, _LIMIT
    )[0]


def _fused(module, v):
    A = -torch.exp(v["A_log"])
    return module.mamba2_scan(v["hidden_states"], v["dt"], A, v["B"], v["C"], v["D"], v["dt_bias"], True, _LIMIT)[0]


_IMPLEMENTATIONS = {
    "einsum": _einsum,
    "fla": functools.partial(_fused, fla_scan),
    "triton": functools.partial(_fused, triton_scan),
}


def _milliseconds(step) -> tuple[float, float]:
    """Median and spread (max minus min) of ``_REPEATS`` timed calls after three warm-ups."""
    times = []
    for index in range(3 + _REPEATS):
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        step()
        stop.record()
        torch.cuda.synchronize()
        if index >= 3:
            times.append(start.elapsed_time(stop))
    return statistics.median(times), max(times) - min(times)


def _time_point(device, rows: int, length: int) -> dict[str, str]:
    row = {}
    for name, scan in _IMPLEMENTATIONS.items():
        try:
            values = _inputs(device, rows, length)
            weights = torch.randn_like(scan(values))

            def forward(scan=scan, values=values):
                with torch.no_grad():
                    scan(values)

            def both(scan=scan, values=values, weights=weights):
                for tensor in values.values():
                    tensor.grad = None
                scan(values).backward(weights)

            torch.cuda.reset_peak_memory_stats()
            fwd, fwd_spread = _milliseconds(forward)
            total, total_spread = _milliseconds(both)
            peak = torch.cuda.max_memory_allocated() / 2**30
            row[name] = (
                f"fwd {fwd:7.2f}+-{fwd_spread:5.2f}  fwd+bwd {total:8.2f}+-{total_spread:6.2f} ms  peak {peak:5.1f} GiB"
            )
        except torch.OutOfMemoryError:
            row[name] = "out of memory"
        except Exception as error:
            row[name] = f"failed: {type(error).__name__}: {error}"
        finally:
            values = weights = None
            torch.cuda.empty_cache()
    return row


def _run_checks(device) -> None:
    float64_checks.mamba2_scan = triton_scan.mamba2_scan
    checks = {
        "init_ranges": functools.partial(
            float64_checks._check_against_float64, device, float64_checks._ROW_TOKENS, (1, 16), (1e-3, 1e-1), 0.1
        ),
        "fast_decay": functools.partial(
            float64_checks._check_against_float64, device, float64_checks._STRESS_TOKENS, (16, 16), (0.1, 0.1), 0.0
        ),
        "carried_state": functools.partial(float64_checks._check_carried_state, device),
    }
    for name, rows in float64_checks._PACKED_ROWS.items():
        checks[f"packed_{name}"] = functools.partial(float64_checks._check_packed_row, device, rows)
    for name, check in checks.items():
        try:
            check()
            print(f"CHECK PASS {name}", flush=True)
        except Exception:
            traceback.print_exc()
            print(f"CHECK FAIL {name}", flush=True)


def _microseconds(step, kernel: str) -> float:
    for _ in range(2):
        step()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as profiled:
        for _ in range(3):
            step()
        torch.cuda.synchronize()
    return next(e.device_time_total / e.count for e in profiled.key_averages() if e.key == kernel)


def _tune(device) -> None:
    """Each kernel's launch configuration, one kernel at a time, at the 8,192 token point."""
    values = _inputs(device, 1, 8192)
    weights = torch.randn_like(_IMPLEMENTATIONS["triton"](values))

    def step():
        for tensor in values.values():
            tensor.grad = None
        _IMPLEMENTATIONS["triton"](values).backward(weights)

    for name, kernel in _KERNELS.items():
        timings = {}
        for warps, stages in itertools.product((4, 8), (1, 2, 3, 4)):
            triton_scan._LAUNCH[name] = {"num_warps": warps, "num_stages": stages}
            try:
                timings[warps, stages] = _microseconds(step, kernel)
            except Exception as error:
                timings[warps, stages] = float("inf")
                print(f"TUNE {name} warps {warps} stages {stages}: {type(error).__name__}", flush=True)
        for (warps, stages), micro in sorted(timings.items(), key=lambda item: item[1])[:4]:
            print(f"TUNE {name:15s} warps {warps} stages {stages}: {micro:9.1f} us", flush=True)
        warps, stages = min(timings, key=timings.get)
        triton_scan._LAUNCH[name] = {"num_warps": warps, "num_stages": stages}


def main() -> None:
    device = torch.device("cuda")
    print(torch.cuda.get_device_name(), flush=True)
    _run_checks(device)
    _tune(device)
    for length in _SEQUENCE_LENGTHS:
        for rows in dict.fromkeys((1, _BATCH_TOKEN_CAP // length)):
            for name, line in _time_point(device, rows, length).items():
                print(f"{rows:3d} x {length:5d}  {name:7s} {line}", flush=True)


if __name__ == "__main__":
    main()
