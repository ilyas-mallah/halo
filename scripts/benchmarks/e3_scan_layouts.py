"""Compare Triton scan launch geometries and check the fastest one end to end."""

import gc
import math

import torch
from triton.compiler.errors import CompilationError
from triton.runtime.errors import OutOfResources

from halo.kernels import mamba2_triton as scan
from scripts.benchmarks.e3_scan_sweep import _LENGTHS, _MEMORY_FRACTION, emit, measure, profile_scan, sweep
from tests.gpu.kernels.test_mamba2_triton import run

_PLANS = (
    (64, 64, 32, 8, 8),
    (64, 64, 16, 8, 8),
    (64, 64, 64, 8, 8),
    (64, 32, 32, 8, 8),
    (64, 64, 32, 4, 4),
    (64, 64, 32, 8, 4),
    (32, 64, 32, 4, 4),
    (128, 64, 32, 8, 8),
)


def configure_layout(plan):
    scan._CHUNK, scan._SUMMARY_TILE, scan._CARRY_TILE, scan._OUTPUT_WARPS, scan._GRADIENT_WARPS = plan


def choose_layout():
    scores = {}
    for plan in _PLANS:
        configure_layout(plan)
        try:
            timings = [measure(scan.mamba2_scan, batch, 8192, 3, 5) for batch in (1, 6)]
        except (CompilationError, OutOfResources, torch.cuda.OutOfMemoryError) as error:
            emit(layout=plan, error=str(error))
        else:
            medians = [timing["total"][0] for timing in timings]
            scores[plan] = math.sqrt(math.prod(medians))
            emit(layout=plan, batch_1=timings[0], batch_6=timings[1])
        gc.collect()
        torch.cuda.empty_cache()
    preferred = min(scores, key=scores.__getitem__)
    emit(selected_layout=preferred)
    configure_layout(preferred)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    torch.cuda.memory.set_per_process_memory_fraction(_MEMORY_FRACTION)
    choose_layout()
    for length in _LENGTHS:
        sweep(length)
    profile_scan()
    run()
