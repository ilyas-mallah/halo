"""The gpt-oss fit check's arithmetic: the plane the fused head does not build, the row's growth of peak against
tokens, the fully checkpointed reading the kit's plan prices from, and the labels a partial fit reads as.

The check itself needs the placement run's readings (``scripts/benchmarks/gptoss_fit_check.py --perpoint``), so these
tests drive its functions on the recorded peaks as numbers, which is what the check does with them.
"""

import pytest

from halo.models.gradient_checkpointing_plan import predict_peak
from scripts.benchmarks.gptoss_fit_check import (
    GIB,
    LAYERS,
    _fit_label,
    checkpointed_step,
    growth_giB,
    layer_saved_giB,
    plane_bytes,
)


def _records(peaks: dict[str, float]) -> dict[tuple[int, int], dict]:
    return {
        (int(key.split("x")[0]), int(key.split("x")[1])): {
            "key": key,
            "base_fits": True,
            "head_fits": True,
            "fit_problems": [],
            "base_peak_allocated_gib": peak,
            "head_peak_allocated_gib": peak,
        }
        for key, peak in peaks.items()
    }


# The placement run's base side at batch 1, as P1 recorded it (gptoss-ep8-placement-p1-20261204-004634).
BATCH_ONE = {
    "1024x1": 23.85139226913452,
    "2048x1": 28.39384889602661,
    "4096x1": 38.50044393539429,
    "8192x1": 58.52901601791382,
    "16384x1": 98.69530487060547,
}


def test_the_plane_is_the_saving_the_head_level_pair_measured():
    """8.53 GiB for the plane and the scoped head against 3.13 for the fused kernel at 16,384 rows is 5.40 GiB, and the
    model takes the bf16 plane less the fused head's own chunk: 5.37."""
    saving = plane_bytes(16_384) / GIB
    assert saving == pytest.approx(5.37, abs=0.01)
    assert saving == pytest.approx(8.53 - 3.13, abs=0.06)
    # A plan row holds one chunk, so the saving grows with the rows outside it and never with a chunk's own.
    assert plane_bytes(32_768) > plane_bytes(16_384) > plane_bytes(8_192) > 0
    assert plane_bytes(1_024) == 0


def test_the_growth_is_one_slope_over_the_batch_one_points():
    """38.5 GiB at 4,096 tokens, 58.5 at 8,192 and 98.7 at 16,384 are one line near 5 GiB a 1,024 tokens, and the
    least-squares fit over all five batch-1 points stays on it."""
    growth = growth_giB(_records(BATCH_ONE))
    assert growth == pytest.approx(5.0, abs=0.1)
    for key, peak in BATCH_ONE.items():
        tokens = int(key.split("x")[0])
        fixed = BATCH_ONE["1024x1"] - growth * 1
        assert peak == pytest.approx(fixed + growth * tokens / 1024, abs=1.5)


def test_one_layer_holds_its_saved_set_less_the_input_a_checkpoint_keeps():
    """The growth less the plane the base holds, over 24 layers, less the [rows, H] bf16 input."""
    growth = 5.0
    saved = layer_saved_giB(growth)
    assert saved == pytest.approx((growth - 201088 * 2 * 1024 / GIB) / LAYERS - 2880 * 2 * 1024 / GIB)


def test_the_checkpointed_reading_prices_back_to_the_measured_peak():
    """The reading built from an uncheckpointed peak prices that peak again with no layer checkpointed, and the peak
    every layer checkpointed holds once, so the plan's own predictor is what the two columns report."""
    growth, tokens = 5.0, 20_480
    saved = layer_saved_giB(growth) * tokens / 1024
    step = checkpointed_step(112.6, tokens, growth)
    assert predict_peak(step, LAYERS, 0) == pytest.approx(112.6 * GIB, rel=1e-6)
    assert predict_peak(step, LAYERS, 1) == pytest.approx((112.6 - LAYERS * saved) * GIB, rel=1e-6)
    assert predict_peak(step, LAYERS, 8) == pytest.approx((112.6 - 3 * saved) * GIB, rel=1e-6), (
        "ceil(24 / 8) layers stay checkpointed, so 21 keep their saved set"
    )


def test_a_fit_reads_as_the_repeats_it_held():
    """A side that fits in some repeats only is the point's void (judging.py:514-518), so the table says so."""
    assert _fit_label(None, "base") == "not measured"
    assert _fit_label({"base_fits": True, "fit_problems": []}, "base") == "yes, 3 of 3"
    assert _fit_label({"base_fits": False, "fit_problems": []}, "base") == "no, 0 of 3"
    partial = {
        "base_fits": False,
        "fit_problems": [
            "the base fits in 1 of 3 repeats: the batch sits at the memory limit, so the point measures nothing "
            "stable; rerun on an idle node"
        ],
    }
    assert _fit_label(partial, "base") == "partial, 1 of 3"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
