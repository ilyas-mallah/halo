"""Loss mean pass probability of the head, recomputed from the launch means in competition/results/early-test/result.json.

Run from the root of a checkout: `python competition/results/loss_mean_check.py`. It needs numpy.

The kit's check (scripts/benchmarks/reference/judging.py, check_loss_mean) compares the mean of the head launches'
mean losses (steps 2 to the end) with the base's: allowed = max(0.005 * |base mean|, k * s * sqrt(2 / n)), with
s = sqrt((var(base launch means) + var(head launch means)) / 2) and k = 4.55 for n = 3 launches a side. The early
test has 2 launches a side (the warm-up and the measured one of each side), so s below has 2 degrees of freedom
(1 from each side) and the n = 3 band is a projection, not a kit run.

Three figures per case, the head with the Liger kernels on (L0, L3) and with them off (L4 alone), against the base
launches (L1, L2):

  gap exact, s known   the judged gap is the observed gap, with the spread s * sqrt(2 / 3) of the judge's 3 launches
  s known              the observed gap is itself an estimate: its spread is added, d = s * sqrt(v + 2 / 3), with v
                       the variance of the observed gap in units of sigma squared (1 for 2 head and 2 base launches,
                       1.5 for 1 head and 2 base launches)
  s uncertain          s is a 2 degree of freedom estimate of the true sigma (sigma^2 = 2 s^2 / chi2(2), the usual
                       1 / sigma prior), and the judge's own s is a 4 degree of freedom estimate, so the allowed
                       band moves with it; the floor 0.005 * |base mean| is kept

The first two are P(pass) = Phi((a - g) / d) - Phi((-a - g) / d), with a the allowed value, g the observed gap and Phi
the normal distribution function. The third averages the same expression over the draws of sigma and of the judge's s.
"""

import json
import math
import statistics
from pathlib import Path

import numpy as np

RESULT = Path(__file__).resolve().parents[0] / "early-test" / "result.json"
K, N, FLOOR = 4.55, 3, 0.005
DRAWS, SEED = 2_000_000, 20261210

_erf = np.frompyfunc(math.erf, 1, 1)


def phi(x):
    """The normal distribution function, for a float or an array."""
    return 0.5 * (1.0 + np.asarray(_erf(np.asarray(x, dtype=float) / math.sqrt(2.0)), dtype=float))


def normal_pass(allowed: float, gap: float, spread: float) -> float:
    return float(phi((allowed - gap) / spread) - phi((-allowed - gap) / spread))


def uncertain_pass(floor: float, gap: float, s: float, var_gap: float) -> float:
    """sigma^2 = 2 s^2 / chi2(2); the judge's s_J^2 = sigma^2 chi2(4) / 4; the judged gap, given the observed gap,
    has the spread sigma * sqrt(var_gap + 2 / N)."""
    rng = np.random.default_rng(SEED)
    sigma = s * np.sqrt(2.0 / rng.chisquare(2, DRAWS))
    judge_s = sigma * np.sqrt(rng.chisquare(4, DRAWS) / 4.0)
    allowed = np.maximum(floor, K * judge_s * math.sqrt(2 / N))
    spread = sigma * math.sqrt(var_gap + 2 / N)
    return float(np.mean(phi((allowed - gap) / spread) - phi((-allowed - gap) / spread)))


def main() -> None:
    launches = {entry["launch"]: entry for entry in json.loads(RESULT.read_text())["launches"]}
    mean = {name: launches[name]["loss_mean_steps_2_100"] for name in ("L0", "L1", "L2", "L3", "L4")}
    base, head = [mean["L1"], mean["L2"]], [mean["L0"], mean["L3"]]
    base_mean, head_mean = statistics.fmean(base), statistics.fmean(head)
    s = math.sqrt((statistics.variance(base) + statistics.variance(head)) / 2)
    floor = FLOOR * abs(base_mean)
    allowed = max(floor, K * s * math.sqrt(2 / N))
    print(f"base launch means {base}, head launch means {head}")
    print(f"base mean {base_mean:.6f}, head mean {head_mean:.6f}, s {s:.6f} (2 degrees of freedom)")
    print(f"allowed a = max({floor:.6f}, {K} * s * sqrt(2/{N})) = {allowed:.6f}")
    cases = (
        ("Liger on (L0 and L3 against L1 and L2)", head_mean, 1.0),
        ("Liger off (L4 alone against L1 and L2)", mean["L4"], 1.5),
    )
    for label, value, var_gap in cases:
        gap = abs(value - base_mean)
        print(f"{label}: gap {gap:.6f}, margin {gap / allowed:.3f}")
        print(f"  gap exact, s known  {normal_pass(allowed, gap, s * math.sqrt(2 / N)):.5f}")
        print(f"  s known             {normal_pass(allowed, gap, s * math.sqrt(var_gap + 2 / N)):.4f}")
        print(f"  s uncertain         {uncertain_pass(floor, gap, s, var_gap):.4f}  ({DRAWS} draws, seed {SEED})")
        if var_gap != 1.0:
            print(f"  with v = 1 as for Liger on: s known {normal_pass(allowed, gap, s * math.sqrt(1.0 + 2 / N)):.4f}, s uncertain {uncertain_pass(floor, gap, s, 1.0):.4f}")


if __name__ == "__main__":
    main()
