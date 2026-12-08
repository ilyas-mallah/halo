# SMPO hidden points on the final head (HF, 2026-12-08)

An HF Jobs run (h200x8, stage `nemotron-smpo-hidden-points` attempt 1), COMPLETED, 4 of 4 launches ok, 585 s, $6.67 estimate. Tree `nemo-h6-smpo-final3` 75f55f529, no env, head only (no base launch: digests printed, not compared), 100 steps per point, one discarded warm-up at 4096x1.

| Shape | Result | tokens/s/GPU | peak reserved GiB (gate 131) | median step s, max | plan line | batch digest |
|---|---|--:|--:|---|---|---|
| 4096x1 warm-up (discarded) | OK | 3,261.8 | 39.61 | 0.269, 0.507 | 0 of 52 kept (margin 10% at 22.8x) | f500e487... |
| 4096x1 | OK | 3,328.5 | 39.57 | 0.262, 0.540 (step 2) | 0 of 52 kept | f500e487... (same as warm-up) |
| 4096x2 | OK | 6,346.5 | 49.41 | 0.277, 0.465 | 33 of 52 kept | c7686927... |
| 4096x3 | OK | 8,825.0 | 62.15 | 0.297, 0.893 (step 3) | 52 of 52 kept | 8d23623a... |

No CRASH, OOM or HANG on any shape; the new collective plan guard logged no event (guard lines 0: no micro-batch passed the bound); step 1 loss 1.631 / 1.826 / 2.021 and last-step loss falls on every point, signals finite (chosen -0.953 to -0.956, rejected -0.769 to -0.799). The 22.8x extrapolation at 4096x1 now keeps 0 layers instead of 2 and reserves 39.6 GiB, 14 GiB below the CPU prediction's worst case. No step-time spike like the arena regrow of the final1 control (steps above 1.5x the median: at most 3 small ones below 0.9 s). Not measured: the base at these shapes (the base-fit at x1 to x3 rests on a CPU simulation, not carried here) and digest equality with the base (printed only: the kit prints the head digest; a base run would add about $5.1).
