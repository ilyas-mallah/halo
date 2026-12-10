# Kit run of gpt-oss-20b-offline-grpo-ep8 at 6144x8, 8x B300, 2026-12-06

The figures of the kit's own `compare.py run` (3 repeats a side after one discarded warm-up a side, base `f08583f65e4bb927f0f3d61d6d16daaa01ef7824`), copied here as the run printed them. The kit's raw `result.json` of that run and the block it printed (`report.txt`, verbatim) are in this folder; the launch logs are not, so the rows of the table below that the result file does not hold (step seconds, launch medians, cold first launch) are transcribed; the kit's rules it was judged by are in `scripts/benchmarks/reference/judging.py`.

Head measured: the tree of commit `c35bde567bcd404d04fb9eed386456d79f11f128` ("Pack gpt-oss offline GRPO rows into one FA4 varlen call"), tree id `70343e74e0d9e020c2a94b37f095a562a9221e31` as measured; the commit of this history has tree id `fb15f8fe35da`, which differs from the measured tree by one comment line in `halo/distributed/expert_parallel/placement.py` (a path inside a comment removed), one doc line and notes files, and by no executable line. The raw file names `head_commit` `b47ff7d81f82`, the pre-scrub twin of that commit with the same tree id as measured. The shipped head is that commit plus the later commits listed by `git log c35bde567bcd404d04fb9eed386456d79f11f128..HEAD`; it has no B300 run.

| Reading | Base | Head |
| --- | --- | --- |
| samples/s/GPU, kit window (steps 6 to 100), repeats | 16.883, 16.919, 16.914 | 33.456, 33.694, 33.249 |
| median | 16.914 | 33.456 |
| gain (verdict.gain) | | 1.97797 |
| peak allocated GiB | 66.7 | 39.8 |
| step 1 loss | 0.033465 | 0.033165 |
| seconds over steps 2 to 100 (99 steps), median repeat of each side (base repeat 3, head repeat 1) | 47.10 | 23.96 |
| seconds over steps 6 to 100 (95 steps), the same two repeats | 44.93 | 22.72 |
| kit launch median, seconds | 137.6 | 92.1 |
| cold first launch, seconds (base first) | 274.6 | 135.3 |

Checks finite_loss, batch_digests, step1_loss and loss_mean: pass on every repeat. A first launch with the head first read 0.742x.
Base launch wall 254.6 s, plus the 20 s data build the measure runs when the data is missing, gives the 274.6 s of `run.minutes`.

Arithmetic on the rows above (recomputed 2026-12-08): 33.456 / 16.914 = 1.978; 66.7 to 39.8 GiB = 0.60x; 47.10 / 99 = 0.4758 s and 23.96 / 99 = 0.2420 s a step; 44.93 / 95 = 0.4729 s and 22.72 / 95 = 0.2392 s a step.
