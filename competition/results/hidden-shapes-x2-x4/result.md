# Hidden shape check: 4096x2 and 4096x4, head only

Date: 2026-12-08. Platform: Hugging Face Jobs, one node of 8x NVIDIA H200.

## What was run

- Row `muse-glimmer-30b-offline-grpo-fsdp2` at two points other than the declared 4096x8: `4096x2` (2 rows per rank) and `4096x4` (4 rows per rank), the kit's `compare.py measure` once per point on the head (code commit `9e420fcebfdc58f6aaa1ba8530fb7c8abb3b255b`, base `f08583f65e4bb927f0f3d61d6d16daaa01ef7824`). One launch each, in that order, no warm-up, so 4096x2 was the first launch of the container.
- 15 steps a launch, not 100. To do so the run changed `steps: 100` to `steps: 15` on the row in `scripts/benchmarks/reference/rows.yaml` of its checkout, a kit file, so this is a diagnostic and not a judged run. The rate window is steps 6 to 15 (10 steps).
- No base launch was run at these shapes. `4096x1`, `4096x3` and `4096x5` to `4096x7` were not run.

## Result

| Point | Status | Launch wall | Median step, steps 6 to 15 | Peak reserved, GiB | Peak allocated, GiB | Step 1 loss | Last step loss |
| --- | --- | --: | --: | --: | --: | --: | --: |
| 4096x2 | OK | 122.8 s | 1.2905 s | 98.70 | 83.06 | -0.066165 | -0.411972 |
| 4096x4 | OK | 132.7 s | 2.3755 s | 103.17 | 86.98 | -0.109535 | -0.085911 |

OK means: exit code 0, 15 finite losses each below 1 in magnitude, a finite step 1 loss and a peak reserved memory of at most 137 GiB. At 4096x8 the head reserves 133.09 GiB (`competition/results/early-test`), and the card holds 139.81 GiB. Rates over the window: 1.5566 samples/s/GPU at 4096x2 and 1.7121 at 4096x4 (full values and digests in `result.json`).

## What it can and cannot show

- It shows that the head starts, trains 15 steps and ends without a crash or out-of-memory error at 2 and at 4 rows per rank, with less memory than at 4096x8.
- At both shapes the run log of the head says the run takes the base path for the whole run: fewer than 5 rows a rank is below `HALO_UNPADDED_MIN_ROWS=5`, so the packed step, the chunked scorer, the flash default and the Liger kernels are not used. The levers that do not depend on the unpadded step (forward prefetch, the host levers) keep their defaults. This run therefore does not exercise the packed step at these shapes; it shows the gate's path runs. Rows per rank of 5 to 7 are not measured.
- It gives no ratio to the base: there is no base launch at these shapes, and 15 steps in a cold container are too few to read a step time to a few percent. The median steps are recorded, not compared.
- The batch digests are recorded and not compared with any other launch.

Data stack added after this run: this run was taken on code commit `9e420fceb`, an ancestor of this branch. Ten later commits replace the compiled data stack of `halo/data` (encoder, Parquet decoder, tokenizer backend, committed libraries). The files that define this row's data stream and the whole kit are byte identical in the two trees, and eight import-glue files of the launch's import closure differ, none of whose functions runs on this row. The numbers above are unchanged.
