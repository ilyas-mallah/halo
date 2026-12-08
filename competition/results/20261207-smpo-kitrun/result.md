# SMPO kit block, head nemo-h6-smpo-pf 416166b4 (2026-12-07)

Run `nemotron-smpo-kitrun-20261207-080924` (a cloud node, 8x H200 preemptible): DONE, settled 55.3 min, $8.13. The kit's `result.json` and `report.txt` of the run are in this directory. The kit's own `compare.py run`, row `nemotron-3.5-lightning-smpo-ep8`, 4096x4, 100 steps, 1 discarded warm-up launch a side, 3 interleaved repeats a side, base db5cca3f2, head 416166b4 (unmodified), kit files equal on both sides, `pass: true`.

| | base | head |
|---|--:|--:|
| tokens/s/GPU, repeats | 1,464.6 / 1,464.1 / 1,466.0 | 7,257.8 / 7,246.9 / 7,264.7 |
| median (kit value) | 1,464.6 | 7,257.8 |
| peak allocated GiB | 75.7 | 45.5 |
| peak reserved GiB | 130.2 to 130.3 | 49.39 |
| time to step 1, median s | 58.8 | 46.5 |
| step 1 loss | 2.18430 | 2.18611 (0.08% off) |
| loss_mean over 100 steps | 1.3900 to 1.3909 | 1.38703 to 1.38730 |
| step-1 grad norm | 29.1 (29.1 to 29.1) | 29.4 |

Gain **4.955x** (+395.5%), 1 of 1 points outside noise. Checks on every repeat: finite_loss, batch_digests, order, data, signals all ok. The kit prints that none of them see the optimizer update: a person reads the diff (update record 378/378 parameters, as the first base repeat). The base fits the point (peak reserved 130.3 of 140.4 GiB), as in the earlier pair (`competition/results/20261206-smpo-pf-pair/result.md`: 4.950x, one launch a side). Not measured: the hidden points 4096x1 to x3 on the head, and the final head: this block is the head `416166b4` only (no plan3, no prompt skip, no W26).

## loss_mean against the kit's allowance (informational: this row's checks are batch_digests and signals only, `rows.yaml:1219-1220`)

Launch means of the training loss over steps 2 to 100 (`result.json`, `loss_mean`): base 1.390913, 1.390919, 1.390039 (mean 1.390623, sd 0.000507); head 1.387270, 1.387299, 1.387028 (mean 1.387199, sd 0.000149). Judges' n = 3 launches a side (MIN_REPEATS), k = 4.55. Pooled s = sqrt((0.000507^2 + 0.000149^2)/2) = 0.000373. allowed = max(0.005 x 1.390623 = 0.006953, 4.55 x 0.000373 x sqrt(2/3) = 0.001387) = 0.006953 (the floor binds). Head mean is 0.003425 below base (0.246%), 49.3% of the allowance; the head's three launches cluster tightly (sd 0.00015), so the allowance cannot grow past the floor. The 0.25% shift is steady across the three launches (it is not noise); we attribute it to the padding-free summation order (not separated on a GPU); the step-1 loss differs by 0.08% already (2.18430 vs 2.18611). Not judged on this row.
