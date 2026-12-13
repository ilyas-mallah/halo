# Nine point step pair of the measured head

Earlier head (`f0bdf172`) on a Hugging Face Jobs H200 node, 2026-12-07. The headline read of this branch is `step-pair-graph-head.md`; this file is the earlier read of the same row and is kept as such.

The measured head (the final stack plus the cost ordered keep set plus the
exact LoRA epilogue) against base db5cca3f2f529557a50dc9c76d116469dfbbdb32, row `inkling2-mini-sft-lora-1gpu`, one H200, one job
(about $3.75, 34 of 34 steps ok, 25 steps a launch). Judged with the kit's own `judge_point`, first
launch of each side (cold). One launch a side per point; the job also ran repeats at 1024x1 and 2048x1.

| Point | step1_loss gap % (margin) | loss_band max gap % (step), thinnest margin % | loss_mean gap % (floor 0.5) | rate ratio head/base | peak head GiB |
| --- | --- | --- | --- | ---: | ---: |
| 1024x1 | +0.581 (+0.419) | +3.610 (4), +1.390 | -0.0385 | 1.8446 | 64.97 |
| 16384x1 | +0.031 (+0.969) | -0.116 (22), +4.884 | +0.0093 | 2.3286 | 118.80 |
| 4096x1 | -0.147 (+0.853) | +0.366 (3), +4.634 | +0.0121 | 2.5057 | 108.58 |
| 2048x1 | +0.215 (+0.785) | +0.548 (21), +4.452 | +0.0508 | 2.0584 | 79.37 |
| 8192x1 | +0.001 (+0.999) | -0.224 (5), +4.776 | -0.0487 | 2.4252 | 121.46 |
| 2048x8 | +0.059 (+0.941) | -0.265 (7), +4.735 | -0.0328 | 2.0288 | 119.36 |
| 1024x16 | +0.095 (+0.905) | +0.108 (9), +4.892 | +0.0143 | 2.2562 | 119.32 |
| 4096x5 | -0.018 (+0.982) | +0.232 (7), +4.768 | +0.0501 | 2.3932 | 108.60 |
| 8192x2 | +0.156 (+0.844) | +0.159 (24), +4.841 | +0.0134 | 2.3398 | 118.69 |

- Every kit check the pair can feed passes at all nine points; no OOM; peak at most 121.46 GiB of 140.4 GiB.
- Geometric mean of the raw rate ratios (first launches): 2.2324x. Another job with the previous head (the head before the LoRA epilogue) read 2.2051x, an older head 1.9666x. The two newest pairs differ by 1.2% in the geometric mean and by
  up to 9% per point at the host bound points (1024x1 2.02 against 1.84, 2048x1 1.92 against 2.06): a single launch at 1024x1 and
  2048x1 carries that much scatter (n=1 a side, cold first launches).
- loss_mean needs three launches a side and is not computable at one. Its gaps over the points read -0.049% to +0.051% against the
  0.5% floor; with a launch mean scatter of about 0.04% of the mean, P(pass all nine) at n=3 is at least 0.99 (D, a Gaussian model).

## Rates of the first launches (tokens/s/GPU)

The `tokens_per_second_per_gpu` of each side's first launch at each point, from the job's per launch `recording.json` files (not carried in this branch). Their ratios are the rate ratio column above; the geometric mean of each side's nine rates is 2,496.53 for the base and 5,573.33 for the head (ratio 2.2324x).

| Point | base | head |
| --- | ---: | ---: |
| 1024x1 | 1303.60 | 2404.58 |
| 2048x1 | 2357.41 | 4852.41 |
| 4096x1 | 2688.65 | 6737.06 |
| 8192x1 | 2750.48 | 6670.59 |
| 16384x1 | 2611.18 | 6080.41 |
| 1024x16 | 2709.22 | 6112.61 |
| 2048x8 | 2864.55 | 5811.63 |
| 4096x5 | 2901.99 | 6945.13 |
| 8192x2 | 2818.90 | 6595.74 |
