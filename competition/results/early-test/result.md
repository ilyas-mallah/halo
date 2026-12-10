# Early test: one launch a side of the declared row, head against base

Date: 2026-12-07. Platform: Hugging Face Jobs, one node of 8x NVIDIA H200.

## What was run

- Row `muse-glimmer-30b-offline-grpo-fsdp2` (model `meta-models/Muse-Glimmer-30B`, revision `1297fd7dfeac4598948a5d15886968435c81c2b7`), point `4096x8`, 100 steps, the kit's `python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-offline-grpo-fsdp2 --point 4096x8` run once per launch, the row unmodified.
- Head: code commit `9e420fcebfdc58f6aaa1ba8530fb7c8abb3b255b`. Base: `f08583f65e4bb927f0f3d61d6d16daaa01ef7824`.
- Five launches in this order: L0 head (warm-up), L1 base (warm-up), L2 base, L3 head, L4 head with `HALO_OFFLINE_GRPO_LIGER=0`. The rate is the kit's samples per second per GPU over steps 6 to 100. The 3.775x of the submission is L3 over L2.

## Result

| Launch | Side | Samples/s/GPU | Median step, steps 6 to 100 | Step 1 loss | Step 1 grad norm | Peak reserved, GiB | Loss mean, steps 2 to 100 |
| --- | --- | --: | --: | --: | --: | --: | --: |
| L0 warm-up | head | 5.8160 | 1.3740 s | -0.127375 | 1.4375 | 133.09 | -0.148028 |
| L1 warm-up | base | 1.5427 | 5.1291 s | -0.127336 | 1.3281 | 112.40 | -0.151427 |
| L2 | base | 1.5403 | 5.1703 s | -0.127336 | 1.3281 | 112.40 | -0.152898 |
| L3 | head | 5.8153 | 1.3722 s | -0.127375 | 1.4375 | 133.09 | -0.150406 |
| L4 | head, Liger kernels off | 4.7459 | 1.6929 s | -0.127398 | 1.3828 | 133.58 | -0.151421 |

- Head over base (L3 over L2): rate 5.8153 / 1.5403 = 3.775x, median step 5.1703 / 1.3722 = 3.768x. With the Liger kernels off (L4 over L2): 4.7459 / 1.5403 = 3.081x.
- The batch digest `33efa298a818...` is the same on all five launches (full value in `result.json`), every loss on every step is finite, and step 1 loss of the head (-0.127375) is inside the kit's band around the base's (-0.128609 to -0.126062, 1 percent).
- Peak allocated memory is 117.11 GiB on the head and 94.83 GiB on the base; the card holds 139.81 GiB.
- Launch wall times (data preparation and model load included): base 642.7 s and 635.3 s, head 238.7 s and 237.8 s, head with the Liger kernels off 263.8 s.
- The step 1 gradient norm is not a kit check. The head reads 1.4375 against 1.3281 on the base (8.2 percent higher); with the Liger kernels off it reads 1.3828 (4.1 percent above the base; the head's is 4.0 percent above it).

## Loss mean, by the kit's formula

The kit's `check_loss_mean` (`scripts/benchmarks/reference/judging.py`) takes each launch's mean loss over steps 2 to the end and compares the two sides' averages: allowed = max(0.005 x |base mean|, k x s x sqrt(2 / n)), with s = sqrt((variance of the base launch means + variance of the head launch means) / 2) and k = 4.55 for n = 3 launches a side. This test has only 2 launches a side (L1 and L2 on the base, L0 and L3 on the head), so s comes from two launch means a side and n = 3 is used for k and the allowed band, as if the kit had run three. It is a projection, not a kit run.

| | Value |
| --- | --: |
| Base launch means (L1, L2) | -0.151427, -0.152898 |
| Head launch means (L0, L3) | -0.148028, -0.150406 |
| Base mean / head mean | -0.152163 / -0.149217 |
| s | 0.001398 |
| allowed = 4.55 x s x sqrt(2/3) (the floor 0.005 x 0.152163 = 0.000761 is smaller) | 0.005194 |
| gap | 0.002946 |
| margin, gap divided by allowed | 0.567 |
| P(pass), gap taken as exact: d = s sqrt(2/3) = 0.001142 | 0.976 |
| P(pass), uncertainty of the gap added: d = s sqrt(1 + 2/3) = 0.001805 | 0.894 |

P(pass) = Phi((a - g) / d) - Phi((-a - g) / d), with a the allowed value, g the gap and Phi the normal distribution function. With the Liger kernels off (L4 against the same base mean) the gap is 0.000742, the margin 0.143 and P(pass) 0.99995 (gap taken as exact) or 0.993 (uncertainty added). The 0.993 uses the spread of the Liger-on case (2 head launches); with the one head launch of L4 it is 0.983. With the standard deviation also taken as uncertain (2 degrees of freedom) the figures are 0.783 with the Liger kernels on and 0.924 with them off; the arithmetic and the script are in `competition/results/loss-mean.md`.

## How to read it

This is one measured launch a side after a warm-up a side. It is not a kit block: the kit asks for 3 launches a side (2 on the relaxed list the Glimmer rows are on, `competition/relaxed_repeats.py`), and the loss mean probability rests on a spread of two launch means a side. The rate ratio of one launch pair carries the launch-to-launch noise of the platform. The per-launch values are in `result.json`.

Data stack added after this run: this run was taken on code commit `9e420fceb`, an ancestor of this branch. Ten later commits replace the compiled data stack of `halo/data` (encoder, Parquet decoder, tokenizer backend, committed libraries). The files that define this row's data stream and the whole kit are byte identical in the two trees, and eight import-glue files of the launch's import closure differ, none of whose functions runs on this row. The numbers above are unchanged.
