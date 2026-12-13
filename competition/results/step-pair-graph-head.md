# Nine point step pair of the graph head (the headline read)

Head commit `d6477defc` (this branch's code: `halo/` and `scripts/` are equal in every file to the tip; the tip adds files under `competition/` only) against base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`, row `inkling2-mini-sft-lora-1gpu`, **one job on one node**: a rented cloud instance with one NVIDIA H200 (driver 580.196.07) and an Intel Xeon Platinum 8468 host CPU (16 vCPUs, 8 cores with 2 threads, one socket), image `halo:hopper-1.3.0`, 2026-12-13 (`step-pair-graph-head/node-info.txt`). The kit's `compare.py measure` per launch, 25 steps, seed 42: per point one base launch and then one head launch, in the order 1024x1, 16384x1, 4096x1, 2048x1, 8192x1, 2048x8, 1024x16, 4096x5, 8192x2. Every launch is a cold first launch. No kit result block (that needs 3 repeats a side) and not the kit's preview command: the kit's `judge_point` judged each point with its noise margin and `loss_mean` left out at one launch (SINGLE LAUNCH). The two host-bound points have second launches (section 2).

**Geometric mean of the nine ratios: 2.4669x** (SINGLE LAUNCH, one cold launch a side at each shape, base and head on the same node). Geometric mean of the nine rates: base 2,425.81, head 5,984.14 tokens/s/GPU.

## 1. The nine points (first launches)

| Point | Base tok/s/GPU | Head tok/s/GPU | Ratio | Base peak GiB | Head peak GiB | Head unchecked calls of 48 | Graph | Step-1 loss gap % (margin of ±1.0) | Loss band max gap % at step (margin of ±5.0) | Loss-mean gap % (1 launch; floor 0.5) | Steady step base / head s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | ---: | --- |
| 1024x1 | 1,117.23 | 4,441.74 | 3.9757x | 54.14 | 79.41 | 48 | captured | +0.581 (+0.419) | +3.610 at 4 (+1.390) | -0.0385 | 0.9160 / 0.2305 |
| 2048x1 | 2,179.79 | 5,615.69 | 2.5762x | 58.91 | 108.23 | 48 | captured | +0.215 (+0.785) | +0.548 at 21 (+4.452) | +0.0508 | 0.9375 / 0.3646 |
| 4096x1 | 2,669.25 | 6,340.00 | 2.3752x | 68.54 | 108.58 | 48 | off | -0.147 (+0.853) | -0.331 at 17 (+4.669) | -0.0019 | 1.5344 / 0.6217 |
| 8192x1 | 2,735.12 | 6,668.50 | 2.4381x | 87.71 | 121.46 | 33 | off | +0.001 (+0.999) | -0.292 at 5 (+4.708) | -0.0053 | 2.9947 / 1.2285 |
| 16384x1 | 2,602.84 | 6,081.25 | 2.3364x | 125.97 | 118.80 | 17 | off | +0.031 (+0.969) | +0.134 at 2 (+4.866) | +0.0067 | 6.2806 / 2.6641 |
| 1024x16 | 2,700.04 | 6,115.27 | 2.2649x | 126.05 | 119.30 | 16 | off | +0.095 (+0.905) | +0.108 at 9 (+4.892) | +0.0143 | 6.0670 / 2.6785 |
| 2048x8 | 2,858.12 | 5,795.51 | 2.0277x | 125.97 | 119.36 | 16 | off | +0.059 (+0.941) | -0.265 at 7 (+4.735) | -0.0328 | 5.7181 / 2.7976 |
| 4096x5 | 2,897.01 | 6,575.47 | 2.2697x | 137.77 | 108.62 | 48 | off | -0.018 (+0.982) | +0.225 at 12 (+4.775) | +0.0224 | 7.0695 / 3.0971 |
| 8192x2 | 2,811.51 | 6,584.38 | 2.3419x | 125.97 | 118.65 | 32 | off | +0.156 (+0.844) | +0.187 at 6 (+4.813) | +0.0401 | 5.8274 / 2.4674 |

The gaps are DERIVED from the launches' recorded losses (head over base, per step); every kit check one launch can feed passes at every point (`step-pair-graph-head/judge.json`: finite loss, batch digests, order, data, step-1 loss, loss band). `loss_mean` is not judged at one launch.

## 2. Second launches at the host-bound points

| Point | Base | Head | Ratio |
| --- | ---: | ---: | ---: |
| 1024x1 (second launch) | 1,114.0 | 4,452.1 | 3.9965x |
| 2048x1 (second launch) | 2,164.4 | 5,630.2 | 2.6013x |

With both host-bound points read from their second launches the nine point geometric mean is 2.4709x (DERIVED). The first launches stay the headline.

## 3. What the graph does and where it engages

The backbone's forward and backward run as one CUDA graph at the rows of at most 2,048 tokens whose layer calls are all unchecked: here 1024x1 and 2048x1 (`launch-lines.txt`: `backbone graph captured ... reserved 50.35 -> 79.41 GiB` and `50.38 -> 108.23 GiB`). The capture is kept only after one replay equals the eager backbone in every bit (hidden states and every trainable gradient, on a random loss, against an eager repeat). The other seven points run the eager backbone, as in the earlier head. In an on/off pair on the same node, the graph's loss series equal the eager series in every step at 1024x1 and 2048x1 (`step-pair-graph-head/dev/var4.out`, `var5.out`): rates 2,045.8 (off) and 4,434.3 (on) at 1024x1, 3,996.9 and 5,636.1 at 2048x1 (SINGLE LAUNCH, one launch each).

## 4. The earlier read and the host

The earlier head (`f0bdf172`, `competition/results/step-pair-nine-points.md`) read **2.2324x** (SINGLE LAUNCH) on a Hugging Face Jobs H200 node. That is a different host: the host-bound points depend on the host CPU. At 1024x1 the base read 1,303.6 tokens/s/GPU there and 1,117.2 here; at 2048x1 2,357.4 there and 2,179.8 here. The seven GPU-bound points read the same base rate on both nodes within 1 to 4 percent. The two geometric means are reads of different heads on different hosts and are not a like for like comparison.

