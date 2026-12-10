# Side row readings of this entry

Figures as recorded by the entry's own runs, copied from competition/SUBMISSION.md. The raw outputs are not carried by this tree. Every SFT figure is one launch a side (one repeat), where the kit needs 3 repeats a side (`MIN_REPEATS` in `scripts/benchmarks/reference/judging.py`): they are diagnostics, not a kit result block.

## gpt-oss-20b-sft-ep8 on 8x H200, tokens/s/GPU, kit window, base to head, 2026-12-06

| Point | Base | Head | Ratio |
| --- | --- | --- | --- |
| 8192x2 | 11,259 | 14,683 | 1.304 |
| 16384x1 | 10,622 | 13,596 | 1.280 |
| 1024x1 | 4,899 | 4,992 | 1.019 |
| 4096x5 | out of memory on rank 7 | 15,316.8 at 101.4 GiB allocated | none |

Geometric mean of the three points with a base: 1.194.

## Single launches of the side levers, 8x H200, 2026-12-05

- Placement, 8192x2: 1.114x (3 repeats a side, greedy fit); LPT paired run 13,383.18 against 11,274.84 tokens/s/GPU (1.1870x, one launch each); peak 98.55 to 83.41 GiB.
- Expert activation recompute, 8192x2: 13,300.01 against 13,383.18 (0.9938x), peak 83.41 to 75.27 GiB.
- QuACK varlen GEMMs: +8.79 percent at 8192x2, +9.29 percent at 4096x5; peak +2.17 and +3.25 GiB.
- FLCE at 8192x1: 1.0157x; the supervised rows gather reads 69.98 against 83.83 ms at head level on 1 H200.
- Hopper AdamW multi tensor launch at 1024x1: 1.160x (3 launches a side, its own branch).

## B300 offline row, step arms (8x B300)

Placement was admitted (predicted 123.0 GB against a 273.1 GB limit) and read 30.75 samples/s/GPU, against a cold-launch control of 28.56, a warm control of 33.978 and the kit head of 33.456. The quack GEMMs exit at step 0 with an illegal memory access on sm103.

## CPU rows, the kit's `run` on earlier heads of this history (pre-scrub commits `6a8cbfe15cbc` and `6c2f430456d4`; code differs from this head by one comment line, the `names_content` fix these rows do not call, tests and docs), in the judges' image, 2026-12-08, 3 repeats a side, verdict pass, one die of one CPU; the raw kit results are `cpu-rows/*.result.json` in this folder

- gpt-oss-20b-tokenization-cpu16: 4.46M base against 287.9M head text-tokens/s (64.5x); an earlier run on a commit with the same data code read 66.5x.
- gpt-oss-20b-data-processing-cpu16: 4,253 base against 255,754 head rows/s (60.1x); the earlier run read 56.7x.

## sm120 (RTX PRO 6000), one try, 2026-12-08

The row's first attention call stopped with "Learnable sink is not supported in this kernel" from the pinned FA4 (4.0.0b37, `Dockerfile`) on both sides.
