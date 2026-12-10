# Three lever and memory readings of earlier heads

Raw files are in `competition/results/lever-readings-raw/` (copies of the job status and summary files, private paths replaced). All are earlier heads of this stack, on one H200, 25 steps a launch.

## 1. First implementation of the far key split (on / off, an earlier stack)

Stack `21819dbf` (without the split) against `aa614f78` (the same stack plus the near/far split and the Flex call that uses it, +304 -1 lines), base side and head side of one job, each point a warm-up launch then one measured launch (the second); tokens/s/GPU. MEASURED, n=1 a side; the ratio is DERIVED (head rate / base rate of the same point). Raw: `lever-readings-raw/far-key-split-first-implementation.status.json`, `launches`.

| Point | Without the split | With the split | Ratio |
| --- | ---: | ---: | ---: |
| 16384x1 | 3,711.4 | 4,345.1 | 1.171x |
| 8192x1 | 4,147.9 | 4,464.3 | 1.076x |
| 8192x2 | 3,968.1 | 4,242.5 | 1.069x |
| 4096x1 | 4,412.7 | 4,543.9 | 1.030x |
| 4096x5 | 4,150.4 | 4,247.7 | 1.023x |
| 2048x1 | 3,311.9 | 3,393.9 | 1.025x |

The split engages from 3,072 tokens (`MIN_LENGTH_IN_EXTENTS`), so 2048x1 reads the Flex call change alone or noise. The shipped far attention file is a later rewrite; it was not measured alone.

## 2. Short convolution kernel (fused against the unfused form)

Head `6920ced7` against the same head with the short convolution unfused, 4 launches each in one job. MEASURED; the ratio of the medians is DERIVED. Raw: `lever-readings-raw/short-convolution.status.json`, `launches` (arms `head` and `sconv-off`).

| Point | Unfused median | Fused median | Ratio | Step 1 loss, unfused / fused |
| --- | ---: | ---: | ---: | --- |
| 4096x1 | 5,711.1 | 6,020.6 | 1.054x | 1.21179 / 1.21379 |
| 8192x1 | 5,479.9 | 5,766.3 | 1.052x | 1.07801 / 1.07935 |

## 3. The 20 further batch shapes of the previous head

Head `1bcc22c5` (the previous head, before the LoRA epilogue), 25 steps a shape, one H200 job: all 20 shapes complete; the worst peak reserved memory is 123.21 GiB at 2048x4 (1024x8 reads 123.20 GiB, 1024x5 123.02 GiB), under the plan's own prediction at every shape. MEASURED, n=1 a shape. Raw: `lever-readings-raw/memory-20-shapes.summary.json`.
