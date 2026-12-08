# Halo f0, full reference row on j4-head (1cd47b8a), 2026-12-03

Job  on h200x8, 11,526 s, about $128.67 (usage page settles it), 3 repeats, 25 steps, seed 42, base db5cca3f2. Raw: `halo-results/hf/f0-20261203-182546/`. Passed True, every check ok on every repeat.

```
nemotron-3.5-lightning-sft-ep8: base db5cca3f2f52, head 1cd47b8a65b0
point                    base tokens/s/GPU   head tokens/s/GPU  speedup  base GiB  head GiB  checks
seq 1k, batch 1                    2,706.5             5,544.4    2.049      36.0      35.9  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 1k, batch 32                   8,155.4            15,809.9    1.939      71.9      96.8  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 2k, batch 1                    4,897.1             9,326.1    1.904      36.0      38.6  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 2k, batch 20                   8,194.4            15,457.1    1.886      82.6      95.2  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 4k, batch 1                    6,424.1            12,805.8    1.993      36.4      48.3  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 4k, batch 11                   8,136.0            15,214.0    1.870      88.0      97.2  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 8k, batch 1                    7,263.2            14,917.6    2.054      39.6      67.8  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 8k, batch 6                    7,959.3            14,853.8    1.866      93.4      96.7  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 16k, batch 1                   7,474.0            15,706.6    2.102      50.3      96.7  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 16k, batch 3                   7,682.7            14,361.1    1.869      93.5      98.5  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 32k, batch 1                   7,282.0            13,707.1    1.882      72.0     101.5  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
gain (geometric mean over 11 of 11 points): 1.945 (+94.5%, 11 points outside noise)

result:
  metric: tokens per second per GPU, geometric mean over the reference row's points
  unit: tokens/s/GPU
  repeats: 3
  seed: 42
  baseline: 6647.0
  value: 12928.5
  conditions: 'reference row nemotron-3.5-lightning-sft-ep8 (scripts/benchmarks/reference/rows.yaml), 25 steps, one discarded
    warm-up launch per side, 3 interleaved repeats per side, base db5cca3f2f529557a50dc9c76d116469dfbbdb32, gain 1.9450 (+94.50%):
    the geometric mean of the speedups of the 11 points both sides fit, a point within noise counted as 1.0 (none). Not measured:
    none. Checks passed on every repeat: finite_loss, batch_digests, order, data, step1_loss, loss_band, loss_mean. Peak allocated
    GiB, base/head: seq 1k, batch 1 36.0/35.9; seq 1k, largest batch that fits (32) 71.9/96.8; seq 2k, batch 1 36.0/38.6;
    seq 2k, largest batch that fits (20) 82.6/95.2; seq 4k, batch 1 36.4/48.3; seq 4k, largest batch that fits (11) 88.0/97.2;
    seq 8k, batch 1 39.6/67.8; seq 8k, largest batch that fits (6) 93.4/96.7; seq 16k, batch 1 50.3/96.7; seq 16k, largest
    batch that fits (3) 93.5/98.5; seq 32k, batch 1 72.0/101.5; seq 32k, largest batch that fits (1) 72.0/101.5. Median seconds
    from launch to the end of step 1, base/head: seq 1k, batch 1 37.4/37.3; seq 1k, largest batch that fits (32) 41.1/40.3;
    seq 2k, batch 1 37.2/37.2; seq 2k, largest batch that fits (20) 41.8/40.4; seq 4k, batch 1 38.0/37.6; seq 4k, largest
    batch that fits (11) 42.9/40.8; seq 8k, batch 1 37.9/38.2; seq 8k, largest batch that fits (6) 43.1/41.0; seq 16k, batch
    1 39.0/38.2; seq 16k, largest batch that fits (3) 43.7/41.7; seq 32k, batch 1 41.5/40.2; seq 32k, largest batch that fits
    (1) 41.5/40.2. Median seconds from launch to the start of the measured window, base/head: seq 1k, batch 1 38.9/38.4; seq
    1k, largest batch that fits (32) 57.2/50.3; seq 2k, batch 1 38.9/38.4; seq 2k, largest batch that fits (20) 61.8/52.4;
    seq 4k, batch 1 40.6/39.4; seq 4k, largest batch that fits (11) 65.1/53.8; seq 8k, batch 1 42.5/41.6; seq 8k, largest
    batch that fits (6) 67.9/55.4; seq 16k, batch 1 47.8/44.6; seq 16k, largest batch that fits (3) 69.4/56.7; seq 32k, batch
    1 59.5/51.6; seq 32k, largest batch that fits (1) 59.5/51.6. Step-1 gradient norm, the base''s median and range and the
    head''s median, printed and not judged: seq 1k, batch 1 9.8 (9.8 to 9.8)/9.7; seq 1k, largest batch that fits (32) 10.4
    (10.4 to 10.4)/10.4; seq 2k, batch 1 10.0 (10.0 to 10.0)/9.9; seq 2k, largest batch that fits (20) 9.8 (9.8 to 9.8)/9.8;
    seq 4k, batch 1 9.6 (9.6 to 9.6)/9.6; seq 4k, largest batch that fits (11) 9.4 (9.4 to 9.4)/9.4; seq 8k, batch 1 9.2 (9.2
    to 9.2)/9.2; seq 8k, largest batch that fits (6) 9.4 (9.4 to 9.4)/9.4; seq 16k, batch 1 9.4 (9.4 to 9.4)/9.3; seq 16k,
    largest batch that fits (3) 9.2 (9.2 to 9.2)/9.3; seq 32k, batch 1 9.2 (9.2 to 9.2)/9.1; seq 32k, largest batch that fits
    (1) 9.2 (9.2 to 9.2)/9.1. The update record, printed and not judged: the fewest parameters an optimizer step ran over
    while they held a gradient, base/head, and whether every repeat''s optimizer steps matched the first base repeat''s: seq
    1k, batch 1 378/378, as the first base repeat; seq 1k, largest batch that fits (32) 378/378, as the first base repeat;
    seq 2k, batch 1 378/378, as the first base repeat; seq 2k, largest batch that fits (20) 378/378, as the first base repeat;
    seq 4k, batch 1 378/378, as the first base repeat; seq 4k, largest batch that fits (11) 378/378, as the first base repeat;
    seq 8k, batch 1 378/378, as the first base repeat; seq 8k, largest batch that fits (6) 378/378, as the first base repeat;
    seq 16k, batch 1 378/378, as the first base repeat; seq 16k, largest batch that fits (3) 378/378, as the first base repeat;
    seq 32k, batch 1 378/378, as the first base repeat; seq 32k, largest batch that fits (1) 378/378, as the first base repeat.'
  points:
  - label: seq 1k, batch 1
    baseline: 2706.5
    value: 5544.4
  - label: seq 1k, largest batch that fits (32)
    baseline: 8155.4
    value: 15809.9
  - label: seq 2k, batch 1
    baseline: 4897.1
    value: 9326.1
  - label: seq 2k, largest batch that fits (20)
    baseline: 8194.4
    value: 15457.1
  - label: seq 4k, batch 1
    baseline: 6424.1
    value: 12805.8
  - label: seq 4k, largest batch that fits (11)
    baseline: 8136.0
    value: 15214.0
  - label: seq 8k, batch 1
    baseline: 7263.2
    value: 14917.6
  - label: seq 8k, largest batch that fits (6)
    baseline: 7959.3
    value: 14853.8
  - label: seq 16k, batch 1
    baseline: 7474.0
    value: 15706.6
  - label: seq 16k, largest batch that fits (3)
    baseline: 7682.7
    value: 14361.1
  - label: seq 32k, batch 1
    baseline: 7282.0
    value: 13707.1
  - label: seq 32k, largest batch that fits (1)
    baseline: 7282.0
    value: 13707.1


```
