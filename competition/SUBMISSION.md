# Submission: offline GRPO on real tokens, Muse Glimmer 30B

Track `opt-meta`. Model `meta-models/Muse-Glimmer-30B`. Team lead: @ilyas-mallah.
Code: branch `opt-meta-final-b`, commit `698dac4c4371d091f7117b39e2d2eb5c9bc8179e`, base_commit `f08583f65e` (the code commit; the branch tip adds only the two files of competition/).

## Result

Declared kit row `muse-glimmer-30b-offline-grpo-fsdp2`, point 4096x8, 8x H200: 3.775x samples/s/GPU over the base, measured in our container, one launch a side after one warm-up a side (HF Jobs job ``). It is not a kit block. The kit judged an earlier head, the packed step alone, at 1.999x with 2 repeats a side (job ``).

| | base | head |
| --- | --- | --- |
| samples/s/GPU | 1.5403 | 5.8153 |
| median step, steps 6 to 100 | 5.1703 s | 1.3722 s |
| step 1 loss | -0.127336 | -0.127375 |
| peak reserved, GiB | 112.40 | 133.09 |

Batch digests are equal, step 1 loss is inside the kit's 1 percent band and every loss is finite. Estimated loss mean gap by the kit's formula at 3 repeats: 0.002946 against 0.005194 allowed.

## Reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-offline-grpo-fsdp2 --point 4096x8
```

## What changed

The step padded every completion to the longest one, so pads ran through every transformer block. It now packs the real tokens of a batch into one row. Lines are in `halo` and `scripts` (`git diff --numstat f08583f65e 698dac4c4 -- halo scripts`; head +5,297 / -136).

| Lever | Lines | Measured delta |
| --- | --- | --- |
| Packed rows, chunked scorer, flash default, small batch gate | +205 / -4 | 1.999x (kit, earlier head without the gate) |
| Liger kernels for norms, SwiGLU, RoPE | +231 / -11 | +17.5 percent, median step |
| Rank balance with selective checkpoint | +854 / -2 | +29.65 percent |
| Forward prefetch | +27 / -1 | +7.07 percent |
| Varlen set built once | +11 / -3 | +5.05 percent |
| AdamW multi-tensor launch, cached unwrap, GC freeze | +66 / -10 | together only |
| Compiled encoder, packer, direct artifact | +3,903 / -105 | four CPU side rows declared; Glimmer tokenization 21.3x and data processing 23.2x measured on this head |

Liger: one launch each on Modal. Rank balance and prefetch: four launches in one Modal container. Both ran on earlier trees. Varlen: one launch with it on and two without on HF Jobs (job ``), step 1 loss, step 1 gradient norm and batch digest bit equal. The host levers ran at 1.466 s a step against 1.591 s without them, in another container, so no delta is claimed for any one.

Side rows, measured on this head (kit tool, `698dac4c4` over `f08583f65e`, 5 repeats a side after one warm-up a side, kit checks pass, 2026-12-08, 16 pinned CPUs of a shared host, 1 minute box load 14 to 23 read at the start and end of the two runs): Glimmer tokenization 21.3x (55.9 M tokens/s over 2.63 M) and Glimmer data processing 23.2x (61.6k rows/s over 2.66k). The host was not quiet and the repeats moved (head 46.1 to 83.8 M tokens/s, 55.9k to 67.3k rows/s), so read the rates and the ratios together. Spark tokenization 9.642x and data processing 8.072x were measured on an earlier data head, in a container, and are not re-measured on this head. Every lever has an environment switch, listed in the manifest, except the AdamW multi-tensor launch and the cached unwrap. `HALO_OFFLINE_GRPO_LIGER=0` turns the Liger kernels off.

## Uniqueness

| Change | Commit | Author date | What we claim |
| --- | --- | --- | --- |
| Offline GRPO scored on real tokens as one packed row | `42d07696b` | 2026-12-02 21:40 +01:00 | first: a public entry committed a similar change on 2026-12-06 |
| Compiled byte level BPE encoder, o200k grammar (side rows) | `ac8b587f6` | 2026-12-02 20:44 +01:00 | first: 6 h 24 min before the earliest other compiled encoder commit in our scan |
| Pack and write the artifact in one pass (side rows) | `04f8de73c` | 2026-12-05 04:59 +01:00 | first, narrow: 7 h 33 min before the nearest similar public commit |
| Cached model unwrap | `b408a8f3d` | 2026-12-07 08:47 +01:00 | first: no public entry found by grep on 2026-12-08 |
| Varlen set built once | `bf7981e89` | 2026-12-07 13:19 +01:00 | the measured 5.05 percent; no claim of first, a public entry committed a similar change on 2026-12-06 |
| Rank balance, operator selective checkpoint | `7a9062da3`, `7113f571c` | 2026-12-05 06:46 and 05:57 +01:00 | the measured +29.65 percent together; no claim of first |
| Liger roles for Muse Glimmer | `e07d396c3`, `5f45156b8` | 2026-12-05 05:35 and 06:08 +01:00 | the role declaration for this model family and the default wiring for offline GRPO on Hopper; the kernels are the library's and nothing is claimed about them |

Fifteen optimization entries on the Meta track in our scan of public forks on 2026-12-08; none declares this row. Two entries carry the compiled encoder method: the grammar free core is credited once, to our Mistral entry, and this entry claims the o200k grammar and its Glimmer and Spark rows. No claim of first for the compiled packer (a public entry committed a similar change on 2026-12-04), forward prefetch, the AdamW multi-tensor launch, the GC freeze, the flash kernel and the Liger kernels.

## Limits

- One launch a side and no kit block of this head. The kit needs 3 repeats; the Glimmer rows are on a relaxed list of 2.
- Loss mean, by the kit's formula at 3 repeats (allowed = max(0.5 percent of the base mean, k s sqrt(2/n)), k = 4.55, s = 0.001398 from four launch means): base mean -0.152163, head mean -0.149217, gap g = 0.002946 against a = 0.005194 allowed, a margin of 0.57. The pass probability is Phi((a - g)/d) - Phi((-a - g)/d), with Phi the normal distribution function and d = s sqrt(1 + 2/3): 0.894. With the gap taken as exact (d = s sqrt(2/3)) it is 0.976. With the Liger kernels off (the same commit with `HALO_OFFLINE_GRPO_LIGER=0`, the second head) the gap is 0.000742, the margin 0.14 and the probability 0.993 (0.99995 with the gap taken as exact).
- Liger roles move the step 1 gradient norm by 8.2 percent (1.4375 against 1.3281); loss and digests match. With the roles off (the second head): 3.081x. The packed step alone, without the other levers (kit block 1.999x), is the third.
- Hidden shapes are unmeasured. The small batch gate is in the head and unmeasured on Glimmer; without it the head read 0.84 to 0.89x at batch 2 to 4 on Qwen3-4B. Peak reserved memory is 133.09 of 139.81 GiB.
- The two Glimmer side rows are measured on this head on a shared host; the Spark side rows are not re-measured on it.

## Platforms used

Hugging Face Jobs (8x H200, three jobs, $24.67, $12.00 and $35.33; four 1x H200 jobs, $0.08, $1.41, $2.25 and $1.83; by our job driver's estimate), Modal (four 8x H200 apps, $53.78 metered; two stopped apps, about $11.60 estimated; one CPU pass) and Lovable (hosts the writeup). Baseten ran no work specific to this entry.
