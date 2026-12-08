# Submission: offline GRPO on real tokens, Muse Glimmer 30B

Track `opt-meta`. Model `meta-models/Muse-Glimmer-30B`. Team lead: @ilyas-mallah.
Code: branch `opt-meta-final-c`, commit `ebeaf3332106f1982e05f46e964dc5987fe0dab2`, base_commit `f08583f65e` (the code commit; the branch tip adds, over it, files under `competition/` (the two submission files and `competition/results/`) and one commit that changes comments and docstrings only, the parsed code of every file unchanged).

Where a figure has its raw numbers in this branch, the sentence says which folder of `competition/results/` holds them. A figure marked "not in this branch" comes from a run whose output this branch does not carry; it can be run again with the commands given, but a reader cannot check it from the files alone.

## Result

Declared kit row `muse-glimmer-30b-offline-grpo-fsdp2`, point 4096x8, 8x H200: 3.775x samples/s/GPU over the base, one launch a side after one warm-up launch a side, on Hugging Face Jobs, 2026-12-07 (`competition/results/early-test/result.md`). It is not a kit block. An earlier version of this entry, the packed step alone (its four production files are those of commit `7e299d70c` of this branch), was judged by the kit at 1.999x with 2 repeats a side (not in this branch).

| | base | head | head, Liger kernels off |
| --- | --: | --: | --: |
| samples/s/GPU | 1.5403 | 5.8153 | 4.7459 |
| ratio to base | 1x | 3.775x | 3.081x |
| median step, steps 6 to 100 | 5.1703 s | 1.3722 s | 1.6929 s |
| step 1 loss | -0.127336 | -0.127375 | -0.127398 |
| peak reserved, GiB | 112.40 | 133.09 | 133.58 |

Batch digests are equal on all five launches, step 1 loss is inside the kit's 1 percent band and every loss is finite. The Liger kernels are switched off with `HALO_OFFLINE_GRPO_LIGER=0`.

## Reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-offline-grpo-fsdp2 --point 4096x8
python competition/relaxed_repeats.py run muse-glimmer-30b-offline-grpo-fsdp2 --base f08583f65e
```

## What changed

The step padded every completion to the longest one, so pads ran through every transformer block. It now packs the real tokens of a batch into one row; loss masks and reduction are unchanged. Lines are in `halo` and `scripts` (`git diff --numstat f08583f65e ebeaf3332 -- halo scripts`; head +5,297 / -136).

| Lever | Lines | Measured delta | Raw numbers |
| --- | --: | --- | --- |
| Packed rows, chunked scorer, flash default, small batch gate | +205 / -4 | 1.999x, kit, the version without the gate | not in this branch |
| Liger kernels for norms, SwiGLU, RoPE | +231 / -11 | +17.5 percent, median step; 3.081x without them vs 3.775x with them in the same job | not in this branch (Modal, earlier tree); `early-test` for the same-job pair |
| Rank balance with selective checkpoint | +854 / -2 | +29.65 percent | not in this branch (Modal, earlier tree) |
| Forward prefetch | +27 / -1 | +7.07 percent | not in this branch (Modal, earlier tree) |
| Varlen set built once | +11 / -3 | +5.05 percent, 74.0 ms, step 1 bit equal | `competition/results/h5-arm/` |
| AdamW multi-tensor launch, cached unwrap, GC freeze | +66 / -10 | together only | none |
| Compiled encoder, packer, direct artifact | +3,903 / -105 | four CPU side rows declared; Glimmer tokenization 21.3x and data processing 23.2x measured on this head | commands below |

The checkpoint alone ran on 0 of 95 steps of its run, so it is not separable from rank balance. The host levers ran in a tree at 1.466 s a step against 1.591 s for an earlier tree in another container, so no delta is claimed for any one of them. The deltas come from different trees and containers and do not multiply to 3.775x.

Side rows, measured on this head (the kit's `compare.py`, `ebeaf3332` over `f08583f65e`, 5 repeats a side after one warm-up a side, kit checks pass, 2026-12-08, 16 pinned CPUs of a development machine that other jobs were using: 1 minute load 14 to 23 at the start and end of the two runs): Glimmer tokenization 21.3x (55.9 M tokens/s over 2.63 M) and Glimmer data processing 23.2x (61.6k rows/s over 2.66k). The machine was not quiet and the repeats moved (head 46.1 to 83.8 M tokens/s, 55.9k to 67.3k rows/s), so read the rates and the ratios together. Raw output not in this branch; to repeat: `python scripts/benchmarks/reference/compare.py run muse-glimmer-30b-tokenization-cpu16 --base f08583f65e --repeats 5`, and the same with `muse-glimmer-30b-data-processing-cpu16`. Spark tokenization 9.642x and data processing 8.072x (`muse-spark-open-tokenization-cpu16`, `muse-spark-open-data-processing-cpu16`) were measured on 2026-12-05 on an earlier version of the data stack, in a 16-core container on Modal, 3 repeats a side, and are not re-measured on this head (not in this branch). Every lever has an environment switch, listed in the manifest, except the AdamW multi-tensor launch and the cached unwrap.

## Uniqueness

Author dates of commits in this branch's history (`git log -1 --format='%h %ad' --date=iso-strict <commit>`):

| Change | Commit | Author date | What we claim |
| --- | --- | --- | --- |
| Offline GRPO scored on real tokens as one packed row | `42d07696b` | 2026-12-02 21:40 +01:00 | first: a public entry committed a similar change on 2026-12-06 |
| Compiled byte level BPE encoder, o200k grammar (side rows) | `ac8b587f6` | 2026-12-02 20:44 +01:00 | first: 6 h 24 min before the earliest other compiled encoder commit found |
| Pack and write the artifact in one pass (side rows) | `82d62d77f` | 2026-12-05 04:59 +01:00 | first, narrow: 7 h 33 min before the nearest similar public commit |
| Cached model unwrap | `8555eda63` | 2026-12-07 08:47 +01:00 | first: no public entry found by a text search on 2026-12-08 |
| Varlen set built once | `c66632907` | 2026-12-07 13:19 +01:00 | the measured 5.05 percent; no claim of first, a public entry committed a similar change on 2026-12-06 |
| Rank balance, operator selective checkpoint | `42a239426`, `0cb3d33ba` | 2026-12-05 06:46 and 05:57 +01:00 | the measured +29.65 percent together; no claim of first |
| Liger roles for Muse Glimmer | `a615b4008`, `a7b08072e` | 2026-12-05 05:35 and 06:08 +01:00 | the role declaration for this model family and the default wiring for offline GRPO on Hopper; the kernels are the library's and nothing is claimed about them |

On 2026-12-08, a review of the public forks found fifteen optimization entries on the Meta track; none declares this row. The compiled encoder core is also part of this team's `opt-mistral` submission, where its grammar free core is claimed; this entry claims the o200k grammar and its Glimmer and Spark rows. No claim of first for the compiled packer (a public entry committed a similar change on 2026-12-04), forward prefetch, the AdamW multi-tensor launch, the GC freeze, the flash kernel and the Liger kernels.

## Limits

- One launch a side and no kit block of this head. The kit needs 3 repeats; the Glimmer rows are on a relaxed list of 2.
- Loss mean, by the kit's formula at 3 repeats (allowed = max(0.5 percent of the base mean, k s sqrt(2/n)), k = 4.55, s = 0.001398 from four launch means): base mean -0.152163, head mean -0.149217, gap g = 0.002946 against a = 0.005194 allowed, a margin (gap over allowed) of 0.57. The pass probability is Phi((a - g)/d) - Phi((-a - g)/d), with Phi the normal distribution function and d = s sqrt(1 + 2/3): 0.894. With the gap taken as exact (d = s sqrt(2/3)) it is 0.976. With the Liger kernels off the gap is 0.000742, the margin 0.14 and the probability 0.993 (0.99995 with the gap taken as exact). Inputs and arithmetic: `competition/results/early-test/`.
- The Liger kernels move the step 1 gradient norm by 8.2 percent (1.4375 against 1.3281; 1.3828 with them off); step 1 loss and the digests match. The gradient norm is not a kit check.
- Hidden shapes: 4096x2 and 4096x4 ran 15 steps each without a crash or out-of-memory error, peak reserved 98.70 and 103.17 GiB, on the base path (fewer than 5 rows a rank), with no base launch and no ratio (`competition/results/hidden-shapes-x2-x4/`). Other shapes are unmeasured. The small batch gate is unmeasured on Glimmer for a gain; without it the packed step read 0.84 to 0.89x at batch 2 to 4 on Qwen3-4B (not in this branch). Peak reserved memory at 4096x8 is 133.09 of 139.81 GiB, against 112.40 for the base.
- The 1.999x block used base `db5cca3f2`, 56 commits of the competition branch before `f08583f65e`; nothing under `scripts/benchmarks/reference` differs between them. The two Glimmer side rows are measured on this head on a busy machine; the Spark side rows are not re-measured on it. Start-up and data preparation are outside the kit rate and this head does not shorten them.

## Platforms used

| Platform | What ran | How much |
| --- | --- | --- |
| Hugging Face Jobs | the 8x H200 runs of `competition/results/` and the kit block of the earlier version, plus three 1x H200 runs on Qwen3-4B and one norm microbenchmark | 8x H200: $24.67, $12.00, $35.33 and $4.67; 1x H200: $0.08, $1.41, $2.25, $1.83 (estimates from running time and the hourly price) |
| Modal | four 8x H200 apps (Liger kernels, checkpoint, balance and prefetch, a profile), two stopped apps, a CPU container pass | 8x H200: $53.78 metered, about $11.60 estimated; CPU pass $2.985 for all of the team's heads |
| Lovable | hosts the page for this entry | |
| Baseten | coding agents on open models, shared by all of the team's entries, none specific to this one; no GPU work | 351 sessions, 130.2 session hours, all entries together |
