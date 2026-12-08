# Submission: offline GRPO on real tokens, Muse Glimmer 30B

Track `opt-meta`. Model `meta-models/Muse-Glimmer-30B`. Team lead: @ilyas-mallah.
Code: branch `opt-meta-final-d`, commit `8e4f49ec7fd6c045cd895c2c464b09c33e96cc63`, base_commit `f08583f65e` (the code commit; the branch tip adds, over it, files under `competition/` only: the two submission files and `competition/results/`). The code commit is the last of two convention fixes (the offline script sets its forward-prefetch default through the environment helper, and the unwrap cache has a lower-case name; 11 lines added and 6 removed in three files outside halo/data, no change of behaviour) that follow the ten commits that replace the compiled data stack of commit `ebeaf3332`, the code commit the main row was measured on; `ebeaf3332` is an ancestor of this branch.

Where a figure has its raw numbers in this branch, the sentence says which folder of `competition/results/` holds them. A figure marked "not in this branch" comes from a run whose output this branch does not carry; it can be run again with the commands given, but a reader cannot check it from the files alone.

## Result

Declared kit row `muse-glimmer-30b-offline-grpo-fsdp2`, point 4096x8, 8x H200: 3.775x samples/s/GPU over the base, one launch a side after one warm-up launch a side, on Hugging Face Jobs, 2026-12-07 (`competition/results/early-test/result.md`), on commit `ebeaf3332`. This branch's code commit has not run on a GPU: it differs from `ebeaf3332` in the data stack, which this row does not run, and in the two convention fixes, which leave the environment of the launch and every digest of its data unchanged (see Limits). It is not a kit block. An earlier version of this entry, the packed step alone (its four production files are those of commit `7e299d70c` of this branch), was judged by the kit at 1.999x with 2 repeats a side (not in this branch).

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

The step padded every completion to the longest one, so pads ran through every transformer block. It now packs the real tokens of a batch into one row; loss masks and reduction are unchanged. Lines are in `halo` and `scripts` (`git diff --numstat f08583f65e 8e4f49ec7 -- halo scripts`; head +7,093 / -137 in 54 files, five of them prebuilt libraries that count no lines).

| Lever | Lines | Measured delta | Raw numbers |
| --- | --: | --- | --- |
| Packed rows, chunked scorer, flash default, small batch gate | +205 / -4 | 1.999x, kit, the version without the gate | not in this branch |
| Liger kernels for norms, SwiGLU, RoPE | +231 / -11 | +17.5 percent, median step; 3.081x without them vs 3.775x with them in the same job | not in this branch (Modal, earlier tree); `early-test` for the same-job pair |
| Rank balance with selective checkpoint | +854 / -2 | +29.65 percent | not in this branch (Modal, earlier tree) |
| Forward prefetch | +27 / -1 | +7.07 percent | not in this branch (Modal, earlier tree) |
| Varlen set built once | +11 / -3 | +5.05 percent, 74.0 ms, step 1 bit equal | `competition/results/h5-arm/` |
| AdamW multi-tensor launch, cached unwrap, GC freeze | +66 / -10 | together only | none |
| Compiled encoder, packer, direct artifact, native Parquet decoder, header-only tokenizer backend, committed libraries | +5,703 / -106 (`halo/data`, 34 files) | four CPU side rows declared; Glimmer tokenization 62.5x and data processing 58.3x measured on this stack | commands below |

The lever rows count the lines of their own commits and add to +1,394 / -31; the head has +1,390 / -31 outside `halo/data`, because a later commit shortens comments in three of those files (9 fewer added lines) and the two convention fixes add 5. The checkpoint alone ran on 0 of 95 steps of its run, so it is not separable from rank balance. The host levers ran in a tree at 1.466 s a step against 1.591 s for an earlier tree in another container, so no delta is claimed for any one of them. The deltas come from different trees and containers and do not multiply to 3.775x.

Side rows (the kit's `compare.py`, `f08583f65e` as base, 5 repeats a side after one warm-up a side, kit checks pass, 2026-12-08, 16 pinned CPUs of a development machine). Head: the ten commits of this stack on a tree whose Python files equal those of `85cc85d53` apart from comments and docstrings; this code commit adds two commits over `85cc85d53`, in `halo/env.py`, `halo/models/introspection/unwrapping.py` and `scripts/training/grpo/offline.py`, none in `halo/data`. The host was quiet: 1 minute load 5 at the start and 10 to 18 during the runs, and the base rate held at 3.7 to 4.0 M tokens/s. Glimmer tokenization 62.5x (251.1 M tokens/s over 4.02 M; head repeats 246.3 to 263.4 M) and Glimmer data processing 58.3x (216.9k rows/s over 3.72k; head repeats 210.1k to 227.3k). In the same session the stack of `ebeaf3332` read 21.1x (84.4 M tokens/s) and 21.4x (85.8k rows/s), so this stack is 2.98x and 2.53x over it. Raw output not in this branch; to repeat: `python scripts/benchmarks/reference/compare.py run muse-glimmer-30b-tokenization-cpu16 --base f08583f65e --repeats 5`, and the same with `muse-glimmer-30b-data-processing-cpu16`. Spark tokenization 9.642x and data processing 8.072x (`muse-spark-open-tokenization-cpu16`, `muse-spark-open-data-processing-cpu16`) were measured on 2026-12-05 on an earlier version of the data stack, in a 16-core container on Modal, 3 repeats a side, and are not re-measured on this head (not in this branch). Every lever has an environment switch, listed in the manifest, except the AdamW multi-tensor launch and the cached unwrap.

## Uniqueness

Author dates of commits in this branch's history, preserved from the original commits (`git log -1 --format='%h %ad' --date=iso-strict <commit>`); an author date is the date the commit records:

| Change | Commit | Author date | What we claim |
| --- | --- | --- | --- |
| Offline GRPO scored on real tokens as one packed row | `42d07696b` | 2026-12-02 21:40 +01:00 | first: a public entry committed a similar change on 2026-12-06 |
| Chunked scorer as the default for the packed step | `d44f4485e` | 2026-12-03 19:32 +01:00 | first: a public entry committed a similar change on 2026-12-06 |
| Flash kernel as the default for the packed step (the kernel is the image's) | `ace7c4b24` | 2026-12-03 20:13 +01:00 | first: a public entry committed a similar change on 2026-12-06 |
| Compiled byte level BPE encoder, o200k grammar (side rows) | `3929270fe` | 2026-12-07 13:52 +01:00 | no claim of first |
| Pack and write the artifact in one pass (side rows) | `82d62d77f` | 2026-12-05 04:59 +01:00 | no claim of first |
| Cached model unwrap | `8555eda63` | 2026-12-07 08:47 +01:00 | no claim of first; it removes four recursive unwraps a step (the 22 to 30 ms is an estimate, measured only together with the other host levers) |
| Varlen set built once | `c66632907` | 2026-12-07 13:19 +01:00 | the measured 5.05 percent; no claim of first, a public entry committed a similar change on 2026-12-06 |
| Rank balance, operator selective checkpoint | `42a239426`, `0cb3d33ba` | 2026-12-05 06:46 and 05:57 +01:00 | the measured +29.65 percent together; no claim of first |
| Liger roles for Muse Glimmer | `a615b4008`, `a7b08072e` | 2026-12-05 05:35 and 06:08 +01:00 | the role declaration for this model family and the default wiring for offline GRPO on Hopper; the kernels are the library's and nothing is claimed about them |

On 2026-12-08, a review of the public forks found seventeen optimization entries on the Meta track; none declares this row. The compiled encoder core is also part of this team's `opt-mistral` submission. This entry's stack implements the o200k grammar and carries the Glimmer and Spark rows. No claim of first for the compiled packer (a public entry committed a similar change on 2026-12-04), the header-only tokenizer backend and the native Parquet decoder (public entries committed similar changes on 2026-12-04), the committed libraries, forward prefetch, the AdamW multi-tensor launch, the GC freeze, the flash kernel and the Liger kernels, which are used as in public code.

## Limits

- One launch a side and no kit block of this head. The kit needs 3 repeats; the Glimmer rows are on a relaxed list of 2. The one launch a side was run on `ebeaf3332`; this code commit has not run on a GPU.
- The swap does not reach the main row's launch. The launch reads `canonical.jsonl` through the dataset loader's JSON builder (the Parquet decoder is reached only for a `.parquet` input), renders the rows with the model's chat template and tokenizes them with the model's Hugging Face tokenizer through the map pool. The compiled encoder is built only for the text mode of the data preparation tool (`halo/data/preprocessed/tokenization.py`), which neither the launch nor the kit's data step for this row calls (that step writes the pinned source file as text and runs no tokenizer). The launch imports the eight changed modules and runs none of their functions: a function-entry trace of its three data passes, taken on `ebeaf3332` and on this code commit, enters only code that executes when the modules are imported (module and class bodies and one generator expression). The files that define the data stream (`coordinated_map.py`, `map_cache_key.py`, `text_rows.py`, `prompt_completion.py`, `rejected_rows.py`, `loading.py`, `corpus.py`, `data_setup.py`, `group_rows.py`, `group_sampler.py` and `collators/offline_grpo.py`) and the whole kit are byte identical in `ebeaf3332` and this code commit; four more launch files differ in comments and docstrings only. Three launch files differ in the two convention fixes: `scripts/training/grpo/offline.py` sets its forward-prefetch default with a new helper of `halo/env.py` that runs the same `os.environ.setdefault` (the variable reads `1` when unset and keeps any value already set; checked in fresh processes with it unset, `0`, `1`, empty and `false`, on this code commit and on `85cc85d53`, with the same result), and `halo/models/introspection/unwrapping.py` renames its cache (the same syntax tree up to that name). On a CPU, the five digests of those passes, the four map cache keys, the kit's data step digest (`41fa6a12783b...`) and the digest of the first 100 micro-batches of 8 ranks (`33efa298a818...`, the string the GPU launches carry) equal the values of `ebeaf3332`. The digests do not see padding, the 1,792 of 8,192 train rows that no micro-batch of 100 steps takes (the pass digests do), or the time and memory of the in-launch data passes; the byte identity of the stream files covers those. No GPU read of this code commit exists: the main row numbers of this entry are those of `ebeaf3332`, the code commit of the same line before the swap.
- Loss mean, by the kit's formula at 3 repeats (allowed = max(0.5 percent of the base mean, k s sqrt(2/n)), k = 4.55, s = 0.001398 from four launch means): base mean -0.152163, head mean -0.149217, gap g = 0.002946 against a = 0.005194 allowed, a margin (gap over allowed) of 0.57. The pass probability is Phi((a - g)/d) - Phi((-a - g)/d), with Phi the normal distribution function and d = s sqrt(1 + 2/3): 0.894. With the gap taken as exact (d = s sqrt(2/3)) it is 0.976. With the Liger kernels off the gap is 0.000742, the margin 0.14 and the probability 0.993 (0.99995 with the gap taken as exact). Inputs and arithmetic: `competition/results/early-test/`.
- The Liger kernels move the step 1 gradient norm by 8.2 percent (1.4375 against 1.3281; 1.3828 with them off); step 1 loss and the digests match. The gradient norm is not a kit check.
- Hidden shapes: 4096x2 and 4096x4 ran 15 steps each without a crash or out-of-memory error, peak reserved 98.70 and 103.17 GiB, on the base path (fewer than 5 rows a rank), with no base launch and no ratio (`competition/results/hidden-shapes-x2-x4/`). Other shapes are unmeasured. The small batch gate is unmeasured on Glimmer for a gain; without it the packed step read 0.84 to 0.89x at batch 2 to 4 on Qwen3-4B (not in this branch). Peak reserved memory at 4096x8 is 133.09 of 139.81 GiB, against 112.40 for the base.
- The 1.999x block used base `db5cca3f2`, 56 commits of the competition branch before `f08583f65e`; nothing under `scripts/benchmarks/reference` differs between them. The two Glimmer side rows are measured on this stack on a quiet host; the Spark side rows are not re-measured on it. Start-up and data preparation are outside the kit rate and this head does not shorten them.

## Platforms used

| Platform | What ran | How much |
| --- | --- | --- |
| Hugging Face Jobs | the 8x H200 runs of `competition/results/` and the kit block of the earlier version, plus three 1x H200 runs on Qwen3-4B and one norm microbenchmark | 8x H200: $24.67, $12.00, $35.33 and $4.67; 1x H200: $0.08, $1.41, $2.25, $1.83 (estimates from running time and the hourly price) |
| Modal | four 8x H200 apps (Liger kernels, checkpoint, balance and prefetch, a profile), two stopped apps, a CPU container pass | 8x H200: $53.78 metered, about $11.60 estimated; CPU pass $2.985 for all of the team's heads |
| Lovable | hosts the page for this entry | |
| Baseten | coding agents on open models, shared by all of the team's entries, none specific to this one; no GPU work | 351 sessions, 130.2 session hours, all entries together |
