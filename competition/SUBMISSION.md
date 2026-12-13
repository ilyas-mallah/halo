# Submission

**Summary**
- Main row `qwen3-4b-offline-grpo-1gpu` (offline GRPO step time, one H200): kit speedup **3.655x** (3.980x at 6144x1, 3.356x at 6144x8), `pass: true`, 5 repeats a side, commit `498db41b5`, files in `competition/results/final-5-repeats-498db41b/`.
- Five changes, all code defaults inside `halo/`: unpadded step, checkpoint relief, length-bucketed step graph, varlen-once, sm12x sdpa pick. The kit and the row config are untouched (`git diff 12fac07e1 HEAD -- scripts/benchmarks/` is empty).
- The measured commit sits in the private pre-rewrite history, not in this branch; this history is a rewrite with equal trees apart from the listed comment edits, and `halo/` here is AST-equal to the measured commit apart from comments, docstrings and two plan-table provenance strings.
- The judged read is the kit's `loss_mean`: 34.4% and 5.8% of its allowance used in the block. One block is one draw; a first 3 repeat run on another machine failed it at 6144x8 (kept in `competition/results/`).
- Limits: H200 only, two points measured, the step graph at batch 1 only and off for a row over 1,536 tokens, eager launches not bitwise repeatable (see Limits).
- Extra rows (SFT 1.512x with a kit block; CPU rows and LoRA as development measurements without result files here) follow the main row.

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507 (revision `cdbee75f17c01a7cc42f958dc650907174af0554`)
- Category (optimization tracks): other (a step-time row of method `grpo-offline`; the kit maps `async-rl` to four other models only)
- Reference row (optimization tracks): `qwen3-4b-offline-grpo-1gpu`, one H200, samples/s/GPU, points 6144x1 and 6144x8
- Best-use tracks: modal, lovable, baseten
- Team lead: @ilyas-mallah
- Branch of the public fork that holds the final code: `opt-hf-final`

Extra rows in the same branch: `qwen3-4b-sft-1gpu` (step time), `qwen3-4b-tokenization-cpu16`, `qwen3-4b-data-processing-cpu16`, `qwen3-4b-sft-lora-1gpu`.

## What changed and why

The offline GRPO step pads each batch to its own longest prompt and longest completion (the 6144 of the row's points is the completion length cap, not a padded width), recomputes every decoder layer in the backward pass and, at batch 1, is bound by the host: a step of 125.8 ms holds 42.9 ms of GPU work in the trace.† Five changes remove those costs. All are code defaults inside Halo; the row config and the kit are unchanged.

| Change | What it does | Where | Lines added |
| --- | --- | --- | ---: |
| Unpadded step (GR1) | Scores the batch's own tokens through the packed scorer, one row per document, instead of the padded batch. Refuses batch 1, `sdpa`, FA4, pipeline and context parallel. An unpinned offline run loads the loader's attention kernel (FA3 on Hopper). | `halo/trainers/grpo/offline/unpadded_rows.py`, `halo/trainers/grpo/logprob_scoring.py` | 101 |
| Checkpoint relief (G2) | Reads free memory before each forward and runs the configured `gradient_checkpointing` only on the layers whose activations the free memory minus a 20 GiB margin cannot hold; falls back to the configured policy when the budget cannot be read. Refuses MoE and more than one rank. | `halo/trainers/grpo/offline/checkpoint_relief.py` | 290 |
| GRPO step graph | Captures the whole batch-1 step (forward, backward, clip) once per length bucket (256, 512, 768, 1024, 1536 tokens; the row's longest is 1,521) and replays the graph of the row's bucket. A row padded to its bucket gives the same loss and gradients on CPU to 1e-5 (test on the real trainer); on the H200 a graph replay differs from eager by up to 0.0131 loss in one of 12 steps, and two eager launches differ by up to 0.0050 (not bitwise repeatable), so the artifact's own verdict reads `NUMERICS BREACH` (see Limits). The judged read is the kit's `loss_mean`. The scheduled `min_log_prob` floor is a device scalar copied into the capture at each replay. Captured at step 3. Batch 1 only; `HALO_GRPO_STEP_GRAPH=0` switches it off. | `halo/trainers/grpo/offline/step_graph_buckets.py` | 199 |
| Varlen-once | On the unpadded path (6144x8) builds the flash varlen set (`cu_seqlens`, max length) once per forward from the host's document spans through the packed-row markers and passes it to every layer. A non-flash backend is refused once with a logged line. `HALO_GRPO_VARLEN_ONCE=0` switches it off. | `halo/trainers/grpo/packed_forward.py` | 31 |
| sm12x sdpa pick | On a compute capability 12 card an unpinned attention loads sdpa, because the image's FlashAttention-2 carries no binary for it. Nothing changes on sm90, sm100, sm103 and sm110. | `halo/hardware.py`, `halo/models/attention/selection.py` | 24 |

At 6144x8 the unpadded step alone reads 2.191x over the base (3 repeats, `competition/results/gr1-only-3-repeats/`), with relief 3.066x on head `8244cb46b` (5 repeats, `competition/results/ogrpo-5-repeats-8244cb46b/`), and the measured head, with varlen-once added, 3.356x. At 6144x1 the relief reads 2.018x without the graph, the graph head 3.967x (3 repeats, `competition/results/graph-6144x1-3-repeats/`) and the measured head 3.980x. These come from different machines, jobs and repeat counts, so no ratio between them is the factor of one change.

The branch also carries the SFT step stack (whole-step CUDA graph, grouped clip and AdamW launch tables, FP8 decoder projections with one bf16 warm-up step, fused add and RMSNorm, RMSNorm backward, bf16 loss fork, cuBLASLt plan table), a compiled byte pair encoder, a page-parallel Parquet reader and lazy imports at start-up. Of these, the single-rank clip and the RMSNorm backward run on the GRPO step; no gain of either is isolated there. Over the base, `halo/` has +11,547 / -347 lines in 82 files without the two plan tables (+1,314 lines of JSON), by `git diff --numstat 12fac07e1 HEAD`.

Counting basis of the column "Lines added": added lines of the named files by `git diff --numstat 12fac07e1 HEAD` (`unpadded_rows.py` 82 new lines and `logprob_scoring.py` 19; `checkpoint_relief.py` 290; `step_graph_buckets.py` 199; `packed_forward.py` 31; `hardware.py` 21 and `selection.py` 3). The step graph also runs on the 470 line `halo/trainers/loop/step_graph.py` mixin of the SFT step graph. The five changes add 645 lines of the 11,547; the rest is the SFT, CPU and start-up stack of the extra rows, whose levers are installed from `scripts/training/sft.py` and `halo/trainers/sft.py` (see the Differences table).

## Result

Kit `compare.py run qwen3-4b-offline-grpo-1gpu --repeats 5`, whole row, kit files and head unmodified, one H200, 2026-12-08, 24 launches, kit wall 1,650 s, verdict `pass: true`, every check passes at both points. Commit `498db41b54801c64fed257857960e8544cb963ee` over base `12fac07e14228bdd873c2dd06283f4f0325bb36f`: **3.655x** geometric mean (+265.5%; 3.9795 and 3.3562 at the two points), baseline 7.23, value 26.4 samples/s/GPU, seed 42, both points outside noise. The block in `submission.yaml` is copied from the kit's `report.txt`. It was measured on commit `498db41b54801c64fed257857960e8544cb963ee`, which sits in the private pre-rewrite history (branch `opt-hf-final` of the private repository, kept untouched) and is not an ancestor of this branch: this history is a rewrite with equal trees apart from the edits listed here. Its twin in this history is `45cc1471c`: `halo/` is AST-equal to the measured commit ignoring comments and docstrings, and differs by comment lines in three `.py` files and by one provenance key and one provenance string in the two plan-table JSON files. This head differs from `498db41b` in `halo/` only by comments, docstrings and those two provenance edits (10 files, +28 / -27 lines by `git diff --numstat` in the private history); the rest of the difference is docs, the manifest, result files and a few lines of test code.

| Point | Base samples/s/GPU | Head samples/s/GPU | Speedup | Noise margin | `loss_mean` gap / allowed (used) | Peak GiB base / head |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| 6144x1 (seq 6k, batch 1) | 4.56 | 18.2 | 3.980x | 0.025 | +0.000294 / 0.000853 (34.4%) | 31.5 / 61.5 |
| 6144x8 (seq 6k, batch 8) | 11.5 | 38.5 | 3.356x | 0.010 | -0.000195 / 0.003343 (5.8%) | 31.6 / 45.9 |
| geometric mean | 7.23 | 26.4 | 3.655x | | | |

Speedups are medians over the 5 repeats. Head rates at 6144x1: 18.16, 18.24, 18.01, 18.09, 18.18; at 6144x8: 38.48, 38.44, 38.50, 38.56, 35.40 (one slower repeat). Median seconds from launch to the end of step 1, base / head: 40.3 / 24.9 and 41.7 / 27.2. Checks on every repeat: finite_loss, batch_digests, step1_loss, loss_mean. Update record 398 / 398 parameters at both points. Graph check, a required step of the run: all 6 head launches at 6144x1 log `5 bucket graphs captured` and none logs `Step graph off`; the 6 head launches at 6144x8 hold no `HALO_GRPO_VARLEN_ONCE is not taken` line. Files: `competition/results/final-5-repeats-498db41b/` (`result.json`, `report.txt`, `graph-check.txt`).

Earlier kit runs of the main row, each on an earlier head, 2026-12-07 (files in `competition/results/`): head `8244cb46b` (no step graph), whole row, 5 repeats, PASS with result block, 2.487x, `loss_mean` -0.000333 / 0.004864 at 6144x8 (`ogrpo-5-repeats-8244cb46b/`); graph head `53479b829`, 6144x1 only, 3 repeats, PASS (no result block for a subset), 3.967x, steady step 152.8 ms eager and 49.7 ms graph, `loss_mean` +0.000259 / 0.001028 (`graph-6144x1-3-repeats/`, `graph-determinism/`); head `8244cb46b`, whole row, first machine, 3 repeats, FAIL on `loss_mean` at 6144x8, no result block, 2.510x, -0.002655 / 0.001882 (`first-3-repeat-run-failed-loss-mean/`); unpadded step only (relief off), 6144x8, 3 repeats, PASS (subset), 2.191x, -0.001626 / 0.005931 (`gr1-only-3-repeats/`); varlen-once, 12 steps at 6144x8, 1 repeat, determinism read: all 12 losses and grad norms equal with the flag on and off, steady step 243.7 to 215.6 ms (1.131x) (`varlen-once-determinism/`).

Extra row, SFT step time: kit `compare.py run --repeats 3 --points 1024x1,16384x1,4096x4`, head `8244cb46b`, one H200, 2026-12-07, verdict `pass: true`, every check passes (`competition/results/sft-3-repeats-three-points/`). Tokens/s/GPU base to head: 1024x1 7,187.5 to 16,035.6 (2.231x), 16384x1 13,895.4 to 16,617.7 (1.196x), 4096x4 19,307.2 to 25,005.1 (1.295x); geometric mean **1.512x** over these three chosen points, not a kit row gain: 4096x4 is not a point of the row (the row has 4096x1 and 4096xmax) and the kit printed no result block; `loss_mean` uses 47.6 to 52.4% of its allowance. Of the row's 12 points only 2 (1024x1 and 16384x1) have a 3 repeat run; one repeat screens of two ancestor heads read 1.345x and 1.377x over nine points (steps only, not kit verdicts).† Side rows, on a Modal 16-core CPU container, 3 repeats a side, kit checks pass, an earlier head over base `f08583f65`:† tokenization 14.27x (35.933 s to 2.518 s), data processing 14.14x (38.400 s to 2.715 s). The LoRA row reads 1.3164x over 12 keys, 1 launch a side, no kit result block.†

† Figures marked † come from our development runs; their result files are not in this branch.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu --point 6144x8
```

The same command runs on the base and on the head. One GPU, measured on an H200, 10 minutes at most (the data build, about 45 s, plus one launch of about 83 s for the head and 126 s for the base; not timed from an empty root). `git diff 12fac07e1 HEAD -- scripts/benchmarks/` is empty (kit, `rows.yaml` and the row config are byte identical to the base's). Kit run: one NVIDIA H200, CUDA 13.0, torch 2.11.0+cu130, transformers 5.24.1, NGC PyTorch 26.03 image. The kit result block, 5 repeats a side (1,598 s of launches):

```bash
python scripts/benchmarks/reference/compare.py run qwen3-4b-offline-grpo-1gpu \
  --base 12fac07e14228bdd873c2dd06283f4f0325bb36f --repeats 5 \
  --root "$SCRATCH/ref-run" --out "$SCRATCH/ref-out" --timeout 600
python scripts/benchmarks/reference/compare.py report "$SCRATCH/ref-out"
```

## What it builds on

The compiled byte pair encoder, the Parquet reader and the SFT step stack are our own earlier work. The offline GRPO changes build on the organizers' packed scorer (`packed_forward` and the packed-row markers) and on the FlashAttention 3 varlen kernel (Dao-AILab) that it calls. The entry adds the host-side derivation of document spans, the minimum-share gate of the unpadded step, the varlen set built once per forward, the checkpoint relief and the length-bucketed step graph.

## Limits

| Limit | Fact |
| --- | --- |
| `loss_mean`, measured head | The kit's 5 repeat block passed: 6144x1 gap +0.000294 against 0.000853 allowed (34.4%), 6144x8 gap -0.000195 against 0.003343 (5.8%). One block is one draw: the allowance follows the scatter of the base launches in the run, so the judges' own draw can give another verdict. |
| A first 3 repeat run failed | Head `8244cb46b`, one machine: at 6144x8 the head mean was -0.119507 and the base mean -0.116852, gap -0.002655 against 0.001882 allowed, no result block; the head's three launches all sat below the base's three. Two other machines passed the same head (gaps -0.001626 and -0.000333 against 0.005931 and 0.004864 allowed) because their launches scattered more. Of four kit judgements of the 6144x8 loss check, one failed and three passed. |
| Pass probability | Resampling of the measured block: the kit's `check_loss_mean` over every 3 of the 5 launches of each side (10 x 10 subsets) of `result.json` passes in 100 of 100 subsets at 6144x1 and at 6144x8, and over all 5 launches at both points (`competition/results/final-5-repeats-498db41b/resample-3-of-5.txt`). It is one machine's draw resampled, not independent evidence of another draw. Estimated for the earlier heads at 3 repeats:† at 6144x8 0.967 parametric and 0.926 bootstrap, pooled over three machines as one population (11 base and 8 head launches), which is optimistic because the machines differ in scatter; at 6144x1 for the graph head 0.929 and 0.864; both points 0.898 and 0.800 with independence assumed. At 5 repeats the 6144x1 figures fall to 0.830 and 0.852. The judges pass or fail on their own draw, and more repeats do not remove a constant shift. |
| Cause of the shift | The unpadded step changes step 1 loss (0.114841 against 0.114651). The relief is bitwise neutral over 10 steps, and with the unpadded step off step 1 equals the base's.† That supports its flash varlen attention as the source of the 100-step shift; it is not isolated, because no kit run with the unpadded step off exists. 6144x1 gets no unpadded-step gain (batch 1 has no padding). |
| Eager is not repeatable | Two eager launches at 6144x1 agree at steps 1 and 2 and differ from step 3 on with the determinism settings on (up to 5.5e-4 in loss in one read, 0.0050 in another). A bitwise check of the graph against eager is impossible; over 12 steps the graph differs from eager by up to 0.0131 in one step (the `compare-stdout.txt` in `competition/results/graph-determinism/`). The judged read is the kit's `loss_mean` over repeats. |
| Window and capture | The step graph is captured at step 3 and the kit's rate window starts at step 6 (`MEASURED_FROM_STEP`, `scripts/benchmarks/reference/recording.py:38`), so the capture time lies outside the kit clock by construction. A row over 1,536 tokens turns the graph off for the rest of the run, and 6144x1 then reads about 2.0x (the relief without the graph, 2.018x). |
| Hardware and points | Measured on an H200 only, at two points (6144x1, 6144x8); batches 2 to 7 and H100 are unmeasured. On a compute capability 12 card the unpadded step declines (sdpa) and no speed is measured. CUDA graph capture and the memory reads run in kit runs only; the CPU tests mock them. |
| Scope and memory | Step graph: batch 1, `sdpa`, the full-logits scorer, no live reference; any other case or a row over 1,536 tokens logs `Step graph off` and runs eager; off above 105.3 GiB peak. Peak 61.5 GiB at 6144x1 against 31.5, 45.9 GiB at 6144x8 against 31.6, inside 140 GiB. Varlen-once was read on one machine over 12 steps. The sm12x pick was smoke-tested on one RTX PRO 6000 for 12 steps per point: the head runs both points, the base fails there with `no kernel image is available`; no kit pair and no speed number on that card.† |
| SFT | Of the row's 12 points only 2 (1024x1 and 16384x1) have a 3 repeat run; 4096x4 is not a row point. The FP8 forward puts the head's loss about +0.24% above the base from step 2 on. FP8 linears need Hopper or newer and decline per projection (68 of 238 run FP8 at 1024x1). 32768-token points fit on neither side. |
| CPU rows | Measured on a Modal 16-core container; the judges' CPUs differ. 294 of 100,000 rows take the stock tokenizer with the same ids. The compiled encoder handles only the Qwen3 letter-run grammar and needs a C compiler. |
| Lines of code | The step core of the SFT stack is 5,425 lines for +37.7% on the SFT row, 0.69% per 100 lines;† the step graph is 199 lines. Several SFT pieces have no isolated gain: pipelined AdamW, the outlier channel split, the FP8 emit, both plan tables, the static capacity head, the step tail, `gc.freeze`. |

What did not work:† Liger fused linear cross entropy on the SFT row (modelled 0.85 to 0.87x at 1024x1, blocked by host syncs in the step graph; not shipped). The FP8 plan table (in situ -0.1 to +1.3% at 16384 tokens, 0.2 to 3.9% slower at 4096 and 8192; off by default). FP8 emit on its own branch (step 0.9848 s to 1.3070 s and +13.6 GiB at 16384x1; a later version ships on with no isolated pair). The outlier channel split (replaced by the warm-up step; no speed gain). A first step graph build that declined at capture on the real trainer, because its CPU tests stubbed the predicate (its 0.895 ratio was eager against eager). bf16 head tiles in the GRPO head (closed 41% of the step 1 loss gap, not the `loss_mean` shift; not merged). Boundary FP8 and head weight-gradient kernels (never run on a GPU, not in the head). The unpadded step without relief reads 2.191x, slower than with relief, with the same shift (`competition/results/gr1-only-3-repeats/`).

## Differences from the base

Every difference that could change a hidden test or a run condition. All switches are code defaults inside Halo; the row configs set none of them.

| Difference | What and why |
| --- | --- |
| Entry points | `scripts/training/grpo/offline.py` (+8/-2) and `scripts/training/sft.py` (+89/-10): they install the offline GRPO relief and, on the SFT row, the FP8 and plan-table installers. |
| FP8 | Attention q, k, v, o and MLP gate, up, down of blocks 1 to 34 (238 modules), forward and backward; the cost model declines small shapes. `sft_fp8_warmup_steps` 1 (step 1 in bf16, step 1 loss equals the base's), `sft_fp8_linears` auto, `sft_fp8_backward` fp8, `sft_fp8_outlier_share` 0.0016 on q, o, down. `HALO_S12_EMIT8` on (`=0` runs stock). |
| Plan tables | `HALO_SFT_GEMM_PLANS` on (63 shapes, sets `CUBLASLT_WORKSPACE_SIZE` 65536 KiB, stock heuristic on any mismatch); `HALO_SFT_FP8_GEMM_PLANS` off. A ctypes cuBLASLt binding launches the recorded algorithm. |
| Norms, loss, metrics | `HALO_FUSED_ADD_NORM` and `HALO_RMS_NORM_BACKWARD` on (the backward binds for every Liger RMSNorm in the process, GRPO rows included). The loss kernel takes bf16 logits, the divisor is clamped to at least 1, the entropy metric is not computed: logged diagnostics change, the loss does not. |
| Start-up and data | `HALO_LOAD_READAHEAD` on; `HALO_TOK_GC_FREEZE` on; `gc.freeze()` after load. `HALO_PARQUET_PAGES` on, `HALO_DIRECT_ARTIFACT` on (packed Arrow stream written directly), `HALO_NATIVE_BPE_LIBRARY` names the built encoder; a C encoder and page reader build when a launch first needs them and fall back to stock. Artifact bytes and batch digests equal stock in a 40-cell hidden-input matrix. One log line per start-up phase, one `HALO_COMPILED_STATUS` line per library. |
| Step graphs | SFT: capture after two eager steps plus the warm-up. Offline GRPO: `HALO_GRPO_STEP_GRAPH` on at batch 1 only, five graphs captured at step 3; the relief reserves the graph's memory margin only where the graph runs; batch 8 unchanged. |
| Offline GRPO | `HALO_UNPADDED_GRPO` on, `HALO_UNPADDED_MIN_SHARE` 0.10, `HALO_CKPT_RELIEF` on. The relief overrides the YAML `gradient_checkpointing` on the layers that fit. `HALO_GRPO_VARLEN_ONCE` on at the unpadded path (a non-flash backend logs `HALO_GRPO_VARLEN_ONCE is not taken` once and runs as before). |
| sm12x pick | On compute capability 12.x an unpinned attention is sdpa and `is_blackwell_gpu` is false (it was `major >= 10`); other architectures unchanged; a pinned `attn_implementation` is left as set. |
| Sensitive paths | Edited: `halo/trainers/sft.py`, `halo/trainers/parallelism/grad_clipping.py`, `halo/trainers/parallelism/mode_setup.py`, `halo/trainers/distributed_trainer.py`, `halo/trainers/loop/step_graph.py`, `halo/trainers/metrics/world_metrics.py`. The single-rank clip reaches every trainer on the mixin; on the GRPO row it computes the step 1 grad norm in fp32. |
| Tests and files | Over the base at this head 41 organizer test files are edited and 77 are new (+15,220 / -83 lines, `git diff --numstat 12fac07e1 HEAD -- tests`). Tests are not scored. New: `competition/submission.yaml`, `competition/SUBMISSION.md`, `competition/results/`. No kit, `rows.yaml` or row config differs from the base. |

## Third-party materials

`Qwen/Qwen3-4B-Instruct-2507` at `cdbee75f17c01a7cc42f958dc650907174af0554` (every row). `openbmb/UltraFeedback`, train, `ultrachat.jsonl` at `40b436560ca83a8dba36114c22ab3c66e43f6d5e`, first 2,048 groups with four distinct ratings, sha256 `41fa6a12783ba30cac5276b7bb7eaa9315932d2f5ab6157a51f372f50841f5b5` (main row). `HuggingFaceH4/ultrachat_200k`, `train_sft` at `8049631c405ae6576f93f445c6b8166f76f5505a` (SFT and LoRA rows). `HuggingFaceFW/fineweb-edu`, `sample-10BT` at `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`, first 100,000 rows of `sample/10BT/000_00000.parquet` (CPU rows). Runtime: PyTorch 2.11.0+cu130 (NGC 26.03 image), Triton 3.6.0, transformers 5.24.1, tokenizers 0.23.1, pyarrow 24.0.0, datasets 5.0.1, safetensors 0.8.0 (pinned by `uv.lock`; this branch adds none), FlashAttention FA2 v2.8.3.post1 and FA3 at `c46b8144f2d5039d3d3de05da1b668325130bb35` (source builds in the Halo Dockerfile). Liger-Kernel 0.8.4: the loss fork derives from its cross entropy kernel and the RMSNorm backward replaces its own.

## Platforms used

| Platform | What ran | Amount |
| --- | --- | --- |
| Modal | A CPU container read of tokenization and data processing (16 cores, 3 repeats a side); a study of the FlashAttention backward, 3 runs | $0.380 for the container read; the study in Open items |
| Lovable | Hosts the writeup page: result table, limits, reproduce command | one page |
| Baseten | Model APIs served open models as coding-agent models for review, equality fuzz and measurement of the data processing code (128 fuzz comparisons; a 40-cell hidden-input matrix on an earlier build, every artifact byte equal to stock except two small metadata files). No sandboxes, rollouts or data generation. | in Open items |
| Nebius | Kit runs on one H200 VM (head `8244cb46b`), plain compute, no Nebius track claimed: GRPO 3 and 5 repeats, unpadded-step-only arm, determinism A/B, SFT 3 repeats | $2.89 |
| Hugging Face Jobs | Single-H200 jobs (and one RTX PRO 6000 smoke job), plain compute, no Hugging Face track claimed; the measured block took 1,735 s with setup ($2.42) | total in Open items |
| Shared CPU server | Tokenization and data processing timing on one CPU die (AMD Ryzen 9 9950X3D) | about 13 min of timed holds |

## AI tooling

Coding agents ran under the participant's direction: Claude Code (claude-sonnet-5-5 and claude-opus-5-5), Mistral Vibe (DeepSeek V4.1 Flash and GLM 5.3 Flash, hosted by Mistral) and Codex (gpt-6.2-sol), as in the `agents` field of `submission.yaml`; open models on Baseten Model APIs served as review agents. Every commit is authored by the participant.

## Acknowledgment

Qwen, the UltraFeedback and UltraChat authors, the FineWeb-Edu team, the Liger-Kernel and FlashAttention authors, the Halo team for the kit and the base, and Modal, Lovable, Baseten and Nebius for the platforms.

- Rules read and accepted by: @ilyas-mallah, <YYYY-MM-DD>

## Open items

For the team lead; delete this list in the final commit. Rules acknowledgment (date), writeup page address and trajectories archive address in `submission.yaml`. Question to the admins: which row the organizers' reference run uses. Spend figures: Baseten, the Modal FlashAttention study, the Hugging Face Jobs total. `final_review: true` in the final commit only, with both files complete and the writeup public.
