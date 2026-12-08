# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold.
The one exception is the table of extra measured rows at the end: those are other rows, measured as evidence
(reference/rules.md R7.11), not the manifest's result block. -->

index of reports: optimization/inkling/reports/README.md

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: modal, lovable, baseten (see Platforms used)
- Team lead: <!-- TODO the participant's GitHub handle -->
- Branch of the public fork that holds the final code: <!-- TODO the submitted code head is 4ac55c59197d9681c6f0cfb91c7d95c45db47ab9 (branch opt-inkling-final-5), `inkling-final-7` ea0874abaceb785618f0a870589b85b6d652b055 plus two test-only commits, trailers stripped (counted diff +10,725 -293 against db5cca3f2, of which `halo/data` +5,684 -99, declared side rows); the name pushed to the public fork is Ilyas's to confirm -->

## What changed and why

The judged row trains Inkling-2-Mini with LoRA r16 on the text tower's attention linears, on one H200, with reentrant
gradient checkpointing. The release is a looped MoE, so a step runs 48 layer calls. Upstream runs the glue of every
layer as eager fp32 chains, FlexAttention once per row, a checkpoint plan that recomputes every call, and all attention
keys beyond the 1,024 key bias window on FlexAttention alone. This branch replaces those pieces, each with its own
backward and its own switch (`HALO_UNFUSED_KERNELS`, by name, for an A/B):

- Fused Triton kernel pairs in `halo/kernels/` for the unweighted RMS norm, the L2 clips, the softcapped SwiGLU, the
  message gate mix, the casts of the gated output and the decoder residual, the sink rescale, the short convolution
  (batch 1) and the three query attention residual read. The Liger fused head cross entropy serves the head. The
  four-query message residual reads stay eager, because the fused read measured slower there; the one-query read has a
  path of its own, on by default (`HALO_INKLING2_ONE_QUERY_READ`).
- FlexAttention once per batch with 128 wide key tiles in the backward (`halo/models/attention/inkling2_relative_flex.py`).
- A row wise micro-batch split: a row of 4096 tokens or more runs as slices of one row
  (`halo/trainers/distributed_trainer.py`).
- AdamW's multi tensor path on Hopper (`HALO_ADAMW_BF16_MULTI_TENSOR`).
- A checkpoint plan by layer call that leaves N of the 48 calls unchecked, up to 90 percent of the card, a ladder of
  48 rungs, and the calls with the fewest saved bytes left unchecked first instead of the last N
  (`halo/models/gradient_checkpointing_plan.py`).
- The softcapped SwiGLU of the experts packed and written in place, and the strided message views of the gate read in
  place, both bit identical to the base on the GPU kernels (`halo/kernels/softcapped_swiglu.py`,
  `halo/kernels/gate_input.py`).
- The loss head padded to 200,064 columns on a zero tailed copy of the weight, in 1,024 row chunks, with the token
  count kept on the device (`halo/model_loading/liger/aligned_head.py`), and the block residual slot tile sized to the
  call (`halo/kernels/block_residual.py`).
- The LoRA adapter's output added in one op with the scale folded in, exact against PEFT's own chain for our scale of 2,
  and PEFT's forward for any other case (`halo/kernels/lora_epilogue.py`).
- A far key split of the full layers: keys beyond the bias window on FlashAttention 3 (Hopper), the near keys on
  FlexAttention, merged exactly through their log sum exps and the sink, with an analytic backward
  (`halo/models/attention/inkling2_far_attention.py`).
- The data rows: the shared encoder and data core (17 commits): a compiled byte level encoder on the o200k grammar, a
  native Parquet decode, a compiled packer and a direct artifact write (`halo/data/pipeline/`, `halo/data/sources/`),
  the three libraries committed as prebuilt files (`halo/data/pipeline/prebuilt/`), which the data processing and
  tokenization rows run instead of the tokenizer's Python loop. Text bakes only: the step row's chat rows stay on the
  stock path. Load and encode overlap there, disclosed under Limits.

## Result

Main row under the reference run clock (apsys 2026-12-06, R3.34): the e2e gain is one full run of the kit's 100k FineWeb-Edu sample (about 90M tokens), launch out, so it is basically the step ratio: about 2.2x (E, `optimization/inkling/reports/2026-12-07-pair-9pt-6a-result.md`). Measured: the 9-point step pair of `inkling-final-6a` f0bdf1720efe559b424d01750b5dd1e2c7b3ae8e (the submitted head `inkling-final-7` is this head + one sm120 exception path commit + the 17 commit shared carve; no pair was re-run on it, the step row never reaches the changed encoder, see Limits) over base `db5cca3f2`, one launch a side per point (the first launch, cold), judged with the kit's own `judge_point`, HF job : geometric mean of the raw rate ratios **2.2324x**, per point 1.84x (1024x1) to 2.51x (4096x1), every kit check the pair can feed passes at all nine points, no OOM. A pair of the previous head (`inkling-final-5k`, without the LoRA epilogue; another job) read 2.2051x, so two single-launch pairs of near identical stacks differ by 1.2% in the geomean and by up to 9.5% at the host bound points 1024x1 and 2048x1 (2.0193x then 1.8446x, 1.9234x then 2.0584x). `loss_mean` is judged by the kit at 3 launches a side and is not computable at one; it reads −0.0487% to +0.0508% against the 0.5% floor, and P(pass) at n=3 is at least 0.99 on the observed scatter (D, Gaussian model, `optimization/inkling/reports/2026-12-07-loss-mean-formula.md`). An extra measured row, not the main one: the custom whole command at 16384x1, 100 steps, on the earlier head `6920ced7` printed 1.847x (HF job , n=1).

Not yet measured as a block, so `result` is empty in the manifest and this section claims no result block. The result block comes from one repeat a side in one `compare.py run --points all --repeats 1` (the final block form, Ilyas rule 2026-12-05), and it is pending: the kit at the organizer tip refuses fewer than three repeats a side in four places, two of them after every launch, so no `result.json` is written (`reference/rules.md` R6.93, `optimization/inkling/reports/2026-12-05-block-one-job-stage.md`, `optimization/inkling/final-block-plan.md`). For history, the earlier head `6bc6cdac` read 1.9666x raw and 1.9741x by the kit's noise rule over the same nine points, a discarded warm-up launch and one measured launch per side, HF job 6b13f438. The conditions, the per point ratios and the loss checks are in the notes of the manifest. The block replaces these figures.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

One H200. A launch of this row, from launch to end with the one time model download outside it, took 80.7 s on the base and 57.9 s on the head at 4096x1, the cold first launch of each side of the 6a pair, HF job 6b16f42c (n=1; `wall_s` of `launch-end.json`); over the nine points the cold first launches give a whole run of 1.4724x (D, base `wall_s` / head `wall_s`, geomean; 1024x1 reads 0.941x because both launches are cold and the head's was the slower), and the earlier head `6bc6cdac` read 1.4566x measured with a discarded warm-up (`optimization/inkling/reports/2026-12-05-e2e-share-p.md`). The submitted code head `4ac55c59` (branch opt-inkling-final-5) is `inkling-final-7` `ea0874ab` plus two test-only commits, after the trailer strip; the pair ran on its ancestor `f0bdf172`, and none was re-run on final-7 (Limits). `run.minutes` in the manifest carries that wall until the block: the slower side of one launch, 1.5 minutes, and two repeats a side read about 4.6 minutes (D), inside the 30 minute window.

## What it builds on

Our own team's earlier work and the libraries it calls are listed in `builds_on` and credited in the notes: the shared
compiled encoder and data core (in the submitted head as the 17 commit carve, credited once as that core; we claim
the Inkling rows, the o200k class table and our data-row levers, no priority for the core's pieces), and FlashAttention 3 and
Liger Kernel and PEFT's LoRA layer as the Halo image provides them. The identity behind the far key split is the textbook merge of two
attention parts through their log sum exps. The additions we measured on top of the methods in this branch, each with
its delta, launches and bit comparison, are listed in section 2.3 of the writeup.

## Limits

The submitted head has no result block yet (one repeat a side, pending a kit that accepts it), and every figure above is
one pair a side on `inkling-final-6a` or on an ancestor: n=1 per side, cold first launches, 25 steps. A single launch
carries 2 to 3 percent noise at the GPU bound points (an identical 48 of 48 plan read +2.92 and +1.77 percent between
two arms at 4096x5, `optimization/inkling/reports/2026-12-07-plan-arms-points-result.md`) and more at the host bound
points: 1024x1 read 2.0193x in the pair of the previous head and 1.8446x in the 6a pair, 2048x1 read 1.9234x and
2.0584x (9.5 and 7.0 percent apart, D), and the two geomeans (2.2051x, 2.2324x) are 1.2 percent apart; inside the 6a
job the repeats at those two points agree better (1.8916x and 2.0269x), and with both read from their second launches
the nine point geomean is 2.2348x (D, launches 27, 28, 30 and 31 of the job). The step is not bit identical to the
base: the clean far attention file, the aligned loss head and its extras, the slot tile and FlashAttention 3's atomic
backward are ulp class (E, none has a GPU bit comparison of its own), the fused SwiGLU and gate kernels are bit
identical on the GPU kernels (28 of 28 tensors, `optimization/inkling/reports/2026-12-07-b1-fix-read-result.md`) and so
is the LoRA epilogue (0 differing elements in y, dx, dA, dB). Losses stay inside the kit's bands: `step1_loss`
thinnest +0.581 percent at 1024x1 of ±1, `loss_band` thinnest +3.610 percent at 1024x1 step 4 of ±5, `loss_mean`
gaps −0.0487 to +0.0508 percent against the 0.5 percent floor, not judgeable at one launch. The gain of the plan
defaults, the cost ordered keep set and the fusion kernels is partly the plan, which keeps more calls unchecked (24
against 20 at 8192x1 in the fusion read), so their reads do not add. The LoRA epilogue reads +0.33 to +1.99 percent in
three arms (n=1, controls up to 1.4 percent apart) and −11.4 ms of 241.0 ms in a microbench; it is a small lever. B2
and fusion C are not shipped (bit moving; the gated builds are unread on the GPU); the finer checkpoint cut was built
with the keep set and read no gain over `inkling-final-6a` (`optimization/inkling/reports/2026-12-07-restore-build.md`).
The far key split needs an NVIDIA Hopper GPU and falls back to FlexAttention with a logged reason elsewhere; on an
SM100 part that is E, not measured, and the plan budget is larger there
(`optimization/inkling/reports/2026-12-07-b300-pair-stage.md`); on an SM120 part (96 GB) a code read finds the same
fallbacks, a smaller plan budget and one possible failure at load in the Flex backward warm-up (E,
`optimization/shared/reports/2026-12-07-sm120-audit-gemma-inkling-hf-nemotron.md`), and the fix is in the submitted head
(`inkling-final-6a-sm120`, compact backward tiles after a shared memory refusal; exception path only, sm90 and sm103 byte identical): a smoke on one RTX PRO 6000 Blackwell (HF Jobs job 6b17bf72, run in the pinned `halo:hopper-1.3.0` image, not `halo:blackwell`) ran the flex warm-up, a grouped matmul forward and backward and 25 steps of the 1024x1 kit launch (1,361.9 tokens/s, 48 of 48 calls unchecked, peak 64.93 GiB), with no base side and no other point measured (`optimization/inkling/reports/2026-12-08-sm120-smoke-result.md`). The short convolution kernel is batch 1 only. The row
wise micro-batch split runs a row of 4096 tokens or more as slices of one row, so the rows under 4096 tokens do not
split. The checkpoint plan trades memory for recompute: the head peaks at most 121.46 GiB over the nine points (8192x1)
and 123.2 GiB over the 20 hidden shapes of the head before the epilogue (1024x8; TODO: not re-probed on 6a, an 8 shape
probe on 6a plus the checkpoint cut peaked at 123.23 GiB), against a 140.4 GiB card; the base reserves 137.73 GiB at
4096x5 on the same row. The head is over 94 GiB at 7 of 9 points and the base at 5 of 9, and the row text says an H200
capped at 94 GiB (an open question to the organizers). Measured on H200 at one GPU only.

The submitted head against the measured one (`optimization/inkling/reports/2026-12-08-final-7.md`): the sm120 exception
path commit resolves the same tiles as 6a at 1,350 grid points, and the carve touches `halo/data`, tests and prebuilt
libraries only. The step row reads canonical chat rows and never calls the encoder the carve changes (the bake CLI is
not imported in a step launch; the native library is not built in the measured window; import time of the encoder
module 1.093 against 1.084 s), so no pair was re-run on final-7 (E for the step, M for the reads). Where the encoder
runs, ids equal stock: tokenization digest 845dd38663fc and data processing digest c7415b4f7c9a equal the stock ones,
batch digests equal the carve prep's, 20,000 kit rows plus 38 handmade strings 0 id mismatches, 0 stock fallback
lines, committed libraries loaded with no compile. They need glibc 2.34; the judge image has 2.39, and on an older C
library the CPU rows build in the launch (the step row is not affected).

The two CPU rows ran on a  die (8 cores x 2 SMT, 16 pinned workers), not on the judges' node, and the same
head moves with the host: on the Mistral tokenization row it reads 13.105x on that die and 8.595x in a 16 core Modal
container (`optimization/shared/reports/2026-12-05-modal-cpu-run-result.md`). Measured on final-7 (M): the kit's own `compare.py run` through shared's `kit_driver.py` (kit unchanged), 3 repeats a side after 2 discarded warm-ups, 16 pinned CPUs of one  die with its SMT siblings (the heavy hold and the job script name die 0, CPUs 0-7,16-23; the kit's result files record CPUs 8-15,24-31, `TODO:` reconcile which die), 2026-12-08 13:25 to 13:43 UTC, 1-minute host load 15.1 to 45.8 at the starts of the four runs (15 to 46 while running), base `f08583f65e4bb927f0f3d61d6d16daaa01ef7824` and not the declared base `db5cca3f2` (the cached `db5cca3f2` tree of the shared kit root failed its export check in the first two attempts, so the run used `f08583f65`, the kit base of shared's screens; the kit files of the two bases are byte identical and `halo/data` differs in 11 files, shared's note in `entry/writeup-facts.md`), all four verdicts PASS, 0 'fell back to the STOCK' lines. tokenization on final-7 98.93M tok/s (85.0M, 98.9M, 106.8M) over the base's 2.618M (median of 3) = 37.79x; old head `5b4916bd4` 49.64M tok/s (49.6M, 40.8M, 80.0M) over 2.605M = 19.06x; data processing on final-7 86,655 rows/s (83,752; 86,655; 103,520) over 2,821 = 30.72x; old head 41,322 rows/s (35,663; 41,322; 41,876) over 1,437 = 28.75x. Per row outcome of the rule 'if the carve is slower than the old code on a row at the kit's own measure, the old code stays for that row': the carve is faster on both rows, tokenization 98.9M against 49.6M tok/s (2.0x) and data processing 86.7k against 41.3k rows/s (2.1x), so no per row switch and final-7 ships both rows as built. The old head's tokenization repeats scatter (40.8M to 80.0M tok/s, the kit's noise margin 121%; final-7's margin 31% on tokenization and 46% on data processing, the old head's 30% on data processing), so the 19.06x is noisy and the absolute rate ratio is the safer figure; shared's loaded screen read the old code's tokenization at 90.1M against the carve's 86.5M tok/s (0.96x), so the tokenization advantage is firm in this run but not in that one, while the data processing row reads 2.1x here and 2.71x there. The 7.05x and 7.37x of the Modal container (16 cores) are a different measure: head `6920ced7`, over `db5cca3f2`, container not die; they stay labelled so and are not final-7 figures (below). Which figure the manifest carries as the CPU rows' value (the die 0 kit figures 37.79x / 30.72x on final-7 against `f08583f65`, or the container figures 7.05x / 7.37x on `6920ced7` against `db5cca3f2`) is a choice for the Main and Ilyas; the manifest `result` block is the step row's and carries no CPU row value; `TODO:` a container pass on final-7 at the 12-11 slot if a container figure is wanted. Earlier loaded-host screens of the carve against `6920ced7` (die 1, host load 103 and 20 to 34) are E/loaded, not row ratios (`todo.md`, `optimization/inkling/reports/2026-12-08-cpu-rows-final7-timing.md`). The encoder and data lines
are declared side rows and do not count against the step gain (Ilyas, 2026-12-07).

Load and encode overlap on those two rows, and it is disclosed here (the ruling of 2026-12-05 08:55 UTC,
`process/entry-rules.md`): the encoder's library build and its read of the tokenizer file's own tables start inside the
timed call path, in `load_tokenizer` before `AutoTokenizer.from_pretrained` returns, never at import and never in a
build step; the tables read ahead are checked against the backend's own on a thread while the encoder's workers run,
before any id leaves the encoder (`halo/data/pipeline/native_bpe.py:103`, `build_ahead`, and `:335`/`:342`, the check thread of
`_encode_arrow_ranges`, line numbers of the submitted head). The encode itself starts after the parse returns: what overlaps the parse is the build and the
table read. Nothing survives a launch except the compiled library cache in the scratch root, there is no id cache and no
zygote, and the ids equal the stock path's on every row (digests 845dd38663fc on the tokenization row, c7415b4f7c9a on
the data processing row). The Parquet decode does not overlap the parse.

## Extra measured rows

A table of extra measured rows is evidence the judges rerun a sample of (`reference/rules.md` R7.11,
`process/entry-rules.md`). None of it is the manifest's result block, which is empty until the one repeat block. Every
line names the report and the host it was measured on; a figure with no container or quiet host is written `TODO:`.

Step time, row `inkling2-mini-sft-lora-1gpu`, one launch a side (the first, cold), final head `f0bdf172` over base
`db5cca3f2`, HF job 6b16f42c, `optimization/inkling/reports/2026-12-07-pair-9pt-6a-result.md` (rates D, from the judged output). Every line reruns as
`python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point <the point in the row>`.

| Point | Head over base, one launch | Base to head, tokens/s/GPU | Source |
| --- | ---: | --- | --- |
| 1024x1 | 1.8446x | 1,303.6 to 2,404.6 | `optimization/inkling/reports/2026-12-07-pair-9pt-6a-result.md` |
| 2048x1 | 2.0584x | 2,357.4 to 4,852.4 | same |
| 4096x1 | 2.5057x | 2,688.6 to 6,737.1 | same |
| 8192x1 | 2.4252x | 2,750.5 to 6,670.6 | same |
| 16384x1 | 2.3286x | 2,611.2 to 6,080.4 | same |
| 1024x16 | 2.2562x | 2,709.2 to 6,112.6 | same |
| 2048x8 | 2.0288x | 2,864.6 to 5,811.6 | same |
| 4096x5 | 2.3932x | 2,902.0 to 6,945.1 | same |
| 8192x2 | 2.3398x | 2,818.9 to 6,595.7 | same |
| geomean, the nine points | 2.2324x raw (the kit rule reads the same at one launch) | | same |
| previous head `1bcc22c5` (without the LoRA epilogue), another job, HF job 6b16d162: per point 1.92x (2048x1) to 2.41x (8192x1) | 2.2051x raw | 1,067.1 to 2,154.9 at 1024x1 | `optimization/inkling/reports/2026-12-07-pair-9pt-final-result.md` |
| history: the same nine points on `6bc6cdac`, measured launch of a pair with a discarded warm-up (HF job 6b13f438) | 1.9666x raw, 1.9741x by the kit's noise rule; per point 1.6299x (1024x1) to 2.2111x (4096x1) | 1,246.1 to 2,031.1 at 1024x1 | `optimization/inkling/reports/2026-12-05-final-pair-9pt.md` |

Other rows:

| Row | Reading | Command, from the branch root | Source |
| --- | --- | --- | --- |
| Whole run, the nine points, cold first launches of the 6a pair | 1.4724x (D, base `wall_s` / head `wall_s`, geomean; the previous head's pair read 1.4282x) | the same `measure` at each point, reading `wall_s` on both sides | `wall_s` of `launch-end.json`, HF job 6b16f42c (`/hf/ink2-pair-9pt-6a-20261207-180004/`); previous pair `/hf/ink2-pair-9pt-20261207-153137/` |
| Whole run, the nine points, earlier head `6bc6cdac` (history) | 1.4566x measured (base `wall_s` / head `wall_s`, geomean); 1.5199x by the formula | same | `optimization/inkling/reports/2026-12-05-e2e-share-p.md` |
| Tokenization, `inkling2-small-tokenization-cpu16`, head `6920ced7` over base `db5cca3f2`, Modal 16 core container, 3 repeats a side (kit four checks pass, 0 stock, whole launch passes) | 7.05x (28.630 s to 4.062 s, margin 29.0%) | `python scripts/benchmarks/reference/compare.py run inkling2-small-tokenization-cpu16` on 16 CPUs | `optimization/shared/reports/2026-12-05-modal-inkling-judged.md`, Modal job 20261205-212535 |
| Data processing, `inkling2-small-data-processing-cpu16`, same head, base and container | 7.37x (31.643 s to 4.294 s, margin 4.8%) | `python scripts/benchmarks/reference/compare.py run inkling2-small-data-processing-cpu16` on 16 CPUs | same |
| Earlier quiet die reads of the same two rows (encoder head `a54fb65c` over base `f08583f65e`, die 1, 5 repeats a side), not the headline | tokenization 20.939x, data processing 11.691x | the same `run` lines on 16 CPUs | `optimization/shared/tokenization/reports/halo-tok-bt/tok-cl-rt1b.md`, hold  |
| Data core, encoder only (data processing paths off), `6920ced7` over `db5cca3f2`, quiet | data 7.574x, tokenization 11.101x | not runnable from a branch: a scratch worktree with three parquet files absent and `loading.py` at the base, so TODO: a switch or a branch for it | `optimization/inkling/reports/2026-12-05-data-core-cut-order.md` |
| Data core, encoder off (`HALO_NATIVE_BPE_LIBRARY=0`), same head and base, quiet | data 1.872x, tokenization 1.752x | `HALO_NATIVE_BPE_LIBRARY=0 python scripts/benchmarks/reference/compare.py run inkling2-small-data-processing-cpu16`, the base side ignores the switch | same |
| Data core, full head over `db5cca3f2` | 22.339x data, 17.509x tokenization, measured on a loaded die, so not quoted as a headline: TODO: a quiet or container re-take | `python scripts/benchmarks/reference/compare.py run <the row>` | same |
| Tokenization on `inkling-final-7` (the shared carve), `inkling2-small-tokenization-cpu16`, die 0 with SMT siblings, 3 repeats a side after 2 warm-ups, base `f08583f65e` (not `db5cca3f2`: its cached tree failed the export check), host load 15 to 46, PASS | 37.79x (98.93M tok/s over 2.618M); old head `5b4916bd4` 19.06x (49.64M, scatter 40.8M to 80.0M, margin 121%); carve 2.0x the old head's rate, no switch | the same `run` line on 16 CPUs, through shared's `kit_driver.py` | `optimization/inkling/reports/2026-12-08-cpu-rows-final7-timing.md`, `/ink-carve-results/final7t/` |
| Data processing on `inkling-final-7`, `inkling2-small-data-processing-cpu16`, same run | 30.72x (86,655 rows/s over 2,821); old head 28.75x (41,322 rows/s over 1,437); carve 2.1x the old head's rate, no switch | same | same |
| Memory, `--point 2048x10` | peak 104.23 GiB reserved of the 140.40 GiB card, 103.64 GiB allocated, 5,236.09 tokens/s/GPU | `python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 2048x10` | `optimization/inkling/reports/2026-12-05-mem-2048x10.md` |
| Memory, the 20 hidden intermediate shapes, head with the keep set, before the LoRA epilogue (`inkling-final-5k`; TODO: not re-run on 6a; the 8 shape probe of 6a plus the checkpoint cut in HF job 6b16eb25 completed 25 steps, worst 123.23 GiB) | all complete 25 steps, worst peak reserved 123.2 GiB at 1024x8 of 140.4 GiB | the same `measure` with `--point <seq>x<batch>` per shape | `optimization/inkling/reports/2026-12-07-keepset-probe-result.md` (HF job 6b16c607) |
| Memory, the 20 hidden shapes on the 12-05 head (history) | all fit, worst peak 116.55 GiB at 1024x5 | same | `optimization/inkling/reports/2026-12-05-oom-probe-result.md` |

## Platforms used

- **Hugging Face Jobs (H200):** every step time measurement, the OOM probes and the ablations ran as HF jobs (job ids in the extra rows table above): the 6a pair 6b16f42c (about $3.75), the restore read 6b16eb25 (driver wall 2,188 s, $3.08 by the ledger settle row), the previous pair 6b16d162 (about $4.08), the keep set and 20 shape probe 6b16c607 ($3.92), the A/B1 fix read 6b167aa2 (about $0.50), plan arms 6b165bc2 (about $2.92), fusion band 6b16708d (about $1.17), layer bench 6b1663b2, banded microbench 6b166264, graph second read 6b16c005 ($0.83) and the LoRA epilogue 6b16bffc ($0.08); the CPU rows were timed on the  die and on a Modal container. One more job, 6b17bf72 on the flavor `rtx-pro-6000` ($2.75/h, one RTX PRO 6000 Blackwell, about $0.18, pinned `halo:hopper-1.3.0` image), ran the sm120 smoke named under Limits.
- **Modal:** the two CPU rows read on a 16 core CPU container, the closest to the judges' CPUs (job 20261205-212535, $0.359; a first attempt, job 20261205-210605, died at the tokenizer fetch for $0.054): tokenization 7.05x and data processing 7.37x over the stock base on head `6920ced7`, 3 repeats a side, `optimization/shared/reports/2026-12-05-modal-inkling-judged.md`; the same rows on final-7 (the shared carve) were read on a  die instead (37.79x and 30.72x against `f08583f65`, above); a container pass on final-7 is TODO (12-11 slot).
- **Lovable:** hosts this writeup (route /inkling), the results and ablation charts and the end to end command (`reports/2026-12-05-e2e-command.md`). TODO: URL once the Lovable project exists.
- **Baseten:** An Inkling builder on `bt2-deepseek-v4-pro` measured the L2 clip lever at 1.1246x at 4096x1 (job ``, head `220b75a0`) and built SwiGLU (`8a5a6cce`) and the gate mix (`5bc3aac1`) on CPU; its review of `ink2-stack` at `7de979d16b` said no go, a Codex builder took the fixes and the Baseten fixer was cancelled. Two later builds ran on 2026-12-04, `inkling2-casts` on DeepSeek V4 Pro and `inkling2-head-ce`, and the head-ce build measured 1.115x at 4096x1 (job `6b120b21`, $1.67). TODO: the log does not split these builds between Baseten agents and Codex; per track dollars TODO. Halo was the trainer in every run mentioned; no sandbox, no rollout, no data generation.
- **Compute, not a best-use track: Nebius AI Cloud.** Three stages on 1x preemptible H200 nodes, 1.69 GPU hours, $1.40, and two of them closed a lever with a measurement. The start-up pair (eu-west1, 29.2 minutes, $0.40) ran 9 of 12 launches and found no start-up regression on warm caches (head 39.05 s against base 38.76 s) with a real cold penalty of +18.3 s at 1024x1 and +21.4 s at 2048x1, of which the kernel warm-up call is 11.4 s; verdict no lever, dropped (`optimization/inkling/reports/2026-12-06-startup-warm-result.md`). The host offload screen (us-central1, 37.0 minutes, $0.50) read **-3.4 percent** step rate at 1024x16 where the offload engages, bit identical losses, +9.6 GiB reserved and a 46.6 GB host peak, against a predicted +1.16 percent: dropped (`optimization/inkling/reports/2026-12-06-offload-screen-result.md`). The custom row stage spent $0.50 over three attempts and measured nothing: a VM stopped during the image pull, the second attempt hit a permission denied at create, and the third ran 31.2 minutes and was preempted before `status.json` (``; `optimization/inkling/reports/2026-12-06-custom-row-stage.md`). The kit image and the kit's driver ran unmodified; GPU compute only: no Token Factory, no inference API, no data generation. Update when the custom row stage settles.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- TODO @github-handle, YYYY-MM-DD -->
