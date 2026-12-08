# Submission

<!-- One page at most (R4.23). Says in words what submission.yaml says in fields; no number the manifest does not hold,
except the side rows (reference/rules.md R7.11). The long form is entry/writeup.md (Lovable page); sections point into it. -->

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
layer as eager fp32 chains, FlexAttention once per row and a checkpoint plan that recomputes every call. Each piece
below has its own backward and switch (`HALO_UNFUSED_KERNELS`, for an A/B). Measured deltas per lever: writeup 2.1, 2.2.

- Fused Triton kernel pairs in `halo/kernels/`: RMS norm, L2 clips, softcapped SwiGLU, message gate mix, casts, sink
  rescale, short convolution (batch 1), the three query attention residual read; Liger fused head cross entropy. The
  one-query read has its own path (`HALO_INKLING2_ONE_QUERY_READ`).
- FlexAttention once per batch with 128 wide key tiles in the backward; keys beyond the 1,024 key bias window on
  FlashAttention 3 (Hopper), near keys on FlexAttention, merged exactly through their log sum exps and the sink
  (`halo/models/attention/inkling2_far_attention.py`).
- Row wise micro-batch split (rows of 4096 tokens or more), AdamW's multi tensor path on Hopper.
- Checkpoint plan by layer call, up to 90 percent of the card, 48 rungs, fewest saved bytes left unchecked first
  (`halo/models/gradient_checkpointing_plan.py`).
- Our additions, each measured against the plain form (writeup 2.3): SwiGLU written in place and strided gate views
  read in place (bit identical to the base, 28 of 28 tensors); the loss head padded to 200,064 columns; the slot tile
  sized to the call; the exact LoRA epilogue (−11.4 ms of 241.0 ms in a microbench, 0 differing elements); the cost
  ordered keep set (small). Microbench deltas are M, in a step E.
- Data rows (declared side rows): the shared encoder and data core as 17 commits (`halo/data/`), prebuilt libraries
  committed, text bakes only (Limits, writeup 2.4). Builds on (`builds_on`): that core, credited once as the team's
  (we claim the Inkling rows, the o200k class table and our data-row levers), FlashAttention 3, Liger Kernel and PEFT's
  LoRA layer as the Halo image provides them; the far key merge is textbook (log sum exps).

## Result
Main row under the reference run clock (apsys 2026-12-06, R3.34): the e2e gain is one full run of the kit's 100k
FineWeb-Edu sample, launch out, so basically the step ratio: about 2.2x (E). Measured (M,
`optimization/inkling/reports/2026-12-07-pair-9pt-6a-result.md`): the 9-point step pair of `inkling-final-6a`
f0bdf1720efe559b424d01750b5dd1e2c7b3ae8e over base `db5cca3f2`, one launch a side (the first, cold), judged with the
kit's `judge_point`, HF job : geomean of the raw ratios **2.2324x**, every kit check the pair can
feed passes at all nine points, no OOM. Head over base, one launch:

| 1024x1 | 2048x1 | 4096x1 | 8192x1 | 16384x1 | 1024x16 | 2048x8 | 4096x5 | 8192x2 | geomean |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.8446x | 2.0584x | 2.5057x | 2.4252x | 2.3286x | 2.2562x | 2.0288x | 2.3932x | 2.3398x | 2.2324x |

Thinnest kit margins: `step1_loss` +0.581 percent at 1024x1 of ±1; `loss_band` +3.610 percent at 1024x1 step 4 of ±5;
`loss_mean` (3 launches a side, not computable at one) reads −0.0487% to +0.0508% against the 0.5% floor, P(pass) at n=3
at least 0.99 (D, `optimization/inkling/reports/2026-12-07-loss-mean-formula.md`). The submitted head is this head + one
sm120 exception path commit + the shared carve; no pair was re-run on it (Limits). `result` is empty in the manifest: the
one repeat block waits for a kit that accepts it (`reference/rules.md` R6.93,
`optimization/inkling/reports/2026-12-05-block-one-job-stage.md`).

## How to reproduce
```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

One H200. A launch took 80.7 s on the base and 57.9 s on the head at 4096x1 (cold first launch, HF job 6b16f42c, n=1);
over the nine points a whole run of 1.4724x (D, `wall_s` geomean). `run.minutes` carries that wall until the block: 1.5
minutes for one launch, about 4.6 for two repeats a side (D), inside the 30 minute window. Submitted code head
`4ac55c59` (branch opt-inkling-final-5); the pair ran on its ancestor `f0bdf172`.

## Limits and open items
- n=1 per side, cold first launches, 25 steps, no result block. One launch carries 2 to 3 percent noise at GPU bound
  points (`optimization/inkling/reports/2026-12-07-plan-arms-points-result.md`) and up to 9.5 percent at the host bound
  points: 1024x1 read 2.0193x then 1.8446x, 2048x1 1.9234x then 2.0584x in the previous pair and this one; the
  geomeans (2.2051x, 2.2324x) are 1.2 percent apart; from second launches at those two points 2.2348x (D). Plan, keep
  set and fusion gains overlap and do not add (writeup 2.2).
- Not bit identical to the base: the far attention file, the aligned loss head, the slot tile and FlashAttention 3's
  atomic backward are ulp class (E, no GPU bit comparison of their own); the fused SwiGLU, gate kernels and the LoRA
  epilogue are bit identical on the GPU (`optimization/inkling/reports/2026-12-07-b1-fix-read-result.md`).
- Not shipped: B2 and fusion C (bit moving, unread on the GPU), the finer checkpoint cut (no gain,
  `optimization/inkling/reports/2026-12-07-restore-build.md`). Short convolution is batch 1 only; no micro-batch split
  below 4096 tokens.
- Other GPUs, E, not measured: the far key split needs Hopper and falls back to FlexAttention with a logged reason; on
  SM100 the plan budget is larger (`optimization/inkling/reports/2026-12-07-b300-pair-stage.md`). On SM120 (96 GB) the
  fix is in the submitted head; a smoke on one RTX PRO 6000 Blackwell (HF job 6b17bf72) ran 25 steps of the 1024x1
  launch (1,361.9 tokens/s, peak 64.93 GiB), no base side (`optimization/inkling/reports/2026-12-08-sm120-smoke-result.md`).
- Memory: the head peaks at most 121.46 GiB over the nine points of a 140.4 GiB card (the base 137.73 GiB); over 94 GiB
  at 7 of 9 points (base 5 of 9), and the row text says an H200 capped at 94 GiB (open question to the organizers).
- Submitted head against the measured one (`optimization/inkling/reports/2026-12-08-final-7.md`): the carve touches
  `halo/data`, tests and prebuilt libraries only (E for the step, M for the reads). Where the encoder runs, ids equal
  stock (digests 845dd38663fc and c7415b4f7c9a, 20,000 kit rows plus 38 handmade strings, 0 id mismatches). The
  libraries need glibc 2.34; the judge image has 2.39, else the CPU rows build in the launch (step row unaffected).
- Load and encode overlap on the two CPU rows, disclosed (ruling of 2026-12-05 08:55 UTC, `process/entry-rules.md`):
  the encoder's library build and table read start inside the timed path, in `load_tokenizer`
  (`halo/data/pipeline/native_bpe.py`, `build_ahead`), never at import; no id cache, no zygote (writeup 2.4).
- Open (`TODO:`): per lever split of the final pair, a container pass of the CPU rows on final-7, the Lovable URL, which
  figure the manifest carries for the CPU rows (Main and Ilyas).

## Extra measured rows
Evidence the judges rerun a sample of (`reference/rules.md` R7.11), none of it the manifest's result block; the encoder
and data lines are declared side rows and do not count against the step gain (Ilyas, 2026-12-07). Per point rates:
`optimization/inkling/reports/2026-12-07-pair-9pt-6a-result.md`.

| Row | Reading (label, host) | Source |
| --- | --- | --- |
| Step pairs of earlier heads: `1bcc22c5` (no LoRA epilogue, HF job 6b16d162); `6bc6cdac` (HF job 6b13f438) | 2.2051x raw (M, n=1); 1.9666x raw, 1.9741x kit rule (M) | `optimization/inkling/reports/2026-12-07-pair-9pt-final-result.md`; `optimization/inkling/reports/2026-12-05-final-pair-9pt.md` |
| Custom whole command, 16384x1, 100 steps, head `6920ced7`, HF job  | 1.847x (M, n=1) | `reports/2026-12-05-e2e-command.md` |
| Tokenization and data processing, head `6920ced7` over `db5cca3f2`, Modal 16 core container, 3 repeats a side, kit checks pass | 7.05x and 7.37x (M; margins 29.0% and 4.8%) | `optimization/shared/reports/2026-12-05-modal-inkling-judged.md` |
| Same rows on `inkling-final-7`, kit `run` via shared's `kit_driver.py`,  die 0 with SMT siblings, 3 repeats after 2 warm-ups, host load 15 to 46, base `f08583f65` (the cached `db5cca3f2` tree failed its export check), PASS | 37.79x and 30.72x (M, loaded dev host, not the judges' node; the old head 19.06x and 28.75x; the carve 2.0x and 2.1x the old head's rate, no per row switch). The host moves the figure: 13.105x on a die and 8.595x in a 16 core container on the Mistral tokenization row (`optimization/shared/reports/2026-12-05-modal-cpu-run-result.md`) | `optimization/inkling/reports/2026-12-08-cpu-rows-final7-timing.md` |
| Memory: `--point 2048x10`; the 20 hidden shapes before the LoRA epilogue (`inkling-final-5k`, `TODO:` not re-run on 6a) | 104.23 GiB reserved of 140.40 GiB (M); all 20 complete 25 steps, worst 123.2 GiB at 1024x8 (M) | `optimization/inkling/reports/2026-12-05-mem-2048x10.md`; `optimization/inkling/reports/2026-12-07-keepset-probe-result.md` |

## Platforms used
- **Hugging Face Jobs (H200):** every step time measurement, OOM probe and ablation, job ids and costs in writeup
  section 7 (the 6a pair 6b16f42c about $3.75, the previous pair 6b16d162 about $4.08). One job, 6b17bf72 on `rtx-pro-6000`
  (about $0.18, pinned `halo:hopper-1.3.0` image), ran the sm120 smoke named under Limits.
- **Modal:** the two CPU rows on a 16 core CPU container, the closest to the judges' CPUs (job 20261205-212535,
  $0.359): 7.05x and 7.37x on head `6920ced7`; a container pass on final-7 is `TODO:`.
- **Lovable:** hosts this writeup (route /inkling), the charts and the end to end command
  (`reports/2026-12-05-e2e-command.md`). TODO: URL once the Lovable project exists.
- **Baseten:** an Inkling builder on `bt2-deepseek-v4-pro` measured the L2 clip lever at 1.1246x at 4096x1 (job
  ``) and the head-ce build 1.115x at 4096x1 (job `6b120b21`, $1.67); the log does not split
  these builds between Baseten agents and Codex (`TODO:`). Halo was the trainer; no sandbox, rollout or data generation.
- **Compute, not a best-use track: Nebius AI Cloud.** Three stages on 1x preemptible H200 nodes, 1.69 GPU hours, $1.40;
  two closed a lever, one measured nothing (`optimization/inkling/reports/2026-12-06-startup-warm-result.md`,
  `optimization/inkling/reports/2026-12-06-offload-screen-result.md`). GPU compute only, no Token Factory or inference API.

## Acknowledgment
<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- TODO @github-handle, YYYY-MM-DD -->
