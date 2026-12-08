# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): async-rl (offline GRPO, Mistral Small 4 has no online RL in Halo)
- Reference row (optimization tracks): mistral-small-4-offline-grpo-ep8
- Best-use tracks: modal, lovable, baseten (see Platforms used)
- Team lead: @ilyas-mallah
- Branch of the public fork that holds the final code: opt-mistral-final

## What changed and why

The base trims each row of an offline GRPO batch to its real tokens and then scores the eight rows in eight separate
dense FlashAttention 4 backbone forwards, with one checkpoint recompute per row. This branch packs the real tokens of
the batch into one variable-length forward and gathers each row's completion prediction positions, so the backbone
runs once per microbatch (`halo/trainers/grpo/logprob_scoring.py`, gate in `halo/trainers/grpo/offline/offline_rules.py`).
Attention never crosses a row boundary: per-row positions restart at zero and the scorer passes explicit cumulative
sequence lengths. On top of that head the step runs five more levers: the fp32 AdamW step as a fused kernel
(`HALO_FUSED_FP32_ADAMW`, first launch checked against the eager update), each fp32 expert master kept as the bf16
weight the grouped GEMM reads plus an int16 remainder the AdamW step owns (`HALO_BF16_REMAINDER_MASTER`), the router and
replicated-parameter gradient all-reduces launched asynchronously (`HALO_ASYNC_HOOK_REDUCE`), each FSDP unit scheduling
the next unit's all-gather (`HALO_FSDP_FORWARD_PREFETCH`) and the gradient sweep's parameter walk done once
(`HALO_MEMO_GRAD_SWEEP`). A sixth switch is the one that moves forward bits: torch's fused RMSNorm in place of Liger's
kernel on the offline GRPO path (`HALO_MISTRAL_NATIVE_RMSNORM`), whose fp32 sum of squares runs in another order, so some
activations differ from Liger's by one bf16 ulp. All six are code defaults: the run command below reaches them with no
variable, the base reads none of them, and each variable set to 0 restores the stock path.

The branch also ships a data stack as extras for the tokenization and data-processing rows, declared as CPU side rows
(`mistral-small-4-tokenization-cpu16`, `mistral-small-4-data-processing-cpu16`), not as the main row, which stays
`mistral-small-4-offline-grpo-ep8`: a compiled Tekken byte-pair encoder core with a committed prebuilt library (a
library that does not load is rebuilt in the run and says so on stderr), a native packer, a native Parquet decoder and a
slice of the map cache key. The offline row's launch does not call the encoder (it tokenizes with the Hugging Face
tokenizer), so none of this is in the main row's number. The CPU numbers on record, 27.2x tokenization and 21.1x data
processing, are container reads of an earlier build of the stack, not kit pairs and not of this head (this head's own reads have not been taken).
Three of five start-up cuts of the launch are in: the eval split and the generation pass dropped for a run that never
evaluates, the generation callback imported where it is built, and the default map worker count fitted to the rows (8 on
this row). The prepared-data read-back and the prompt fold are not in. They act before step 1 and the judged window is
steps 6 to 100.

## Result

1.55 samples/s/GPU without the change and 8.23 with it, 5.30306x, on 8x B300, at the reference row's one point (6144
tokens, batch 8, 100 steps), seed 42, 3 interleaved repeats a side after one discarded warm-up a side. Peak allocated
memory drops from 240.81 to 233.20 GiB. These numbers are the paired run `20261204-070836-ab-b300` of the entry commit
`d44716cd` (`kit_modified` true in its record), not of the head this branch submits.

The read of the earlier head, whose step path is this head's except three cut pieces, is one launch each on one
Nebius 8x B300 node (2026-12-07, kit `compare.py measure` at 6144x8, Linux worktrees, same data and batch digests): 1.8391 against 14.6368 samples/s/GPU,
7.96x, step 0.547 s, peak allocated 206.20 against 240.77 GiB, step 1 loss -0.115095 against -0.115518. With
`HALO_MISTRAL_NATIVE_RMSNORM=0` the same head reads 13.5131 (7.35x). `loss_mean` sits -0.000493 from the base's, 65
percent of its 0.000762 floor; P(pass) is estimated at 0.88 to 0.98 at 3 launches a side, central 0.97 to 0.98 (E). The earlier head carries three step-path
pieces this head cut as inert (an estimated 7 ms or less of its 547 ms step) and none of the three start-up cuts, which
act before step 1, so this head's own pair has not been run and no 3 repeat kit block exists for it; the result block above is the entry commit's pair.

- seq 6k, batch 8: 1.55 to 8.23 samples/s/GPU

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-offline-grpo-ep8 --point 6144x8
```

8 GPUs, measured on B300, 11 minutes for the slower base side of one execution. The 30 minutes count the test only, per
repeat; process startup and the torch launch are out of them (the organizers' answers on the rerun clock), and the one time FP8
download and bf16 conversion of the release run before the command (`submission.yaml` notes).

## What it builds on

Halo's own packed scorer and FlashAttention 4 variable-length kernel are reused as they are. The manifest lists no work
of another participant (`builds_on` is empty).

## Limits

- Measured on B300 only, at the row's single point.
- This head never ran on a GPU: the 7.96x is one launch each of the earlier head, not a 3 repeat kit block,
  and the section 3 numbers are the entry commit's.
- The native RMSNorm is not bit equal to the stock forward. Its `loss_mean` has no kit verdict: one point, one launch
  (-0.000493 here, 65 percent of its 0.000762 floor; +0.00091 on an earlier Modal launch of another head, 118 percent of
  its 0.00077 floor, over it), P(pass) estimated at 0.88 to 0.98, central 0.97 to 0.98.
- The packed path needs FlashAttention 4 on a Mistral4 text tower with batch size above one, dropout off and a
  supported RoPE; the step stays stock on other families, at batch 1, under context parallelism, pipeline parallelism
  or an RDMA path. The gain is large at this batch layout and small when a batch holds few rows.
- The remainder master refuses expert LoRA, gradient accumulation above 1 and any optimizer but AdamWBF16 (the row needs
  none of them; `HALO_BF16_REMAINDER_MASTER=0` restores the fp32 master).

## Platforms used

- Modal: 8x B300 for the entry pair (one app, run `20261204-070836-ab-b300`, $97.52 metered) and six later apps ($133.48 in
  all, one of them lost, $231.0 with the pair); the earlier head's pair ran on Nebius (compute note below).
- Lovable: hosts the writeup with the measured results and the end to end command (URL: TODO).
- Baseten: one build. A coding agent on Baseten Model APIs finished the fused AdamW work of this entry on 2026-12-04, by
  11:28 CET. No GPU, sandbox, rollout or data generation ran there.

Compute note: the head's one pair of launches (2026-12-07, the earlier head) ran on a rented Nebius AI Cloud preemptible 8x B300 node, 61
minutes, $12.27, FP8 download and bf16 conversion included; plain GPU compute, not Token Factory.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
