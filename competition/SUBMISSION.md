# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): async-rl (offline GRPO, Mistral Small 4 has no online RL in Halo)
- Reference row (optimization tracks): mistral-small-4-offline-grpo-ep8
- Best-use tracks: modal, lovable, baseten, nebius (see Platforms used)
- Team lead: @ilyas-mallah
- Branch of the public fork that holds the final code: opt-mistral-final

## What changed and why

The base trims each row of an offline GRPO batch to its real tokens and then scores the eight rows in eight separate
dense FlashAttention 4 backbone forwards, with one checkpoint recompute per row. This branch packs the real tokens of
the batch into one variable-length forward and gathers each row's completion prediction positions, so the backbone
runs once per microbatch (`halo/trainers/grpo/logprob_scoring.py`, gate in `halo/trainers/grpo/offline/offline_rules.py`).
Attention never crosses a row boundary: per-row positions restart at zero and the scorer passes explicit cumulative
sequence lengths. On top of that head the branch runs the fp32 AdamW step through a fused CUDA implementation with its
rounding pinned; five startup costs of the offline GRPO launch that an earlier head cut (the chat render and
tokenized splits prepared once and read back, the eval split and generation pass a run without an evaluation
never fires, the generation prompt folded into the one render pass, eight map workers, the generation callback
imported at its build site) are cut back out, so the launch renders and maps its data exactly as the base does.
The stack then keeps each fp32 expert master as the bf16 weight the grouped GEMM reads plus an
int16 remainder the AdamW step owns, retains the last layers' activations when the free memory allows it, schedules the
next FSDP unit's all-gather and the lm_head gradient reduce earlier, launches the router and shared expert gradient
all-reduces asynchronously, memoizes the gradient sweep's parameter walk and skips the presence agreement on a text only
run. These seven switches are the code defaults of this branch: the run command below reaches them with no variable,
the base reads none of them, and each variable set to 0 restores the stock path.

## Result

1.55 samples/s/GPU without the change and 8.23 with it, 5.3031x, on 8x B300, at the reference row's one point (6144
tokens, batch 8, 100 steps), seed 42, 3 interleaved repeats a side after one discarded warm-up a side. Peak allocated
memory drops from 240.81 to 233.20 GiB. These numbers are the paired run `20261204-070836-ab-b300` of the entry commit
`d44716cd`; the head this branch submits adds the fused AdamW and the stack. It ran once on 2026-12-07 on one
Nebius 8x B300 node, one launch each, not a kit block: 1.8391 against 14.6368 samples/s/GPU, 7.96x, peak allocated
206.20 GiB (`submission.yaml` notes). The 3 repeat block replaces this section before the cutoff.

One B300 job measured the stack, not as a kit pair (run `20261205-092735-mistral-b300-job2-b300`, three launches of
`compare.py measure` at 6144x8, the previous head twice and the stack once): median step over steps 6 to 100 0.6106 s
for the stack against 0.7487 s and 0.7543 s for the previous head, peak allocated 206.19 against 233.18 and 233.19 GiB.
That stack launch also ran the native RMSNorm, which this head now leaves on by default (`HALO_MISTRAL_NATIVE_RMSNORM=0`
restores Liger), so this head's own step time is TODO: the block. The 3 repeat result block of this head against the base: TODO, not run yet.

- seq 6k, batch 8: 1.55 to 8.23 samples/s/GPU

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-offline-grpo-ep8 --point 6144x8
```

8 GPUs, measured on B300, 11 minutes for the slower base side of one execution. The 30 minutes count the test only, per
repeat; the one time FP8 download and bf16 conversion of the release are outside it (admin statements S0018 and S0019,
`submission.yaml` notes).

## What it builds on

Nothing published by another participant. Halo's own packed scorer and FlashAttention 4 variable-length kernel are
reused as they are.

## Limits

- Measured on B300 only, at the row's single point.
- The packed path needs FlashAttention 4 on a Mistral4 text tower with batch size above one, dropout off and a
  supported RoPE; the step stays stock on other families, at batch 1, under context parallelism, pipeline parallelism
  or an RDMA path.
- The gain is large at this batch layout and small when a batch holds few rows.
- The section 3 numbers are the entry commit's, not this head's. This head has one launch each on one Nebius node
  (7.96x) and no 3 repeat kit block, so the kit's `loss_mean` verdict for it (native RMSNorm, 65 percent of its floor
  in one launch) is open.
- The remainder master refuses expert LoRA, gradient accumulation above 1 and any optimizer but AdamWBF16 (the row needs
  none of them; `HALO_BF16_REMAINDER_MASTER=0` restores the fp32 master).

## Platforms used

- Modal: the only source of 8x B300 for this entry. The judged pair ran as one 8x B300 app, run `20261204-070836-ab-b300`
  ($97.52 metered); six later 8x B300 apps measured single launches ($133.48 in all, $231.0 with the pair).
- Nebius: AI Cloud preemptible 8x B300 compute (not Token Factory): one r11 pair on 2026-12-07, 61 minutes, $12.27 (FP8 download and bf16 conversion included).
- Lovable: hosts the writeup with the measured results and the end to end command (URL: TODO).
- Baseten: one build. A Vibe agent on Baseten Model APIs finished the fused AdamW work, `mistral-adamw-fused` tip
  `11b4b2e9`, on 2026-12-04 between 11:15 and 11:28 CET. No GPU, sandbox, rollout or data generation ran there.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
