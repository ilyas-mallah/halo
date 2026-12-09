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

The base scores the eight rows of an offline GRPO batch in eight dense FlashAttention 4 backbone forwards, with one
checkpoint recompute per row. This branch packs the real tokens of the batch into one variable-length forward and gathers
each row's completion positions, so the backbone runs once per microbatch (`halo/trainers/grpo/logprob_scoring.py`, gate
in `halo/trainers/grpo/offline/offline_rules.py`). Per-row positions restart at zero and the scorer passes explicit
cumulative sequence lengths, so attention never crosses a row. On top of that change the step runs five more levers: a
fused fp32 AdamW step (`HALO_FUSED_FP32_ADAMW`), each fp32 expert master kept as a bf16 weight plus an int16 remainder
(`HALO_BF16_REMAINDER_MASTER`), asynchronous router and replicated-parameter gradient all-reduces
(`HALO_ASYNC_HOOK_REDUCE`), FSDP forward all-gather prefetch (`HALO_FSDP_FORWARD_PREFETCH`) and a gradient sweep that
walks the parameters once (`HALO_MEMO_GRAD_SWEEP`). A sixth switch moves forward bits: torch's fused RMSNorm in place of
Liger's kernel on the offline GRPO path (`HALO_MISTRAL_NATIVE_RMSNORM`), so some activations differ from Liger's by one
bf16 ulp. All six are code defaults reached by the run command with no variable, the base reads none of them, and a
variable set to 0 restores the stock path. Each logs when it engages or falls back; the remainder master refuses an
unsupported run with an error that names its switch.

The branch also carries a data stack (compiled Tekken encoder with a committed prebuilt library, native packer, native
Parquet decoder, a slice of the map cache key) for the kit's `mistral-small-4-tokenization-cpu16` and
`mistral-small-4-data-processing-cpu16` rows (`scripts/benchmarks/reference/rows.yaml`). This manifest enters the offline
row only, whose launch does not call the encoder, so none of the stack is in the number below. The CPU numbers on
record, 27.2x tokenization and 21.1x data processing, are container reads of an earlier build of the stack, not kit
pairs, not of this head and not kept in this repository. Three of five start-up cuts are in (eval split and generation
pass dropped for a run that never evaluates, generation callback imported where it is built, default map worker count
fitted to the rows, 8 on this row); the prepared-data read-back and the prompt fold are not. They act before step 1, and
the judged window is steps 6 to 100.

## Result

1.55 samples/s/GPU without the change and 8.23 with it, 5.30306x (the ratio of the unrounded rates in the result file),
on 8x B300, at the reference row's one point (6144 tokens, batch 8, 100 steps), seed 42, 3 interleaved repeats a side
after one discarded warm-up a side. Peak allocated memory drops from 240.81 to 233.20 GiB. These numbers are the paired
run `20261204-070836-ab-b300` (`competition/results/20261204-070836-ab-b300/result.json`) of the entry commit
`d44716cd`, which holds the packed scoring only (`kit_modified` true in its record), not of the head this branch submits.

This head has no pair and never ran on a GPU, so no 3 repeat kit block exists for it. Its nearest read is one launch each
of an earlier head on one 8x B300 node (2026-12-07, `compare.py measure` at 6144x8, same data and batch digests): 1.8391
against 14.6368 samples/s/GPU, 7.96x, step 0.547 s, peak allocated 206.20 against 240.77 GiB, step 1 loss -0.115095
against -0.115518; 13.5131 (7.35x) with `HALO_MISTRAL_NATIVE_RMSNORM=0`. The earlier head is the code of commits
`0fe8037a0` to `21b73f1da` (identical `halo/`, `scripts/` and `tests/` trees; the commit of the read is not recorded).
This head differs from it by three step-path pieces cut as inert (about 3 and 2.8 ms of its 547 ms step for two, by
the commit messages of `a04caf0c0` and `86a005a3a`; the third, `5158244ec`, engaged on 1 step of 100), the three
start-up cuts, and test-only helpers.

- seq 6k, batch 8: 1.55 to 8.23 samples/s/GPU

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-offline-grpo-ep8 --point 6144x8
```

8 GPUs, B300, 11 minutes for one launch of the slower base side. Convert the FP8 release to bf16 once and export
`REF_MISTRAL4_BF16` first (README, `agent-docs/optimization/reference-benchmarks.md` Setup); the conversion is not in the
command. The rerun clock follows the organizers' answer that the 30 minutes count one repeat's test only, with process
startup and the torch launch out of them; that answer is not in this repository.

## What it reuses from Halo

Halo's own packed scorer and FlashAttention 4 variable-length kernel are reused as they are.

## Limits

- B300 only, at the row's single point; this head's own gain is not measured.
- The native RMSNorm is not bit equal to the stock forward and its `loss_mean` has no kit verdict: -0.000493 at 65
  percent of the 0.000762 floor here (one launch), +0.00091 at 118 percent of 0.00077, over it, on one launch of another
  head. Neither read is kept in this repository. P(pass) at 3 launches a side is estimated at 0.88 to 0.98 (central 0.97
  to 0.98), not reproducible from it.
- The packed path needs FlashAttention 4 on a Mistral4 text tower, batch size above one, chunked GRPO log probs, dropout
  off and a supported RoPE; it stays stock under context parallelism, pipeline parallelism or an RDMA path. It is
  measured at this batch layout only and is expected to shrink when a batch holds few rows.
- The remainder master refuses expert LoRA, gradient accumulation above 1 and any optimizer but AdamWBF16 (the row needs
  none of them), and a model only resumed from its bf16 half loses the remainder; `HALO_BF16_REMAINDER_MASTER=0` restores
  the fp32 master.

## Platforms used

- Modal: 8x B300 for the entry pair (one app, run `20261204-070836-ab-b300`, $97.52 metered) and six later apps ($133.48
  in all, one of them lost, $231.00 with the pair), and shared CPU containers for the CPU reads. None of these invoices is in
  this repository.
- Lovable: planned host of the writeup; its address is not yet in this submission (`writeup` is empty).
- Baseten: one build. A coding agent on Baseten Model APIs worked on the fused AdamW kernel of this entry on 2026-12-04
  (first commit `8c8cbf07a`). No GPU, sandbox, rollout or data generation ran there.

Compute note: the earlier head's one pair of launches (2026-12-07) ran on a rented Nebius AI Cloud 8x B300 node, 61
minutes, $12.27, FP8 download and bf16 conversion included; plain GPU compute, not Token Factory, and Nebius is not
entered as a best-use track.

## Coding agents used

Claude Code (claude-sonnet-5-5 and claude-opus-5-5), Mistral Vibe (DeepSeek V4.1 Flash and GLM 5.3 Flash, hosted by
Mistral) and Codex (gpt-6.2-sol); the same list is in `agents` of `competition/submission.yaml`.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @ilyas-mallah, <!-- YYYY-MM-DD: the date is still to be filled -->
