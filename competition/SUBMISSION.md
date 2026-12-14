# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

- Row: `mistral-small-4-offline-grpo-ep8`, one point 6144x8, 8x B300, base commit `12fac07e1`.
- Change: the backbone scores the eight rows of an offline GRPO microbatch in one packed variable-length forward instead
  of eight dense ones, and the optimizer, gradient reduces, FSDP schedule, checkpointing and RMSNorm are tuned on top
  (nine switches, all on by default).
- Result: 7.959x, 1.8391 to 14.6368 samples/s/GPU, step 4.350 s to 0.547 s, one launch a side of the kit's
  `compare.py measure` (single launch, no kit verdict) of an earlier head whose step path is this head's text
  (`competition/results/earlier-head-pair-20261207/`).
- Kit pair of the packed scoring alone: entry commit `d44716cd`, 3 repeats, 1.55 to 8.23 samples/s/GPU, 5.30306x, kit
  check passed (`competition/results/20261204-070836-ab-b300/result.json`, provenance below).
- Not measured: this head has no kit pair and no GPU run of its own yet.
- Open check: the native RMSNorm default has no kit verdict for `loss_mean` (one launch each: gap -0.000493 against a
  floor of 0.000762); `HALO_MISTRAL_NATIVE_RMSNORM=0` restores Liger.
- Reproduce: `python scripts/benchmarks/reference/compare.py measure mistral-small-4-offline-grpo-ep8 --point 6144x8`.

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): async-rl (offline GRPO, Mistral Small 4 has no online RL in Halo)
- Reference row (optimization tracks): mistral-small-4-offline-grpo-ep8
- Best-use tracks: modal, lovable, baseten (see Platforms used)
- Team lead: @ilyas-mallah
- Branch of the public fork that holds the final code: opt-mistral-final

## What changed and why

The base scores the eight rows of an offline GRPO batch in eight dense FlashAttention 4 backbone forwards, one
checkpoint recompute per row. Halo already has a packed scorer and a variable-length kernel; this branch adds what lets
the row use them: a gate for a Mistral4 text tower (`halo/trainers/grpo/offline/offline_rules.py`), per-row positions
that restart at zero for YaRN and the stepped query scale, explicit cumulative sequence lengths so attention never
crosses a row, and the gather of each row's completion positions (`halo/trainers/grpo/logprob_scoring.py`). The backbone
then runs once per microbatch; this is the largest part of the gain, and the entry commit holds only this change.

On top of it the step runs nine switches, all code defaults reached by the run command with no variable, each restored to
the stock path by setting it to 0 and each logging when it engages or falls back: `HALO_FUSED_FP32_ADAMW`,
`HALO_BF16_REMAINDER_MASTER` (each fp32 expert master kept as a bf16 weight plus an int16 remainder owned by the AdamW
step), `HALO_ASYNC_HOOK_REDUCE`, `HALO_FSDP_FORWARD_PREFETCH`, `HALO_MEMO_GRAD_SWEEP`, `HALO_MISTRAL_SPLIT_CHECKPOINT_MIB`
(a retention gate over attention and gate-up activations), `HALO_SKIP_PRESENCE_AGREEMENT`, `HALO_LM_HEAD_OWN_FSDP_UNIT` and
`HALO_MISTRAL_NATIVE_RMSNORM`. The first eight leave the forward's arithmetic unchanged. The native RMSNorm does not:
Mistral Small 4's norm runs on torch's fused `F.rms_norm` in place of Liger's kernel in every process except one started
for the SFT script (decided from the command line), so it is on for this row and any other Mistral4 run, and some
activations differ from Liger's by one bf16 ulp. The base reads none of these switches.

The branch also ships a data stack, an optional extra with its own `HALO_` off switches, for the kit's
`mistral-small-4-tokenization-cpu16` and `mistral-small-4-data-processing-cpu16` rows (compiled Tekken encoder with a
committed prebuilt library, native packer, native Parquet decoder, a slice of the map cache key). The offline launch
does not call the encoder, so none of it is in the number below.

## Result

Result block: 1.8391 samples/s/GPU without the change and 14.6368 with it, 7.959x, one launch a side of the kit's
`compare.py measure` on one 8x B300 node, base `12fac07e1` against an earlier head with this head's step path, all
switches at their defaults (`competition/results/earlier-head-pair-20261207/`, table below).

Entry pair, the packed scoring alone: 1.55 samples/s/GPU without the change and 8.23 with it, 5.30306x (the ratio of the unrounded rates in the
result file), 8x B300, 6144 tokens, batch 8, 100 steps, seed 42, 3 interleaved repeats a side after one discarded
warm-up a side, peak allocated 240.81 to 233.20 GiB, window 92 s head and 490 s base per repeat. It is the entry
commit's pair, not this head's.

Provenance. `result.json` is the file of record. Its block was reconstructed from the run's judged point and notes
because the tool printed none: the archived copies of the kit files had CRLF line endings in 71 of 74 entries, so the
record says `kit_modified: true`. That run's base is `db5cca3f2`; this manifest's `base_commit` is `12fac07e1`, 74
commits later, and `git diff db5cca3f2 12fac07e1 -- scripts/benchmarks` is empty (so is the same diff of the three
`tests/common` helpers the kit hashes), so both bases hold the same kit and row config. The judges' rerun is the number
that counts.

| Number | Tree it belongs to | Record |
| --- | --- | --- |
| 5.30306x, 1.55 to 8.23, `loss_mean` and the other checks passed | entry commit `d44716cd` on base `db5cca3f2`, Modal, 3 repeats | `competition/results/20261204-070836-ab-b300/` |
| 7.959x, the result block (1.8391 to 14.6368 samples/s/GPU, step 4.350 s to 0.547 s, peak allocated 240.77 to 206.20 GiB); 7.348x with `HALO_MISTRAL_NATIVE_RMSNORM=0` (13.5131) | the earlier head on base `12fac07e1`, one launch each, one 8x B300 node, `compare.py measure` at 6144x8 | `competition/results/earlier-head-pair-20261207/` |
| none | this head | no GPU run yet |

The earlier head's launches record `halo_commit a77569315`, which is not a commit of this branch; its `halo/`,
`scripts/` and `tests/` trees are identical to those of commit `21b73f1da` of this branch. This head's step path (EP
layers, FSDP, grouped GEMM, gradient checkpointing, the retention gate and the optimizers) is, line for line, the text
that ran there. It differs from that text in: the start-up cuts below (never run on a GPU), two helper functions in
`halo/optimizers/remainder_master.py` and one in `halo/data/pipeline/native_bpe_classes.py` that nothing calls any
more, and the docstring of `mistral4_rms_norm_kernel`. The start-up cuts: the eval split is not tokenized or swept when
the config never evaluates, the generation dataset is built only when the run evaluates, the generation callback is
imported where it is built, and the default map worker count is fitted to the rows (8 on this row, 64 before).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-offline-grpo-ep8 --point 6144x8
```

8 GPUs, B300, 11 minutes for one launch of the slower base side. Convert the FP8 release to bf16 once and export
`REF_MISTRAL4_BF16` first (README, `agent-docs/optimization/reference-benchmarks.md` Setup); the conversion is not in the
command. The organizers' public FAQ answer on the 30 minute limit is "With one repeat it should. We also try to leave
launch time out of the limit."

## What it reuses from Halo

Halo's own packed scorer is reused as it is. From published libraries (`builds_on`): FlashAttention 4 4.0.0b37's
variable-length kernel, which the packed forward calls; the bf16 weight plus int16 remainder storage of Transformer
Engine's FusedAdam `store_param_remainders`, reimplemented in Halo's AdamW for the expert weights; Liger Kernel 0.8.4's
RMSNorm, which `HALO_MISTRAL_NATIVE_RMSNORM=0` restores.

## Limits

- B300 only, at the row's single point. This head has no GPU run of its own; its CPU tests pass
  (`competition/results/cpu-tests-frozen11.md`).
- The native RMSNorm default is not bit equal to the stock forward and its `loss_mean` check has no kit verdict: the one
  launch each of the earlier head gave -0.000493 (65 percent of the 0.000762 floor); the kit judges the check only over
  at least 3 launches a side, so one failed check would drop the row. `HALO_MISTRAL_NATIVE_RMSNORM=0` restores Liger.
- Step 1 gradient norm, printed and not judged: 2.449 on the base and 2.862 on the entry head in the entry pair (loss,
  `step1_loss` and `loss_mean` pass).
- The packed path needs FlashAttention 4 on a Mistral4 text tower, batch size above one, chunked GRPO log probs,
  dropout off and a supported RoPE; it stays stock under context parallelism, pipeline parallelism or an RDMA path. It
  is measured at this batch layout only and is expected to shrink when a batch holds few rows.
- The remainder master refuses expert LoRA, gradient accumulation above 1 and any optimizer but AdamWBF16, and a model
  only resumed from its bf16 half loses the remainder; it stores one fp32 value in 2^17 one ulp lower at the lone tie of
  its split, and the expert gradient is carried in bf16. `HALO_BF16_REMAINDER_MASTER=0` restores the fp32 master.
- The data stack's CPU rows were read on this head with the kit's `run`, 3 repeats a side, `kit_modified` false, verdict pass:
  66.78x tokenization (29.326 s to 0.439 s) and 50.87x data processing (32.405 s to 0.637 s), on one die of a local AMD Ryzen 9
  9950X3D (16 map workers on CPUs 0-7 and 16-23), not on the organizers' hardware (`competition/results/cpu-rows-head-20261210/`).
  An earlier build read 27.2x and 21.1x in a container, 5 repeats a side (`competition/results/data-stack-cpu-earlier-build-20261205/`).

## Platforms used

- Benchwarden, our own tool for the Modal runs: it capped each run in dollars (the cap becomes Modal's function timeout) and booked it in a shared ledger first, https://github.com/ilyas-mallah/benchwarden.
- Modal: 8x B300 for the entry pair (one app, run `20261204-070836-ab-b300`, $97.52 metered) and six later apps ($133.48
  in all, $231.00 with the pair), and shared CPU containers for the CPU reads. None of these invoices is in this
  repository.
- Lovable: hosts the writeup, https://optimizing-halo.lovable.app/opt-mistral.
- Baseten: one build. A coding agent on Baseten Model APIs worked on the fused AdamW kernel of this entry on 2026-12-04
- Baseten spend: about $300 for the whole team, shared by all seven entries; token counts were not tallied.
  (first commit `8c8cbf07a`). No GPU, sandbox, rollout or data generation ran there.

Compute note: the earlier head's one launch each ran on a rented Nebius AI Cloud 8x B300 node, 61 minutes, $12.27, FP8
download and bf16 conversion included; plain GPU compute, not Token Factory, and Nebius is not entered as a best-use
track.

## Coding agents used

Claude Code (claude-sonnet-5-5 and claude-opus-5-5), Mistral Vibe (DeepSeek V4.1 Flash and GLM 5.3 Flash, hosted by
Mistral) and Codex (gpt-6.2-sol); the same list is in `agents` of `competition/submission.yaml`.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @ilyas-mallah, 2026-12-14
- Agent trajectories (cleaned sessions of the team's coding agents, Apache-2.0): https://huggingface.co/datasets/ilyas-mallah/halo-agent-trajectories
