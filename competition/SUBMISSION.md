# Submission

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): async-rl
- Reference row (optimization tracks): muse-glimmer-30b-offline-grpo-fsdp2
- Best-use tracks: modal, lovable, baseten
- Team lead: @ilyas-mallah
- Branch of the public fork that holds the final code: opt-meta-final

Code: commit `2174e670b25194297832365c995d9949c3f65f5b`, base_commit `f08583f65e` (the code commit; the branch tip adds files under `competition/` only). Headline: 3.775x samples/s/GPU at 4096x8 on 8x H200, one launch a side, not a kit block.

## What changed and why

The offline GRPO step padded every completion to the longest in its batch, so pads ran through every transformer block. It now packs a batch's real tokens into one row and scores it in chunks through Halo's packed scorer; loss masks and reduction are unchanged. On Hopper it adds Liger kernels, a token-balanced deal of rows across ranks with a selective checkpoint, forward prefetch, a varlen set built once and three host cuts; a gate keeps the base path below 5 rows a rank. A compiled data stack in `halo/data` serves two CPU side rows, not the main row. Lines: +7,093 / -137 in 54 files, `halo/data` +5,703 / -106 (`git diff --numstat f08583f65e 2174e670b -- halo scripts`).

## Result

Declared kit row, point 4096x8, 8x H200, 100 steps, seed 42: 3.775x samples/s/GPU over the base (5.8153 against 1.5403), median step 1.3722 s against 5.1703 s. One launch a side after one warm-up launch a side, Hugging Face Jobs, 2026-12-07 (`competition/results/early-test/`); not a kit block (`repeats: 1`). Batch digests equal on all five launches, step 1 loss inside the kit's 1 percent band, every loss finite. The number was read on commit `9e420fceb`; this head differs from it in data-preparation files this row does not run, two convention fixes, comments and tests only (`competition/results/equivalence.md`), and has not run on a GPU.

- Liger kernels: 3.081x off against 3.775x on, same job (`early-test/`); +17.5 percent step on an earlier tree (`lever-arms-modal/`).
- Rank balance with selective checkpoint: +29.65 percent step, earlier tree, one delta (the checkpoint alone ran on 0 of 95 steps); forward prefetch +7.07 percent (`lever-arms-modal/`).
- Varlen set built once: +5.05 percent, 74.0 of 1,466.4 ms (`h5-arm/`). AdamW multi-tensor launch, cached unwrap, GC freeze: no delta of their own.

Earlier measurements, not reproducible from this branch: the packed step alone was judged by the kit at 1.999x with 2 repeats a side. Deltas come from different trees and containers and do not multiply to 3.775x. Side rows (declared, not the gain): Glimmer tokenization 62.5x and data processing 58.3x, kit `compare.py run`, 5 repeats a side, checks pass, 16 pinned CPUs, 2026-12-08 (`competition/results/side-rows-cpu/`).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-offline-grpo-fsdp2 --point 4096x8
python competition/relaxed_repeats.py run muse-glimmer-30b-offline-grpo-fsdp2 --base f08583f65e
```

8 GPUs, H200 measured, about 11 minutes a repeat (launch walls 635.3 s base, 237.8 s head).

## What it builds on

Nothing beyond the base `f08583f65e` and the packages the judges' image ships (Liger Kernel, flash attention, PyTorch), used as installed; the same as `builds_on: []`.

## Uniqueness

Author dates of commits in this branch, from `git log -1 --format='%h %ad' --date=iso-strict <commit>`:

- Offline GRPO on real tokens as one packed row: `42d07696b`, 2026-12-02 21:40 +01:00
- Chunked scorer, default for the packed step: `d6fc44fa8`, 2026-12-03 19:32 +01:00
- Flash kernel (the image's), default for the packed step: `927758b96`, 2026-12-03 20:13 +01:00
- Compiled byte level BPE encoder, o200k grammar: `b70a8e422`, 2026-12-07 13:52 +01:00
- Pack and write the artifact in one pass: `82d62d77f`, 2026-12-05 04:59 +01:00
- Cached model unwrap: `9dd58af66`, 2026-12-07 08:47 +01:00
- Varlen set built once: `65fd546f6`, 2026-12-07 13:19 +01:00
- Rank balance, selective checkpoint: `631305e56`, `d465ed46a`, 2026-12-05 06:46, 05:57 +01:00
- Liger roles for Glimmer (the kernels are the library's): `24aa243d0`, `1d4f0047e`, 2026-12-05 05:35, 06:08 +01:00

The compiled encoder core is also part of this team's `opt-mistral` submission.

## Limits

- One launch a side, no kit block; the Glimmer rows are on a relaxed list of 2 repeats (the kit's floor is 3).
- Loss mean, by the kit's formula projected to 3 repeats a side from 2 launches: gap 0.002946 against 0.005194 allowed (margin 0.57). Pass probability about 0.89 with the standard deviation taken as known (2 degrees of freedom), about 0.78 with it uncertain; with the Liger kernels off (3.081x) about 0.98 and 0.92 (`competition/results/loss-mean.md`).
- The Liger kernels move the step 1 gradient norm by 8.2 percent (1.4375 against 1.3281). `liger_default.py` turns `use_liger_kernel` on where the YAML leaves it off, with a WARNING. The AdamW multi-tensor launch applies to every sm_90 run, with no switch.
- Rank balance changes which rank scores which rows, not the rows of a micro-step; the kit's digests record the sampler's micro-batches, the loss denominator is global, `HALO_OFFLINE_RANK_BALANCE=0` turns it off.
- Peak reserved memory 133.09 of 139.81 GiB against 112.40 GiB for the base; the checkpoint budget reacts to the measured peak.
- Hidden shapes: 4096x2 and 4096x4 ran 15 steps without a crash or out-of-memory error (peak reserved 98.70 and 103.17 GiB) on the base path (fewer than 5 rows a rank), with no base launch and no ratio (`competition/results/hidden-shapes-x2-x4/`). 5 to 7 rows a rank and other shapes are not measured. A rerun takes about 2 x 635 s + 2 x 238 s with launch walls. More: `competition/results/DETAILS.md`, `not-shipped.md`.

## Platforms used

- Hugging Face Jobs: the 8x H200 runs of `competition/results/`, the earlier kit block, small 1x H200 jobs; 8x H200 $24.67, $12.00, $35.33, $4.67, 1x H200 $0.08, $1.41, $2.25, $1.83.
- Benchwarden, our own tool for the Modal runs: it capped each run in dollars (the cap becomes Modal's function timeout) and booked it in a shared ledger first, https://github.com/ilyas-mallah/benchwarden.
- Modal: four 8x H200 apps, two stopped apps, a CPU container pass; 8x H200 $53.78 metered, about $11.60 estimated, CPU pass $2.985 for all of the team's heads.
- Lovable: hosts the page for this entry, https://optimizing-halo.lovable.app/opt-meta. Baseten: coding agents on open models, shared by the team's entries, no GPU work; 351 sessions, 130.2 session hours.
- Baseten spend: about $300 for the whole team, shared by all seven entries; token counts were not tallied.

## Coding agents used

Claude Code (claude-sonnet-5-5 and claude-opus-5-5), Mistral Vibe (DeepSeek V4.1 Flash and GLM 5.3 Flash, hosted by Mistral) and Codex (gpt-6.2-sol).

## Acknowledgment

- Rules read and accepted by: @ilyas-mallah, 2026-12-14
- Agent trajectories (cleaned sessions of the team's coding agents, Apache-2.0): https://huggingface.co/datasets/ilyas-mallah/halo-agent-trajectories
