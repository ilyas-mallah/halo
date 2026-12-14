# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): sft-step-time (the kit's own speedup of the main row, a kit step-time row)
- Reference row (optimization tracks): gemma4-26b-a4b-smpo-ep8 (main row: the organizers allow any row as the main row); the SFT row gemma4-26b-a4b-sft-ep8 and the CPU rows are extra rows
- Best-use tracks: modal, lovable, baseten
- Team lead: @ilyas-mallah
- Coding agents used: Claude Code (claude-sonnet-5-5 and claude-opus-5-5), Mistral Vibe (DeepSeek V4.1 Flash and GLM 5.3 Flash, hosted by Mistral), Codex (gpt-6.2-sol)
- Branch of the public fork that holds the final code: opt-gemma-final (its last commit at the cutoff is the frozen head)

## What changed and why

The main row is the SMPO preference row of Gemma 4 26B-A4B (4096 tokens, batch 4, 100 steps). The step: the SMPO trainer runs padding free. Gemma's attention resolves to a document-isolating flex sliding path that the padding free gate refused as a dense backend; accepting it lets the pairs be concatenated without padding, so the step stops computing on pad tokens. Three more changes on that path, each switched: the DeepEP arena is built once for the run's padded bound, so no step grows it inside the timed window (HALO_SMPO_ARENA_FLOOR=0 turns it off); the step's pairs are dealt over the ranks by their padding-free tokens, below the batch digests, each pair keeping the weight of the rank that sampled it so the objective is the sampler's (HALO_SMPO_RANK_BALANCE=0 is the one-line fallback); and the head scores only the scored positions (HALO_SMPO_PROMPT_SKIP=0 turns it off). The row reads 2.908x in the kit's preview of the branch tip (1,490.9 to 4,336.1 tokens/s/GPU, 1 repeat a side with warm-up, no kit verdict, every printed check ok, peak allocated memory 87.6 to 40.0 GiB) and 2.832x in an earlier same-job read of an earlier tree (4,272.3 against two base launches of 1,506.7 and 1,510.1); see Result.

Extra rows, reported for modularity: the SFT row of the same model (an FFPA attention dispatch for the five 512-wide global layers with a first-launch install fallback, a windowed sliding flash (it also serves the SMPO row), a shape gate, a chunked exact global backward and a stock zero-count guard: 1.1394x kit step geomean, derived), and a tokenization and data-processing carve in halo/data (the shared compiled stack, kit rows 18.00x and 17.95x). Counted halo/ and scripts/ lines over the competition tip b33183caa: +6,921 / -173, net 6,748 (D, `git diff --numstat b33183caa HEAD -- <paths>`), of which `halo/data` 5,233 (the shared data stack), `halo/models/attention` 619, expert placement with its MoE plumbing 621 (off; `halo/distributed/expert_parallel/placement.py`, `halo/trainers/parallelism/expert_placement.py`, `halo/distributed/expert_parallel/moe_layer`, `halo/distributed/expert_parallel/config.py`, `halo/checkpoint/parallel/ep.py`, `halo/trainers/distributed_trainer.py`, `halo/trainers/loop/checkpointing.py`), the SMPO trainer paths 229 (`halo/trainers/preference`, `halo/distributed/expert_parallel/deepep`, `halo/env.py`, `halo/distributed/rank_uniform_env.py`, `halo/configs`), the rest 46. The SMPO preview was read on the branch tip 0599ea1f1; the frozen head is the commit that adds its result files to competition/ and nothing else. Each other number names the commit of this history it was measured on, or one whose tree is identical to the measured commit: the SMPO same-job read on 41a2e82f9 (the head differs from it in data-stack files the SMPO row imports but does not call, in the file name of the tokenize map's cache, in the kit data step's tokenizer load, which runs the stock load for Gemma 4 and gave equal token ids on real preference rows, and in the rank balance skip, which the main row never enters), the two further head launches on a58467065, the earlier preview on a0f252ce1, the SFT points on 3c61b4ffe, the CPU rows on 660a530d2 (its `halo`, `scripts` and `tests` trees equal the measured ones; later commits of this branch change `halo/data/pipeline/map_cache_key.py` and the offline GRPO import, and the CPU rows were not read again after them), the Nebius reads on e9c2687fa. The tip preview's raw files are in `competition/results/nebius-h200-2026-12-11` (`artifacts`); the other reads carry no result files on this branch.

## Result

SMPO step time, the main row: tokens/s/GPU of the kit's `compare.py measure` for `gemma4-26b-a4b-smpo-ep8`, one point (4096x4), 100 steps, 8x H200, one node (Hugging Face Jobs h200x8). The first row is the kit's own preview (`relaxed_repeats preview run`) of the branch tip, 1 repeat a side with warm-up on Nebius 8x H200, no kit verdict, not a kit result block (the kit takes 3 repeats a side, `MIN_REPEATS`); its raw files are in `competition/results/nebius-h200-2026-12-11`. The second row is an own check on an earlier tree: one head launch between two base launches of one job (Hugging Face Jobs h200x8). The third is the preview of the first head.

| read | commit | hardware | base tokens/s/GPU | head tokens/s/GPU | speedup |
| --- | --- | --- | --- | --- | --- |
| 4096x4, kit preview (PREVIEW) | 0599ea1f1, the tip | 8x H200, one node, Nebius | 1490.9 | 4336.1 | 2.908x |
| 4096x4, same-job read (SINGLE LAUNCH) | 41a2e82f9, earlier tree | 8x H200, one node, Hugging Face Jobs | 1508.4 (1506.7, 1510.1) | 4272.3 | 2.832x |
| 4096x4, first head preview (PREVIEW) | a0f252ce1, padding free only | 8x H200, one node, Hugging Face Jobs | 1513.3 | 3650.4 | 2.412x |

Tip preview, other values: signals (mean over 100 steps) logps/chosen head -1.08173 against base -1.08839 (0.61 percent) and logps/rejected -0.869 against -0.87408 (0.58 percent), inside the kit's 1.25 percent floor; time to first step 125.6 s base, 56.2 s head; step 1 loss 24.8389 base, 24.7209 head.

Same-job read (41a2e82f9) signals (mean over 100 steps): logps/chosen head -1.07915 against base -1.08775 and -1.087 (0.76 percent from the base means), logps/rejected -0.86722 against -0.87058 and -0.87063 (0.39 percent); the kit's band is at least 1.25 percent of the base median, so logps/chosen has 0.49 percent of it left and logps/rejected 0.86. Batch digest 7faa29f29bc5 on every launch. Step 1 loss reads 24.8389 on the base and 24.7209 on the head; the cause is not isolated. A 2 rank CPU test with unequal token counts gives equal loss, gradients and signals to 1e-5, and step 1 loss is not one of this row's checks (batch digests and signals). The head's arena never regrows (the base's grows once during the run, at step 3, in each of its two launches of the same-job read; the first preview's head, which had no arena floor, grew it at step 56); two further head launches of the same code (a58467065) read 4,275.6 and 4,293.1 tokens/s/GPU. The tip preview is a 1 repeat read, not a kit result block; the frozen head differs from the tip it read (0599ea1f1) in competition/ only.

SFT extra row (gemma4-26b-a4b-sft-ep8): tokens/s/GPU, derived (D) from an earlier measured head with the optimizer step put back (43.6 ms), because the judged SFT command no longer exports the Hopper AdamW switch (it moved the 1024x8 loss mean 1.26 percent off the base); the final SFT block has not run.

| point | hardware | base tokens/s/GPU | head tokens/s/GPU (D) | speedup (D) |
| --- | --- | --- | --- | --- |
| 1024x1 | 8x H200, one node | 2801.7 | 2743.70 | 0.9793x |
| 1024xmax (batch 8) | 8x H200, one node | 7893.55 | 8016.69 | 1.0156x |
| 2048x1 | 8x H200, one node | 4719.76 | 5111.50 | 1.0830x |
| 2048xmax (batch 5) | 8x H200, one node | 8433.66 | 9554.49 | 1.1329x |
| 4096x1 | 8x H200, one node | 6342.24 | 7324.02 | 1.1548x |
| 4096xmax (batch 2) | 8x H200, one node | 6964.76 | 8840.37 | 1.2693x |
| 8192x1 | 8x H200, one node | 6078.46 | 8472.16 | 1.3938x |

Geomean 1.1394x over the seven judged SFT points (D). The larger shapes (16384x1, 32768x1 and the capped max-batch guesses) fit neither side on H200.

CPU rows, extra rows on the compiled data stack (the kit's own `compare.py run`, 3 repeats a side, every kit check ok, a judge simulation of the head on one CPU die of a single machine with 16 workers): tokenization 18.00x (4.58M to 82.5M text-tokens/s, launch 31.1 s to 8.7 s), data processing 17.95x (4,289 to 76,982 rows/s, launch 31.5 s to 8.5 s); a judged-class container read of the head with the stack was not run (the shared stack's own container read was 12.96x and 11.84x).

## Platforms used

- Benchwarden, our own tool for the Modal runs: it capped each run in dollars (the cap becomes Modal's function timeout) and booked it in a shared ledger first, https://github.com/ilyas-mallah/benchwarden.
- Modal: the SFT readings (the head's pairs on 8x H200, one app) and the shared stack's tokenization and data-processing container read (16 cores) ran as Modal apps, the Halo kit's own `compare.py` is what ran there; the CPU rows reported above were read on one CPU die of a single machine, not on Modal.
- Lovable: the writeup site, https://optimizing-halo.lovable.app/opt-gemma.
- Platforms used: Baseten. A coding agent read two Gemma 4 CPU rows through Baseten Model APIs on an earlier form of the encoder (core only: data processing 2.175x, tokenization 2.183x); the rows of the frozen head are the ones reported above, and no claim of priority rests on these numbers. An earlier study priced a Gemma H200 entry and advised against it: B300 memory, the same work already in place. On 2026-12-04 between 11:15 and 11:28 CET two Baseten runs worked the Gemma backward pass and the softcap head design, the last Baseten use of this entry. No GPU work ran on Baseten. Credit used: the H200 study and these builds drew on one key, the CPU row read on another. No sandbox, no rollout, no data generation.
- Baseten spend: about $300 for the whole team, shared by all seven entries; token counts were not tallied.
- Other compute (plain facts, not best-use platforms): Hugging Face Jobs ran the SMPO reads (one 8x H200 node per run); Nebius AI Cloud. One preemptible 8x H200 node in eu-west1 ran this entry's OOM probe ladder at $0.79 a GPU hour, $6.74 settled, about 8.5 GPU hours (derived: $6.74 / $0.79 a GPU hour). The SFT head of that day (e9c2687fa) against the base (f08583f65), one launch a side: peak reserved memory 130.3 of 139.8 GiB on the base at 1024x10 against 125.6 on the head, 124.6 against 120.5 at 1024x9, 114.0 against 110.3 at 1024x8, 109.5 against 106.6 at 8192x1, 123.3 against 124.0 on the grpo 6144x8 row and 135.57 against 135.53 GiB on the self-distill 16384x1 row, and the base's 1024x11 OOM which is the answer that band was asked for. The same node read the expert placement A/B **1.073x** on median step at 8192x1 and the head's time to first step **6.0 s (8192x1) and 7.5 s (1024x8) above the base**, traced to the `sdpa_flex_sliding` warm-up line, and the paired steady steps 1.467x at 8192x1 and 1.062x at 1024x8. Driver status `INCOMPLETE` on 34 of 37 steps: the OOM is a result and the two self-distill failures were the check script, not the launches. GPU compute only, the kit image as it ships: no Token Factory, no inference API, no data generation.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-smpo-ep8 --point 4096x4
```

8x H200, one node; the kit's own measure line of the SMPO row at its one point (the head runs padding free by default). One 100 step launch is about 160 s on the head and 390 to 450 s on the base (time to first step 62.4 s and 135.5 s in the preview read); the first run on a fresh container adds the model and dataset download. The SFT extra row is not part of the judged command: it needs the FFPA fetch and build before `compare.py measure gemma4-26b-a4b-sft-ep8 --point <seq>x<batch>`, which this branch does not carry, so the SFT numbers above are those of an earlier measured head.

## What it builds on

- vipshop/ffpa-attn (pinned 8439aeb3479aad4999789391617f3688f0411406): the FFPA attention kernel the SFT row fetches and builds; the dispatch, the GQA handling and the short-row floor are ours.

## Limits

- Expert placement (621 counted lines with its MoE plumbing) is off the judged command; one pair exists (8192x1, Nebius, one launch a side, e9c2687fa): 1.073x on the median step, the placed launch's loss series stays inside the kit's 5 percent band against the stock base (CPU check with one base launch, worst step 4.45 percent) and its largest step difference from the unplaced launch is 3.78 percent. No gain is claimed for it.
- One launch a side on the step row; 1024x8, 2048x5 and 4096x2 are indicative (base probes in another container); the block on the final head has not run, so every SFT number is from an earlier measured head.
- Kit checks on the G3 pairs: `loss_band` fails at 2048x1 (step 6) and 4096x1 (steps 3 and 5), `loss_mean` reads -0.35 and -1.91 percent there against one base launch that is the outlier.
- The carve is the Gemma SentencePiece path and refuses a foreign tokenizer; the FFPA path covers only the five 512-wide global layers and rows under 128 tokens keep the stock path.
- On gemma4-26b-a4b-sft-ep2, step 2 of the loss band may fail after our numerics changes (any kept kernel; the Hopper AdamW, whose bf16 rounding moved the loss mean, is off); per the organizers' FAQ a failure of the step-2 band alone is accepted if every other check passes. On the measured launches of the judged row the kit's checks passed except loss_band at 2048x1 step 6 and 4096x1 steps 3 and 5 and loss_mean at those points (-0.35 and -1.91 percent), none of them step 2.
- Not tested: the FFPA fallback was never exercised on a real failed install (the fallback paths have CPU tests in `tests/cpu/models/test_ffpa_global_attention.py`); the head was not measured on the other Gemma rows (sft-ep2, dpo-lora-ep8, reward-ep8, embedding-ep8, self-distill-ep8, offline-grpo-ep8).

## Acknowledgment

- Rules read and accepted by: @ilyas-mallah, 2026-12-14
- Agent trajectories (cleaned sessions of the team's coding agents, Apache-2.0): https://huggingface.co/datasets/ilyas-mallah/halo-agent-trajectories
