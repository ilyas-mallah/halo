# Nemotron 3.5 Lightning, SMPO step on 8x H200: 7.035x the Halo base (one launch a side), 6.403x on a second node, 4.955x in the kit's 3-repeat block of the earlier head

Claim: 7.035x on the kit's `nemotron-3.5-lightning-smpo-ep8` row at 4096x4, 100 steps, one node of 8x H200 (Nebius, preemptible): 10,331.9 against 1,468.6 tokens/s/GPU, from the kit's preview run (1 repeat a side with the kit's warm-up launch, `competition/results/20261210-final-run/`). The tip's code is `6c7c82517` (later commits change `competition/` only), the base `12fac07e1`. The kit's five checks passed (finite loss, batch digests, order, data, signals); peak allocated 62.5 against 75.9 GiB. A second preview of the same code on another node reads 6.403x (9,378.9 against 1,464.7, `competition/results/20261212-final-run-2/`): about 6.4x to 7.0x in two single-launch previews.
It is a preview: one launch a side has no noise margin and no kit verdict, loss_mean is not computed, and it is not a judged block. The earlier measured read is the kit's judged block of the head `416166b4f` (`fa36c861` here, same files outside `competition/`): 4.955x, 3 repeats a side, base `db5cca3f2`, 7,257.8 against 1,464.6 (`competition/results/20261207-smpo-kitrun/`).
The tip adds five levers that are on by default to that head (prompt skip, a deferred all-reduce of the router and shared-expert gradients, a checkpoint plan priced on the real micro batch, rank balance, DeepEP buffer headroom 3.0); each was read in a single-launch arm (below), and the preview is their first kit-run read together. `HALO_SMPO_RANK_BALANCE=0` is the unbalanced arm.
Not judged: the preview, the lever arms (one launch each, another host), the hidden points 4096x1 to x3, and the side rows (SFT 1.945x, tokenization 51.81x, data processing 48.51x), none re-run on the tip. Cold launch: the first launch on a node reads lower (6,033.7 against 7,257.0 tokens/s/GPU in the pair run; Triton kernels compile inside its steps); the kit's discarded warm-up launch absorbs that, in the preview as in the block. The base reserves 130.2 GiB of the card's 140.4.
Terms. Base: the Halo kit at the commit named. Head: our branch. Kit: Halo's `scripts/benchmarks/reference/compare.py`. SMPO: a preference step that scores a chosen and a rejected reply for each prompt. EP8: expert parallelism over the 8 GPUs of one node. Window: steps 6 to 100.

## Entry
- Track: opt-nemotron. Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16, revision a9904d24bcc1d289a1950fa9d2b978c47cf903b9
- Main row: nemotron-3.5-lightning-smpo-ep8 (the e2e gain is the main row's speedup, organizers' answer of 2026-12-07); the rows below are declared for modularity.
- Category: `sft-step-time` is the manifest's step label and the kit labels this row `step-time` (`rows.yaml:1205`); the organizers' answer of 2026-12-07 lets any row be the main one. Best-use tracks: modal, lovable, baseten.
- Team lead: @ilyas-mallah
- Branch of the public fork with the final code: `opt-nemotron-final`

## What we did and why
The row trains a 30B mixture-of-experts model on 3,200 Tulu preference pairs, 4 pairs per GPU, 100 steps. In the base, each micro batch of 4 pairs is padded to its longest sequence, and in the pair run below the padding-free forward reaches 2.79x the rate of the padded forward of the same head. The base reserves 130 GiB of the card's 140.4.
1. Kernels for the Nemotron-H layers, carried from our SFT work: Triton kernels for the Mamba-2 scan, mixer, convolution and gated-norm epilogue, and fused MoE route, gate-weight, expert-activation and permute kernels (`halo/kernels/mamba2_*.py`, `gateless_expert_ffn.py`, `relu_squared.py`, `moe_permute.py`, `moe_route_sort.py`, `nemotron_gate_weights.py`).
2. Padding-free forward: one flattened row with markers that tell each layer where a sequence starts. The trainer had the option, switched off. Our commit turns it on for a text run without context or pipeline parallelism, on a flash backend, for a family that reads `seq_idx`. `HALO_SMPO_PADDING_FREE=0` restores the padded forward. 49 net source lines (commit `fa36c861`, `git show --numstat fa36c861 -- halo scripts`).
3. In the tip, each switched on only for a padding-free SMPO run:
   - Prompt skip: the loss head runs only on the reply positions. Deferred all-reduce: the router and shared-expert gradients are all-reduced in one flat pass after backward, not by a hook per parameter (`HALO_EP_DEFER_DP_PARAMS`).
   - Checkpoint plan "plan3": prices memory on the real largest micro batch (10,849 tokens) instead of the worst-case bound (32,768), so it keeps layers the bound rules out (`HALO_SMPO_CHECKPOINT_PLAN`).
   - Rank balance: the 32 pairs of a step are the same, but the kit's sampler gives each rank 4 pairs of unequal token counts, so the busiest rank sets the step; the trainer regroups the pairs so each rank trains near-equal tokens. Which rank trains which pair therefore differs from the sampler's assignment. The kit's batch digests record the sampler's assignment, taken before the regroup, and cannot see the move. Loss weights make the objective equal to the unregrouped one up to summation order. `HALO_SMPO_RANK_BALANCE=0` is the unbalanced arm (the sampler's assignment).
   - The DeepEP all-to-all buffer is sized for the whole run at step 1 (headroom 3.0 instead of 1.5, SMPO only; `halo/distributed/expert_parallel/deepep/capacity.py`).
## Defaults that are on in the SMPO path
Present in the judged head `416166b4f` (and so in the 4.955x block) unless marked as the tip's:
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, set process-wide when `halo` is imported (every Halo run, not only this row) and no allocator setting is in the environment (`halo/__init__.py`); a set `PYTORCH_CUDA_ALLOC_CONF` or `PYTORCH_ALLOC_CONF` wins.
- AdamWBF16 on Hopper: the fused step's multi-tensor launch (the base keeps one tensor per launch outside sm_100 and sm_103), and the expert gradient divide and the clip scale taken into the fused step when the divisor is a power of two on bf16 CUDA params, else done in place (`halo/optimizers/adamw_bf16.py`, `halo/trainers/parallelism/grad_clipping.py`). No switch.
- `step_walk_memo`: the module-tree walk of the clip and the sweep is made once and reused; `step_walk_memo: false` in the YAML walks it each step.
- The tip's, not in the judged head, each only for a padding-free SMPO run: prompt skip (`HALO_SMPO_PROMPT_SKIP=0` off), the deferred all-reduce (`HALO_EP_DEFER_DP_PARAMS=0` off), plan3 (`HALO_SMPO_CHECKPOINT_PLAN=0` or `gradient_checkpointing_plan: off`), rank balance (`HALO_SMPO_RANK_BALANCE=0`), DeepEP buffer headroom 3.0 (`HALO_DEEPEP_ARENA_HEADROOM`), and the fp32 log-prob chunks kept for backward instead of recomputed (no switch).
Outside the SMPO row, not tied to a declared row: offline GRPO's unpadded step is on by default (`HALO_UNPADDED_GRPO=0` keeps the padded one) and ships with its own checkpoint plan and prepared-row path.
## Not the SMPO path
About 3.7k of the counted source lines sit on the SMPO and SFT paths; about 5.7k (`halo/data/pipeline`, `halo/data/sources`, `halo/data/preprocessed`) are the data stack of the two CPU rows. It includes C sources and committed libraries, `halo/data/pipeline/prebuilt/native_bpe-63ffd091dcc1197c.so` (sha256 6ca643b4b7850b020377b3e8f292f109c7c1eea9786d4b6cbc36dcec3cd6d9d5), `native_parquet-2d7bf348a0a11ff4.so` (aa7194d6d3bccf3f4398b62c5a0a0cd62c538341cd162e4951476a84441d34cb) and two class tables (`classes-*.zlib`). `python -m halo.data.pipeline.native_bpe_ship` rebuilds them from the C sources; a library that fails to load logs a `HALO_COMPILED_STATUS` line and the stock path runs. `HALO_NATIVE_BPE_LIBRARY=0` turns the encoder off, `HALO_NATIVE_BPE_SHIPPED=0` builds it in the run instead of loading the committed one, and `HALO_NATIVE_PACK_LIBRARY=0` packs the stock way. The Tekken encoder's tokenizer backend (`halo/data/pipeline/lazy_backend.py`) loads a `tokenizer.json`'s vocabulary and merges on demand and belongs to the same stack. Deleting the libraries only slows the CPU rows; the SMPO row's timed steps (6 to 100) do not call them.
## Results
### Kit previews of the tip (1 repeat a side, one discarded warm-up launch a side; two nodes)
First read: run `nemotron-smpo-final-run-nebius-20261210-195126`, Nebius preemptible 8x H200 (us-central1), 39.9 min settled, $12.32. Second read: another provider's 8x H200 node, 2026-12-12, 0.669 node hours, $27.95 (`competition/results/20261212-final-run-2/`). Both: head `6c7c82517`, base `12fac07e1`, point 4096x4, seed 42, kit files unmodified (`kit_modified: false`).

| | base, first read | tip, first read | base, second node | tip, second node |
|---|--:|--:|--:|--:|
| tokens/s/GPU, measured launch (warm-up launch) | 1,468.6 (1,468.2) | 10,331.9 (10,341.8) | 1,464.7 (1,463.6) | 9,378.9 (9,550.1) |
| peak allocated / reserved, GiB | 75.9 / 130.2 | 62.5 / 66.4 | 75.4 / 130.9 | 62.5 / 66.4 |
| median step, s (slowest step, s) | 2.379 (3.725) | 0.340 (0.847) | 2.391 (3.717) | 0.376 (1.085) |
| step 1 loss | 2.184304 | 2.186226 (0.09 percent apart) | 2.184304 | 2.186226 |

Raw ratios 7.035 (10,331.9 over 1,468.6) and 6.403 (9,378.9 over 1,464.7); the base reads within 0.3% on the two nodes and the head 9.2% lower on the second (9,378.9 over 10,331.9), cause not isolated. Checks: finite loss, batch digests (the sampler's rows, taken before rank balance's regroup), order, data, signals all ok. The kit prints no result block for a preview. The head's slowest step is 0.847 s (step 3), so the buffer regrow that took 22.58 s in the earlier rank-balance arm did not recur; peak reserved 66.4 GiB, as in that arm. The head's warm-up launch reads 10,341.8, within 0.1 percent of the measured one. Node, day and image differ from the earlier block's, and the two previews differ in node and day.
### Earlier kit block, judged head `416166b4f` (3 repeats a side, interleaved, one discarded warm-up launch a side)
| | base `db5cca3f2` | head `416166b4f` |
|---|--:|--:|
| tokens/s/GPU, 3 repeats | 1,464.6 / 1,464.1 / 1,466.0 | 7,257.8 / 7,246.9 / 7,264.7 |
| median (the kit's value) | 1,464.6 | 7,257.8 |
| peak allocated, GiB | 75.7 | 45.5 |
| peak reserved, GiB | 130.2 to 130.3 | 49.39 |
| seconds to the end of step 1, median | 58.8 | 46.5 |
| step 1 loss | 2.18430 | 2.18611 |
| mean loss over steps 2 to 100, 3 launches | 1.390913, 1.390919, 1.390039 | 1.387270, 1.387299, 1.387028 |
| step 1 gradient norm | 29.1 | 29.4 |

Gain 4.955 on one point (4096x4); noise margin 0.01; seed 42. Checks on every repeat: finite loss, batch digests (on the judged head the sampler's rows, which each rank trains, equal the base's. On the tip the recorder digests them before the in-step regroup: with rank balance, on by default there, pairs move between ranks inside the step, the per-pair loss weights are exact, and `HALO_SMPO_RANK_BALANCE=0` keeps the sampler's assignment), order, data, signals. The kit states that none of these see the optimizer update; we read the optimizer record: all 378 parameters holding a gradient were updated on the head, as on the first base repeat. Head and kit files unmodified (`result.json`: `kit_modified: false`, `head.modified: false`). Wall time 1,778.2 s for 8 launches.

Split, one launch per cell (run `nemotron-smpo-pf-pair-20261206-130131`, `competition/results/20261206-smpo-pf-pair/result.md`): head with padding-free off 2,600.2 tokens/s/GPU against 1,466.1 for the base control, 1.774x; padding-free on 7,257.0, 2.79x over the padded head and 4.950x over the base control. Step times: 2.38 s base control, 1.32 s padded head, 0.48 s padding-free head.

Loss. Mean loss over steps 2 to 100 is 1.38720 on the judged head and 1.39062 on the base, 0.25 percent lower, in all three head launches, so not run-to-run noise. The row checks batch digests and signals, not mean loss, and both passed. The padded arm of the same head already differs from the base at step 1 (0.10 percent), so the shift is not specific to the padding-free forward: the head's kernels, its optimizer path (below) and the forward's summation order all differ from the base, and no GPU run separates them. On CPU the head's test `tests/cpu/trainers/test_smpo_padding_free_default.py::test_flattened_forward_matches_the_padded_one` holds the padding-free and padded forwards of a tiny model equal to 1e-5 in fp32 (6 cases pass in the Halo CPU image). Step 1 loss differs by 0.08 percent.

### Levers added after the kit block (measured, not kit-judged, n 1 per arm)
HF Jobs, 8x H200, 4096x4, 100 steps, control run twice. Rates differ from the Nebius kit block by host, and the trees differ from the judged head; only deltas inside one job are comparable.

Arms2, one 8x H200 job, commit `af9a284b` in this history (same files outside `competition/` as `4c41990a6`, the sha the result file names; `competition/results/20261207-smpo-arms2/result.md`):

| Arm | tokens/s/GPU | Over control (mean 6,839.8) | Peak allocated / reserved, GiB |
|---|--:|--:|--:|
| control | 6,835.7 and 6,843.9 | 0.12% apart | 45.5 / 49.4 |
| prompt skip + deferred all-reduce | 6,947.6 | +1.57% | 40.86 / 43.92 |
| prompt skip + deferred all-reduce + plan3 | 7,277.1 | +6.39% (+4.74% over skip + deferred all-reduce) | 50.4 / 53.6 |

The plan kept 16 of 52 layers (the worst-case bound kept 0). Measured peak allocated 50.4 GiB against 114.66 GiB predicted, so its per-layer price is pessimistic. Prompt skip and the deferred all-reduce are not separable in this read.

Final1 arms, one 8x H200 job, commit `bc9c2ee2` in this history (same files outside `competition/` as `c4c5c8203`, the sha the result file names), every arm on skip + deferred all-reduce + plan3 (`competition/results/20261207-smpo-final1-arms/result.md`):

| Arm | tokens/s/GPU (window) | median step, s | peak reserved, GiB | step 1 loss |
|---|--:|--:|--:|--:|
| control | 7,352.4 | 0.4475 | 54.26 | 2.186105 |
| rank balance | 6,181.9 as recorded | 0.3412 (-23.8%) | 66.37 | 2.186226 |
| rank balance + bf16 reduce-scatter + FSDP unit width 4 | 9,475.2 (+28.9%) | 0.3387 (-24.3%) | 66.35 | 2.186226 |

With rank balance the median step is 23.8% lower (0.3412 s against 0.4475 s). With it the plan keeps 52 of 52 layers, against 16 of 52 without. The arms do not separate the two effects: no arm ran rank balance with the plan off. The plan's own estimate of the recompute that 52 kept layers remove is at most 67 ms of the 0.341 s step. The recorded batch digests (the sampler's rows, taken before the regroup) were equal on every arm; step 1 loss differs by 1.2e-4; signal gaps (7.1e-5 and 1.9e-4 relative) are inside the spread of the two control launches (2.6e-4). The third row also holds two levers that measured nothing, so +28.9% is not a figure for rank balance.

Step-time spike. In the rank-balance arm step 60 took 22.58 s; the control has one 3.78 s step at step 92. Cause: the DeepEP buffer grew from 6,912 to 11,520 tokens per rank at step 59/60 (control: 10,752 to 16,640 at step 91/92) and is rebuilt on each growth; the kit's warm-up launch is a separate process, so the rebuild lands in the timed window. Excluding step 60, rank balance alone reads 33.1 s against 42.9 s for the control (+30%). The tip's buffer sizing removes the regrow: the preview's slowest step is 0.847 s; dispatch and combine time was not compared with the arms. The hidden-point launches (4096x1 to x3, below) show no step above 0.9 s.
## Other rows declared (modularity)
Not part of the 4.955x or the preview; they run on the same branch and the tip has no run of them. The Tekken encoder, packer and Parquet reader behind the CPU rows (5,675 added lines: `git diff --numstat 12fac07e1 HEAD -- halo/data/pipeline halo/data/sources halo/data/preprocessed`) are on the final head, count in the line totals, and do nothing in the SMPO row's timed window; they were measured on a Nebius VM, not on the judges' machine.
- `nemotron-3.5-lightning-sft-ep8`: 1.945x, kit result, 11 of 11 points, 3 repeats a side, base `db5cca3f2`, head `1cd47b8a65b0` (`f61dfeac` in this history, same files outside `competition/`).
- `nemotron-3.5-lightning-tokenization-cpu16`: 51.81x, 3,634,064 to 188,286,501 text tokens/s, 3 repeats, 1 point, 1-GPU B200 VM's CPU, head `44d876545` (`d17a8b18` in this history, same files outside `competition/`).
- `nemotron-3.5-lightning-data-processing-cpu16`: 48.51x, same run, 2,966 to 143,885 rows/s, same head.
## Lines of code
Counted as the judges count them, `git diff --numstat` of `halo/` and `scripts/` against `12fac07e1`, tests apart. Source added / removed, tests added / removed:
- judged head `416166b4f` (`fa36c861`): +9,286 / -663 and +10,814 / -571. The head the levers were last built on, `b70f5cb7`: +9,441 / -697 and +12,684 / -573. This branch's tip: +9,435 / -698 and +12,725 / -585 (`git diff --numstat 12fac07e1 HEAD -- halo scripts`, and `-- tests`). Of these, the padding-free commit `fa36c861` is +56 / -7 (49 net). The tip is the judged head plus the levers above, minus a two-micro-batch overlap (off by default; its removal, commit `2d3832df`, deletes 443 lines and adds 22). The data stack (5,675 added lines) stays in these totals.
## What did not work
- bf16 dense reduce-scatter (`HALO_BF16_GRAD_REDUCE`): +0.0% (7,353.7 against 7,352.4 tokens/s/GPU), already hidden behind compute. Removed from the tip.
- FSDP unit width 4 (`HALO_FSDP_LAYERS_PER_UNIT`): +0.6% against the first control and +0.2% against the second; the two controls differ by 0.44%, so the 0.6% is not clearly outside run-to-run variation, and we claim no gain. Removed. (The carried arms file `competition/results/20261207-smpo-final1-arms/result.md` words this as "inside the control spread"; this sentence supersedes it.)
- Plan at the worst-case bound of 32,768 tokens per micro batch: kept 0 of 52 layers, so it changes nothing against a plan-free run (`competition/results/20261207-smpo-arms2/result.md`). Replaced by plan3.
## Limits
- Two single-launch previews on two nodes: 7.035x and 6.403x; the head rate differs 9.2% between nodes, cause not isolated. Each is one launch a side from the kit's preview run: no spread, no noise margin, no kit verdict. The 4.955x is the kit-judged block of the earlier head. The lever arms are single launches on other trees and another host, and the arms2 read recorded no digests or signals.
- Base: the kit block ran on `db5cca3f2`; the manifest pins `12fac07e1` (74 organizer commits newer, an ancestor of this branch). The kit's judging files, row definitions and configs are byte-equal at both (`competition/results/20261207-base-repin-check/result.md`), but the rules say to measure again after the base moves. The 3-repeat block has not been re-run on `12fac07e1`; the tip's preview ran on it.
- Hidden points: the row may be judged at 4096x1, 4096x2 and 4096x3. The parent of `b70f5cb7` (`aca22cbf`, tree `0739fdb8ee73`; `b70f5cb7` changes `halo/hardware.py` and `halo/models/attention/selection.py` by +25 / -3 lines) ran all three on 8x H200 (one 8x H200 job, 100 steps, one launch each after a discarded warm-up): no crash, out-of-memory or hang; 3,328, 6,347 and 8,825 tokens/s/GPU; peak reserved 39.6, 49.4 and 62.2 GiB against the 131 GiB gate. Not read: the base at these shapes and digest equality with the base. Rank balance is a no-op at batch 1 (`halo/trainers/preference/smpo_rank_balance.py`, `rank_balance_applies`).
- Memory: the base reserves 130.2 to 130.3 GiB in the kit run (130.82 in the pair control launch) of the card's 140.4, which leaves 9.6 to 10.2 GiB. A node with less free memory would not fit the base at 4096x4, and the row then gives no result block for any entry. The tip reserved 66.4 GiB in the preview (plan3 arm 53.6, rank balance arm 66.4: `competition/results/20261207-smpo-arms2/result.md`, `competition/results/20261207-smpo-final1-arms/result.md`).
- Buffer headroom 3.0 was chosen from two runs' needs (the first arenas of 6,912 and 10,752 tokens per rank at headroom 1.5, so first needs of 4,608 and 7,168; the largest need seen, 11,008, is in the comment at `halo/trainers/preference/smpo.py`, lines 95 to 97); a first batch much smaller than a later one would still regrow once. The deferred all-reduce averages in flat fp32 buckets, so it agrees with the per-parameter hooks to fp32 rounding, not bit for bit (the kit's checks read float sums with tolerance; `HALO_EP_DEFER_DP_PARAMS=0` keeps the hooks). Rank balance adds two equal-shape all-gathers to a step it regroups, and one all-gather in each percentile clip bound; a rank with fewer pairs than its peers would hang the equal-shape gather, and the kit's run gives every rank 4 pairs at each of its 100 steps.
- H200 only; the kit's fit note for the row is a B300 measurement, and the row was not run on B300 here. Padding-free, plan3, rank balance and the deferred all-reduce apply only to a padding-free SMPO run; every other run keeps its previous path.
## How to reproduce
From a checkout of the head tree on one node with 8 H200 GPUs. The 7.035x of the result block is the kit's preview, run from the root of the checkout with no environment set (warm-up and 1 measured launch a side; it prints no result block):
```bash
python competition/relaxed_repeats.py preview run nemotron-3.5-lightning-smpo-ep8 \
    --base 12fac07e14228bdd873c2dd06283f4f0325bb36f --repeats 1 --out results/final --timeout 600
```
The kit's judged comparison and one launch of this tree:
```bash
python scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-smpo-ep8 \
    --base 12fac07e14228bdd873c2dd06283f4f0325bb36f --points 4096x4 --repeats 3 --out results/smpo
python scripts/benchmarks/reference/compare.py report results/smpo
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-smpo-ep8 --point 4096x4
```
The first two commands are the kit's run (base and head, interleaved, 3 repeats a side, prints the ratio); the last is one launch of this tree, one side only: tokens/s/GPU, not a ratio (`run.command` in the manifest). Config: `scripts/benchmarks/reference/configs/nemotron-3.5-lightning-smpo-ep8.yaml`. The commands patch no file and set no variable. The kit block ran with `--base db5cca3f2f529557a50dc9c76d116469dfbbdb32` on the judged head and took 1,778.2 s for 8 launches on Nebius. `run.minutes` is 3: the wall of one `measure` launch (the command runs the head side only, no warm-up), from the pair run's launch walls, not a separate timed run: a first (cold) head launch 138.3 s, a warm one 107.5 s, the data phase 33 s (`competition/results/20261206-smpo-pf-pair/result.md`), with the checkpoint (65.8 GB) and the data already on the node; a download from an empty Hugging Face cache is not in that figure and was not timed. The kit's `run` of base and head takes longer: a base launch is 315 to 341 s, and the block's 8 launches took 1,778.2 s. `python scripts/benchmarks/reference/compare.py report competition/results/20261207-smpo-kitrun` prints the kit's table and result block again from the carried `result.json`, without a GPU.

## Third-party materials
- Model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16, revision a9904d24bcc1d289a1950fa9d2b978c47cf903b9. Data: allenai/llama-3.1-tulu-3-8b-preference-mixture, revision 78a6f00785946cd24276c5dd075f83a143a3b1e6, `data/train-00000-of-00004.parquet`, the row's pairs (the first in file order with prompt within 2,048 tokens and each reply within the rest of 4,096); HuggingFaceFW/fineweb-edu, sample-10BT, revision 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9, `sample/10BT/000_00000.parquet`, first 100,000 rows (the two CPU side rows); HuggingFaceH4/ultrachat_200k, train_sft, revision 8049631c405ae6576f93f445c6b8166f76f5505a (the SFT side row).
- builds_on: Hugging Face Transformers 5.24.1 (Apache 2.0), `modeling_nemotron_h.py`: `halo/kernels/mamba2_einsum.py` adapts its grouped chunk scan. Liger Kernel 0.8.4: the head loss adapts `fused_linear_cross_entropy_backward`.
- Environment: torch 2.11.0+cu130, CUDA 13.0, NGC PyTorch 26.03 (kit image, `competition/results/20261207-smpo-kitrun/result.json`, `versions`). Halo kit commit `12fac07e1` (kit block run on `db5cca3f2`): trainer, benchmark kit, DeepEP and FlashAttention as shipped in the kit image.
Pinned in the Hopper build of `Dockerfile` and in `uv.lock`: DeepEP V2 at upstream commit `af9a040`, FlashAttention 2 v2.8.3.post1, FlashAttention 3 at upstream commit `c46b8144f`, Triton 3.6.0 (`result.json` prints none of the four). Team lead: @ilyas-mallah.

## Platforms used
Figures are from our records, and a result file here carries only those of the runs it names (the kit block, arms2, final1 and hidden-points); Hugging Face Hub downloads cost nothing. Nebius numbers are sums of the settled cost rows of stages named `nemotron-*` (GPU hours = minutes / 60 times the node's GPUs: 8 for H200, 1 for the B200 read; the 20.5 min of two arms2 attempts that never got a node are not counted as GPU time).

| Platform | Used for | Hours and spend |
|---|---|---|
| Nebius AI Cloud | GPU compute on preemptible nodes with the kit's driver: kit block `nemotron-smpo-kitrun-20261207-080924` (55.3 min, $8.13), SMPO pair (45.1 min, $4.77), SFT pairs and hidden-point gap runs (133.5 min, $14.30), an end-to-end wall-clock run (52.0 min, $5.50), a B200 CPU read (31.0 min, $0.79), the tip's kit preview `nemotron-smpo-final-run-nebius-20261210-195126` (39.9 min, $12.32) | 377.3 min in 12 settled rows, $45.83. About 44.0 GPU hours: 325.8 min on 8-GPU nodes (43.4) plus 31.0 min on one B200 (0.5). Included: two arms2 attempts without a node (20.5 min, $0.02) and two gap attempts that failed at instance creation (12.0 min, $1.45). |
| Hugging Face Jobs | `h200x8`: SFT block (`f0`), and 13 jobs of stages named `nemotron-*` (SMPO lever reads: two arms2 attempts, the first failed at launch 00, and the final1 arms; the hidden points; a small smoke on one RTX PRO 6000; and 8 other jobs: kernel tier, fit sweep, quack microbench, small-shape pair, offline GRPO probe and k1, 2026-12-05; flavors not listed) | SFT block 11,526 s, about $128.67. SMPO reads: 109 s ($1.33), 770 s ($8.67) and 1,021 s ($12.00), $22.00 together. All 13 `nemotron-*` jobs: 6,991 s, $64.47 (one row per job from the job ledger, running seconds and each job's cost estimate summed; the SMPO reads, the hidden points (585 s, $6.67) and the smoke (141 s, $0.14) are inside). Estimates from each job's cost estimate; the usage page settles them. Other SFT stages of 2026-12-02 and 12-03 are not tagged with this track and are not in these totals, which count the `nemotron-*` stages only |
| Benchwarden | our own tool for the Modal runs: it capped each run in dollars (the cap becomes Modal's function timeout) and booked it in a shared ledger first, https://github.com/ilyas-mallah/benchwarden |
| Modal | 8x H200 screens of the head's levers (run `20261205-195737-nemotron-screen-h200`, 10 launches, 2,162 s, metered $26.53, plus an earlier app, $4.86), a Modal copy of the SMPO kit run that hit its step limit before the third head repeat (about 2,615 s, $33.08, no result block, interim 4.60x with 3 base and 2 head repeats), a 3-arm lever read (774 s, $10.54) | metered total $75.01 (26.53 + 4.86 + 33.08 + 10.54); about 1.6 node hours on 8x H200 (2,162 s, the first app's 332 s, 2,615 s, 774 s) |
| Brev (8x H200 node of another provider) | the tip's second kit preview, 2026-12-12 (0.669 node hours, $27.95) | about 5.4 GPU hours (0.669 x 8, derived); $27.95 |
| Baseten | Open models through Baseten Model APIs for lever research and the writeup's claim check, 43 logged agent runs. No sandboxes, no rollouts, no data generation. | about $300 for the whole team, shared by all seven entries; token counts were not tallied |
| Lovable | Hosts this writeup | https://optimizing-halo.lovable.app/opt-nemotron |

## Agents and acknowledgment
Claude Code with claude-sonnet-5-5 and claude-opus-5-5; Mistral Vibe with DeepSeek V4.1 Flash and GLM 5.3 Flash hosted by Mistral; Codex with gpt-6.2-sol. Trajectories: https://huggingface.co/datasets/ilyas-mallah/halo-agent-trajectories.
- Rules read and accepted by: @ilyas-mallah, 2026-12-14
