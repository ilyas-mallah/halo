# Nemotron 3.5 Lightning, SMPO step on 8x H200: 4.955x the Halo base

Claimed result: 4.955x (+395.5%) on the kit's `nemotron-3.5-lightning-smpo-ep8` row at 4096x4, 100 steps, 8x H200. Tokens per second per GPU, median of 3 repeats a side: 7,257.8 on our head against 1,464.6 on the base. All five kit checks passed on every repeat. Peak allocated memory 45.5 GiB on the head against 75.7 GiB on the base. Kit run id `nemotron-smpo-kitrun-20261207-080924`, base `db5cca3f2`, head `416166b4f` (`e2627e762` in this branch's history, same tree). Source: `optimization/nemotron/reports/2026-12-07-smpo-kitrun-result.md`; raw `reports/2026-12-07-smpo-kitrun/result.json` and `report.txt`.

Terms. Base: the Halo kit at the commit named. Head: our branch. Kit: Halo's `scripts/benchmarks/reference/compare.py`, which runs both sides and prints the ratio. SMPO: a preference step that scores a chosen and a rejected reply for each prompt. EP8: expert parallelism over the 8 GPUs of one node. Window: steps 6 to 100 of the 100.

Two heads appear below.

- Judged head `416166b4f` (`nemo-h6-smpo-pf`; `e2627e762` in this branch's history, same tree): the kit block above, 3 repeats. It is the claimed number.
- Final head `nemo-h6-smpo-final4`, commit `71d4fe96d` (`1229d0007` in this branch's history, same tree): the judged head plus levers measured separately after the kit block (section "Levers added after the kit block"). It has no kit block yet and its 1-repeat preview (stage `nemotron-smpo-final-preview`) has not run. The claim is 4.955x, and the later deltas are measured, not kit-judged, one launch per arm.

## Entry

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16, revision a9904d24bcc1d289a1950fa9d2b978c47cf903b9
- Main row: nemotron-3.5-lightning-smpo-ep8. The e2e gain is the main row's speedup (organizers' answer of 2026-12-07, `reference/rules.md` R3.38); the other rows below are declared for modularity.
- Category: sft-step-time, the manifest's step label; the kit itself labels this row `step-time` (`rows.yaml:1205`), and we label it as the kit does.
- Best-use tracks: modal, lovable, baseten
- Team lead: @ilyas-mallah (TODO: confirm the handle; it was taken from the fork URL, `entry/writeup-notes.md`)
- Branch of the public fork with the final code: TODO (the public name is Ilyas's)

## What we did and why

The row trains a 30B mixture-of-experts model on 3,200 Tulu preference pairs, 4 pairs per GPU, 100 steps. In the base, 62 percent of the forward's tokens are padding (3.52 M real tokens, 9.36 M padded, `custom-row.md` section 6, simulation with the model's tokenizer, error about 2 percent), and the base reserves 130 GiB of the card's 140.4. Our changes, in the order they were measured:

1. Kernels for the Nemotron-H layers, carried from our SFT work: Triton kernels for the Mamba-2 scan, mixer, convolution and the gated-norm epilogue, and fused MoE route, gate-weight, expert-activation and permute kernels (`halo/kernels/mamba2_*.py`, `gateless_expert_ffn.py`, `relu_squared.py`, `moe_permute.py`, `moe_route_sort.py`, `nemotron_gate_weights.py`).
2. Padding-free forward. One flattened row with markers that tell each layer where a sequence starts, instead of a padded batch. The trainer already had the option, switched off. Our commit turns it on when the run is text only, has no context or pipeline parallelism, uses a flash attention backend, and the model family reads sequence markers (`seq_idx`). `HALO_SMPO_PADDING_FREE=0` restores the padded forward. 49 net lines (`reports/2026-12-06-smpo-padding-free-build.md`).
3. In the final head, four more levers, each switched on only for a padding-free SMPO run:
   - Prompt skip: compute the loss head only on the scored (reply) positions, not on the prompt.
   - W26: all-reduce the router and shared-expert gradients in one flat pass after backward, instead of with a hook per parameter (`HALO_EP_DEFER_DP_PARAMS`).
   - Checkpoint plan "plan3": the plan says which layers keep activations instead of recomputing them in backward. It prices memory on the real largest micro batch (10,849 tokens) instead of the worst-case bound (32,768), so it keeps layers that the worst-case bound rules out (`HALO_SMPO_CHECKPOINT_PLAN`).
   - Rank balance: the kit's sampler gives each rank 4 pairs with very unequal token counts (in a census of the row's batches the busiest rank has 7,143 flat tokens against a mean of 4,601, 1.55x, `reports/2026-12-07-smpo-balance-build.md`). The trainer regroups the 32 pairs of a step, after the kit's batch digests are taken, so every rank gets 4 pairs with near-equal tokens. Loss weights are kept exact (`HALO_SMPO_RANK_BALANCE`).
   - Also in the final head: the DeepEP all-to-all buffer is sized for the whole run at the first step (headroom 3.0 instead of 1.5, SMPO only), see "Step-time spike".

What this entry implemented and measured is listed in `reports/2026-12-07-lines-vs-gain.md` and the evidence table.

Step times of the pair that preceded the kit run: 2.38 s on the base control, 1.32 s on the head with padding-free off, 0.48 s with it on (`reports/2026-12-06-smpo-pf-pair-result.md`, launches 02, 04 and 03).

## Results

### Kit block, judged head `416166b4f` (3 repeats a side, interleaved, one discarded warm-up launch a side)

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

Gain 4.955 on one point (4096x4); noise margin 0.01; seed 42. Checks on every repeat: finite loss, batch digests (the head trains on the same batches in the same order as the base), order, data, signals (mean log-probability of chosen and rejected replies). The kit states that none of these checks see the optimizer update. We diffed the optimizer record: all 378 parameters that hold a gradient were updated on the head, the same as on the first base repeat. The head and the kit files were unmodified during the run (`result.json`: `kit_modified: false`, `head.modified: false`). Wall time: 1,778.2 s for 8 launches.

### Where the judged gain comes from (one launch each, no repeats)

From the pair on the same row and node type (`reports/2026-12-06-smpo-pf-pair-result.md`, run `nemotron-smpo-pf-pair-20261206-130131`): the head with padding-free off reads 2,600.2 tokens/s/GPU against 1,466.1 for the base control, 1.774x. Padding-free on gives 7,257.0: 2.79x over the padded head, 4.950x over the base control. This split has one launch per cell; only the 4.955x has repeats.

### Levers added after the kit block (measured, not kit-judged, n 1 per arm)

Both reads ran on Hugging Face Jobs, 8x H200, 4096x4, 100 steps, one launch per arm with the control run twice. Rates are the kit window's tokens/s/GPU, so they differ from the Nebius kit block by host; only the deltas inside one job are comparable.

Arms2, job ``, tree `nemo-h6-smpo-arms2` `4c41990a6` (`reports/2026-12-07-smpo-arms2-result.md`):

| Arm | tokens/s/GPU | Over control (mean 6,839.8) | Peak allocated / reserved, GiB |
|---|--:|--:|--:|
| control, prompt skip and W26 off | 6,835.7 and 6,843.9 | 0.12% apart | 45.5 / 49.4 |
| prompt skip + W26 | 6,947.6 | +1.57% | 40.86 / 43.92 |
| prompt skip + W26 + plan3 | 7,277.1 | +6.39% (+4.74% over skip + W26) | 50.4 / 53.6 |

The plan kept 16 of 52 layers at the exact bound (the worst-case bound kept 0). The measured peak allocated was 50.4 GiB against the 114.66 GiB the plan predicted, so its per-layer price is pessimistic. Prompt skip and W26 are not separable in this read (the control switches only prompt skip off).

Final1 arms, job ``, tree `nemo-h6-smpo-final-cand` `c4c5c8203`, every arm on skip + W26 + plan3 (`reports/2026-12-07-smpo-final1-arms-result.md`):

| Arm | tokens/s/GPU (window) | median step, s | peak reserved, GiB | step 1 loss |
|---|--:|--:|--:|--:|
| control | 7,352.4 | 0.4475 | 54.26 | 2.186105 |
| rank balance | 6,181.9 as recorded | 0.3412 (-23.8%) | 66.37 | 2.186226 |
| rank balance + bf16 reduce-scatter + FSDP unit width 4 | 9,475.2 (+28.9%) | 0.3387 (-24.3%) | 66.35 | 2.186226 |

Rank balance cuts the median step by 23.8%. With it the plan keeps 52 of 52 layers (nothing is recomputed), against 16 of 52 without it; that, more than the balanced all-to-all, explains the size. Batch digests were equal on every arm (driver `compare`); step 1 loss differs by 1.2e-4; the signal gaps (7.1e-5 and 1.9e-4 relative) are inside the spread of the two control launches (2.6e-4). Rank balance alone reads -16% in the window because of one step, see the next section. The third row also contains two levers that measured nothing (see "What did not work"), so +28.9% is not a clean figure for rank balance.


### Step-time spike (DeepEP buffer regrow)

In the rank-balance arm one step (step 60) took 22.58 s; the control has one 3.78 s step at step 92. The logs show the cause: the DeepEP all-to-all buffer ("arena") grew from 6,912 to 11,520 tokens per rank at step 59/60 in the rank-balance arms and from 10,752 to 16,640 at step 91/92 in the control, and the buffer is rebuilt on each growth. The kit's warm-up launch is a separate process, so the rebuild lands in the timed window. Excluding step 60, the window time of rank balance alone is 33.1 s against the control's 42.9 s (+30%). The final head sizes the buffer for the run at the first step (headroom 3.0 instead of 1.5; capacity only, no token or sum order changes, `halo/distributed/expert_parallel/deepep/capacity.py`; `reports/2026-12-07-smpo-final-head-build.md`). Not read on a GPU yet: that the larger buffer leaves dispatch and combine time unchanged, and that the series has no spike. The preview shows both.

### Loss

Mean loss over steps 2 to 100 is 1.38720 on the judged head and 1.39062 on the base, 0.25 percent lower. The shift is the same in all three head launches, so it is not run-to-run noise. The row does not check mean loss; it checks batch digests and signals, and both passed. We attribute the shift to the padding-free forward summing the same terms in another order. That is an attribution, not a proof: no GPU run separates it. On CPU the padding-free and padded forwards of a small Nemotron-H agree to 4.8e-7 in fp32 (`reports/2026-12-06-smpo-cpu-parity.md`). Step 1 loss differs by 0.08 percent.

### Evidence

| What | Id | File |
|---|---|---|
| Kit block, 4.955x | run `nemotron-smpo-kitrun-20261207-080924`, Nebius | `reports/2026-12-07-smpo-kitrun-result.md`, `reports/2026-12-07-smpo-kitrun/result.json`, `report.txt` |
| Cost and minutes of that run | ledger rows for the same tag | `tooling//` |
| Split: padded head 1.774x, unpadded 4.950x | run `nemotron-smpo-pf-pair-20261206-130131` | `reports/2026-12-06-smpo-pf-pair-result.md` |
| plan3 +4.74%, skip + W26 +1.57% | HF job `` | `reports/2026-12-07-smpo-arms2-result.md` |
| Rank balance -23.8% median step; bf16 and width inert | HF job `` | `reports/2026-12-07-smpo-final1-arms-result.md` |
| Final head build, default switches, buffer sizing, CPU tests | branch `nemo-h6-smpo-final4`, `71d4fe96d` (`1229d0007`) | `reports/2026-12-07-smpo-final-head-build.md` |
| CPU parity of the padding-free forward | branch `nemo-h6-smpo-pf-cpuparity`, `28fd2119e` | `reports/2026-12-06-smpo-cpu-parity.md` |
| Padding share of the base (62 percent) | simulation on the row's file | `custom-row.md` section 6 |
| Base re-pin: judging files, rows and configs equal between `db5cca3f2` and `12fac07e1` | | `reports/2026-12-07-base-repin-check.md` |
| Line counts | `git diff --numstat` against `12fac07e1` | `reports/2026-12-07-lines-vs-gain.md` |
| Tokenization 51.81x, data processing 48.51x | run `nemotron-b200-cpu-20261206-032239` | `reports/2026-12-06-b200-cpu-result.md` |
| SFT 1.945x | HF job `` | `sft-step-time/reports/2026-12-03-halo-f0-results.md` |

## Other rows declared (modularity)

These rows are not part of the 4.955x. They run on the same branch; the final head has no run of them.

| Row | Gain | Basis | Head measured |
|---|--:|---|---|
| `nemotron-3.5-lightning-sft-ep8` (SFT step) | 1.945x | kit result, 11 of 11 points, 3 repeats a side, base `db5cca3f2` (`sft-step-time/reports/2026-12-03-halo-f0-results.md`) | `1cd47b8a65b0`, the tree `opt-nemotron-final` carries |
| `nemotron-3.5-lightning-tokenization-cpu16` | 51.81x | kit `compare.py`, 3 repeats a side, 1 point, 3,634,064 to 188,286,501 text tokens/s on a 1-GPU B200 VM's CPU (`reports/2026-12-06-b200-cpu-result.md`) | `nemo-h6` `44d876545` |
| `nemotron-3.5-lightning-data-processing-cpu16` | 48.51x | same run, 2,966 to 143,885 rows/s | `nemo-h6` `44d876545` |

The Tekken encoder, the packer and the Parquet reader behind the two CPU rows (5,683 added lines) are on the final head, count in the line totals below, and do nothing in the SMPO row's timed window. They were measured on a Nebius VM, not on the judges' machine.

## Lines of code

Counted as the judges count them, `git diff --numstat` of `halo/` and `scripts/` against `12fac07e1`, tests apart (`reports/2026-12-07-lines-vs-gain.md`; the final head recomputed in `/`):

| Tree | Source added / removed | Tests added / removed |
|---|--:|--:|
| judged head `416166b4f` | +9,286 / -663 | +10,814 / -571 |
| final head `71d4fe96d` (`1229d0007`) | +9,441 / -697 | +12,684 / -573 |
| of which the padding-free commit | +56 / -7 (49 net) | |

The final head is the judged head plus the four levers and the buffer sizing, minus W21 (a two-micro-batch overlap, 443 added and 22 removed lines, never run on a GPU, off by default) and a dead helper (8 lines, moved into its test). The build report gives +9,365 / -692 for the commit before the last one (`b9051f78d`; the last commit adds 12 source lines). The data stack (5,683 added lines) stays in these totals.

## What did not work

- bf16 dense reduce-scatter (`HALO_BF16_GRAD_REDUCE`): +0.0% (7,353.7 against 7,352.4 tokens/s/GPU). The reduce-scatter is already hidden behind compute here. Removed from the final head (`reports/2026-12-07-smpo-final1-arms-result.md`).
- FSDP unit width 4 (`HALO_FSDP_LAYERS_PER_UNIT`): +0.6%, inside the 0.44% spread of the control launches. Removed.
- Plan at the worst-case bound of 32,768 tokens per micro batch: kept 0 of 52 layers, inert (`custom-row.md` section 28, run `20261206-144706-measure-h200`). Replaced by plan3 at the real bound.
- Closed-loop second keep pass for the SFT row: estimated +0.4 to 1.1 percent geometric mean for 40 to 100 lines against an out-of-memory risk it cannot see; not built (`reports/2026-12-07-closed-loop-keep-read.md`).
- Cost-balanced rank deal for the SFT row: the kit's SFT rows carry no document boundaries, every rank holds 6 documents of 8,192 tokens, and the census reads heaviest over mean rank 1.000 for attention cost and for Mamba chunks (`reports/2026-12-07-rank-cost-census.md`).
- Prebake of start-up work (branch `nemo-h6-prebake`, `c72a82d5b`, 138 lines plus a 21.6 MB binary): fixed cost 0.1 percent or less of a long run; held out of the head (`reports/2026-12-07-lines-vs-gain.md`).
- tmpfs scratch directory arm: dropped with the other fixed-cost levers, each worth 0.1 percent or less of a long run (`todo.md`, row "Dropped or superseded").

## Limits

- The final head is not kit-judged. The claimed 4.955x is the judged head `416166b4f`. The later levers have one launch per arm, on another host, and the final1 read was taken on `c4c5c8203`, which predates the final head's default switches, the SMPO-only W26 default and the buffer sizing. TODO: the 1-repeat preview of `71d4fe96d`, then the kit block if the kit accepts it.
- No GPU run covers the final head's switches together. Batch digests were equal on every final1 arm; the arms2 read recorded no digests or signals.
- Base: the kit block ran on `db5cca3f2`; the manifest pins `12fac07e1` (74 organizer commits newer, an ancestor of this branch). The kit's judging files, row definitions and configs are byte-equal at the two commits (`reports/2026-12-07-base-repin-check.md`), but the Halo rules say to measure again after the base moves. TODO: re-run on `12fac07e1` or get the organizers' confirmation.
- Hidden points: the row may be judged at 4096x1, 4096x2 and 4096x3. The final head `nemo-h6-smpo-final4` ran all three on 8x H200 (HF job ``, no env, 100 steps, one launch each after a discarded warm-up): no crash, out-of-memory or hang; 3,328, 6,347 and 8,825 tokens/s/GPU; peak reserved 39.6, 49.4 and 62.2 GiB against the 131 GiB gate (`reports/2026-12-08-hidden-points-result.md`). Not read: the base at these shapes and digest equality with the base (head digests are printed only). Rank balance is a no-op at batch 1 (one pair a rank).
- Memory: the base fits the H200 by 9.6 GiB (130.82 GiB reserved in the pair control launch against 140.4; 130.2 to 130.3 in the kit run). A node with less free memory would not fit the base. The arms2 tree with plan3 reserved 53.6 GiB and the final1 rank-balance arm 66.4 GiB (neither is the final head itself).
- Buffer headroom 3.0 was chosen from two runs' needs (first need 4,608 and 7,168 tokens per rank, largest 11,008); a first batch under 3,712 tokens would still regrow once.
- W26 averages the router and shared-expert gradients in flat fp32 buckets, so it agrees with the per-parameter hooks to fp32 rounding, not bit for bit. The kit's checks (digests, signals) read float sums with tolerance. It is on only for a padding-free SMPO run; `HALO_EP_DEFER_DP_PARAMS=0` keeps the hooks.
- Rank balance adds two all-gathers a step. A rank with fewer pairs than its peers would hang the equal-shape gather; the kit's 100 steps are far below one epoch.
- Category: whether a preference row counts as a step-time row is the organizers' decision (TODO: not sent).
- Hardware: H200 only. The kit lists the row for B300; not run there.
- Padding-free, plan3, rank balance and W26 apply only to a padding-free SMPO run; every other run keeps its previous path.
- Loss: mean loss is 0.25 percent lower on the judged head; the cause is an attribution (see Loss).

## How to reproduce

From a checkout of the head tree on one node with 8 H200 GPUs:

```bash
# the kit's run: base and head, interleaved, 3 repeats a side; prints the ratio
python scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-smpo-ep8 \
    --base 12fac07e14228bdd873c2dd06283f4f0325bb36f --points 4096x4 --repeats 3 --out results/smpo
python scripts/benchmarks/reference/compare.py report results/smpo

# one launch of this tree, one side only: prints tokens/s/GPU, not a ratio (this is run.command in the manifest)
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-smpo-ep8 --point 4096x4
```

The config is `scripts/benchmarks/reference/configs/nemotron-3.5-lightning-smpo-ep8.yaml`. The commands patch no file and set no variable. The kit block was run with `--base db5cca3f2f529557a50dc9c76d116469dfbbdb32` on the judged head; the kit files are equal at both commits. The `run` took 1,778.2 s for 8 launches on Nebius (`result.json`, `wall_seconds`). `run.minutes` is 3, written from measured launch walls and not from a separate timed run: a cold 8-GPU launch took 172.5 s and 128.9 s, a warm one 117 to 121 s, the data build 41 s (`reports/2026-12-07-smpo-arms2-result.md`, `reports/2026-12-08-hidden-points-result.md`).

## Third-party materials

| Name | Version | Used for |
|---|---|---|
| nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 | revision a9904d24bcc1d289a1950fa9d2b978c47cf903b9 | the model (`result.json`, `model.revision`) |
| allenai/llama-3.1-tulu-3-8b-preference-mixture | revision 78a6f00785946cd24276c5dd075f83a143a3b1e6, file `data/train-00000-of-00004.parquet` | the row's preference pairs: the first pairs in file order that fit the row, prompt within 2,048 tokens and each reply within the rest of 4,096 (`entry/submission.smpo-kit.yaml.draft`, `optimization.subset`) |
| HuggingFaceFW/fineweb-edu | config sample-10BT, revision 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9, file `sample/10BT/000_00000.parquet`, first 100,000 rows | the two CPU side rows (kit `rows.yaml` at `12fac07e1`) |
| HuggingFaceH4/ultrachat_200k | split train_sft, revision 8049631c405ae6576f93f445c6b8166f76f5505a | the SFT side row (kit `rows.yaml` at `12fac07e1`) |
| Hugging Face Transformers | 5.24.1 | `modeling_nemotron_h.py` (Apache 2.0): our `halo/kernels/mamba2_einsum.py` adapts its grouped chunk scan as the CPU path, test oracle and fallback |
| Liger Kernel | 0.8.4 | our loss head adapts `fused_linear_cross_entropy_backward` without its host synchronization |
| PyTorch / CUDA / NGC container | torch 2.11.0+cu130, CUDA 13.0, NGC PyTorch 26.03 | the kit image (`result.json`, `versions`) |
| Structured state space duality (Dao and Gu, arXiv 2405.21060) | | the algorithm our Mamba-2 scan kernel implements, written from the paper |
| Halo kit | commit `12fac07e1` (kit block run on `db5cca3f2`) | trainer, benchmark kit, DeepEP and FlashAttention as shipped in the kit image |

TODO: versions of DeepEP, FlashAttention and Triton as shipped in the kit image (not printed in `result.json`). TODO: third-party sources of the data stack (Tekken encoder, Parquet decoder) against the reuse register in `entry/writeup-notes.md`.

## Team lead

Team lead: @ilyas-mallah (TODO: confirm).

## Platforms used

All figures are from our records. The Nebius numbers are sums of the `settle` rows for stages named `nemotron-*` in `tooling//` (minutes and dollars as the ledger settled them; GPU hours are minutes divided by 60 times the GPUs of the node: 8 for the H200 nodes, 1 for the B200 read; the 20.5 min of the two arms2 attempts that never got a node are not counted as GPU time).

| Platform | What we used it for | Hours and spend |
|---|---|---|
| Nebius AI Cloud | GPU compute only, on preemptible nodes, driven by our job tool with the kit's own driver: the kit block `nemotron-smpo-kitrun-20261207-080924` (55.3 min, $8.13), the SMPO pair (45.1 min, $4.77), SFT pairs and hidden-point gap runs (133.5 min, $14.30), an end-to-end wall-clock run (52.0 min, $5.50), a B200 CPU read (31.0 min, $0.79). | 337.4 min in 11 settled ledger rows, $33.51. About 38.6 GPU hours: 285.9 min on 8-GPU nodes (38.1 GPU hours) plus 31.0 min on one B200 (0.5 GPU hours). Included: two arms2 attempts that never got a node (20.5 min, $0.02) and two gap attempts that failed at instance creation (12.0 min, $1.45). |
| Hugging Face Jobs | Runs on `h200x8` (8x H200): the SFT block (`f0`, job ``), the SMPO lever reads (arms2 jobs ``, failed at launch 00, and ``; final1 arms ``), and 8 other jobs from stages named `nemotron-*` (kernel tier, fit sweep, quack microbench, small-shape pair, offline GRPO probe and k1, 2026-12-05; TODO: flavor of each) | SFT block 11,526 s, about $128.67. SMPO reads: 109 s ($1.33), 770 s ($8.67) and 1,021 s ($12.00), $22.00 together. All 11 `nemotron-*` jobs: 6,265 s, $57.66. Estimates from the ledger's `cost_estimate_usd`; the usage page settles them (`//`). TODO: the other SFT stages of 2026-12-02 and 12-03 (named `j1`, `j2`, `j3`, `j4`, `r1-wide` and others) are in the same ledger without a track field |
| Modal | 8x H200 screens of the head's levers (run `20261205-195737-nemotron-screen-h200`, 10 launches, 2,162 s, metered $26.53, plus an earlier app that metered $4.86), a Modal copy of the SMPO kit run that hit its step limit before the third head repeat (about 2,615 s, metered $33.08, no result block, interim 4.60x with 3 base and 2 head repeats), and a 3-arm lever read (774 s, metered $10.54) | metered total $75.01 (26.53 + 4.86 + 33.08 + 10.54); about 1.6 node hours on 8x H200 (2,162 s, the first app's 332 s, 2,615 s, 774 s). Sources: `reports/2026-12-05-screen-results.md`, `custom-row.md` sections 26 to 28, `/modal-screen/*/run.json`, `/modal-smpo-kit/*/run.json`, `/modal-smpo-arms/*/run.json` (first app: `modal_side` 332 s in `/modal-screen/`) |
| vast.ai | Single-GPU Hopper rentals for kernel timing during development | TODO: hours and spend, `sft-step-time/hopper-run/README.md` |
| Baseten | Open models through Baseten Model APIs for lever research and the writeup's claim check, 43 logged agent runs. No sandboxes, no rollouts, no data generation. | tokens and spend TODO; the run list is `best-use/baseten/evidence.md` section 7 (count in section 10) |
| Lovable | Hosts this writeup | TODO: URL of the route |
| Hugging Face Hub | Model and dataset downloads | no spend |

Code that calls the platforms: `tooling//nebiusjob.py` (Nebius), `tooling//` (Hugging Face Jobs), `tooling/halo-modal/benchwarden/` (Modal).

## Agents

Coding agents used: Claude Code with claude-sonnet-5-5 and claude-opus-5-5, and Mistral Vibe with DeepSeek V4.1 Flash and GLM 5.3 Flash hosted by Mistral. Trajectories: TODO: Hugging Face address of the archive.

## Acknowledgment

- Rules read and accepted by: TODO: @github-handle, YYYY-MM-DD (Ilyas)
