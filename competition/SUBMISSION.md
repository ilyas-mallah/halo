# gpt-oss 20B on Halo: offline GRPO packed into one FA4 varlen call, 1.978x on the kit

Marks: M measured, D derived from measured numbers (arithmetic shown), E estimate. Base `f08583f65e`; the shipped head is the base plus the offline GRPO pack, the SFT step set and the tokenization and data stack, with two default-off pack switches. Section 3 is the kit's run of commit `c35bde567` of this history (its tree differs from the measured one by comment and doc lines only, section 3); the shipped head is that commit plus the later commits of the branch (git rev-list --count c35bde567..HEAD) and differs from it in the code files listed in section 5.

## 1. What we did and why

The Halo reference row `gpt-oss-20b-offline-grpo-ep8` (offline GRPO, 8,192 rollout rows, 100 steps at 6144x8, 8x B300) pads every micro-batch to its longest row: 55.8 percent of the forwarded tokens are pads (padded over real tokens 2.265). Our branch forwards only the real tokens, so the step does less work and holds less memory. This is the declared main row: the pack lever is its whole gain, +143/-8 lines (commit `c35bde567`) for **1.978x (M)** on the kit's own measure, 16.9 to 33.5 samples/s/GPU, 3 repeats a side after one discarded warm-up, all four kit checks passing on every repeat (`competition/results/offline-grpo-ep8-6144x8/result.md`). The row is the stock row, declared with its own `compare.py measure` command (section 6).

The same branch also carries the work we did on two other kit rows, off, hardware-gated or not reached by the declared command: the SFT step set of `gpt-oss-20b-sft-ep8` (8x H200) and the compiled tokenization and data stack of the two CPU rows. Section 4 lists them with their own numbers.

## 2. Method: the pack lever

1. The padded forward holds batch x (longest prompt + longest completion) tokens; the row's pads are 55.8 percent of that.
2. The lever packs the rows of a micro-batch into one FA4 varlen call over their real tokens (`HALO_OFFLINE_GRPO_PACK_ROWS`, default `auto`).
3. It packs only when attention resolved to FA4, batch is above 1, there is no dropout, no CP, PP or cross-domain EP and the position is only rope; otherwise the padded forward stays and one line says why.
4. The loss, the batch digests and the data order are untouched; step1_loss moves 0.895 percent of the base's (0.033465 base, 0.033165 head; the printed digits read 0.896), 0.105 points inside the kit's 1 percent floor (`STEP1_LOSS_FLOOR` in `scripts/benchmarks/reference/judging.py`).
5. It is +143/-8 lines in three files of `halo/trainers/grpo/` at commit `c35bde567`; with the two default-off switches of section 5 the shipped head is +183/-12 in four files there. The whole branch over the base is +8,101/-229 halo lines (D, `git diff --numstat`), the rest being the side rows' code.

## 3. Numbers (8x B300, the kit's run on 2026-12-06 of the tree of commit `c35bde567bcd404d04fb9eed386456d79f11f128` (tree id `70343e74e0d9` as measured; the commit of this history has tree id `fb15f8fe35da`, which differs from the measured tree by one comment line in `halo/distributed/expert_parallel/placement.py` (a path inside a comment removed), one doc line and notes files, and by no executable line), against base `f08583f65e`; raw kit result `competition/results/offline-grpo-ep8-6144x8/result.json` and its printed block `report.txt` (its head_commit `b47ff7d81f82` is the pre-scrub twin of that commit, same tree id as measured); the shipped head is the later commits of the branch and has no B300 read)

| Reading | Base | Head | Gain | Mark | Source |
| --- | --- | --- | --- | --- | --- |
| Kit window, steps 6 to 100, samples/s/GPU | 16.9 | 33.5 | **1.978x** | M, kit block, 3 repeats, all checks pass | `competition/results/offline-grpo-ep8-6144x8/result.md`, verdict.gain 1.97797 |
| Peak allocated memory, GiB | 66.7 | 39.8 | 0.60x | M | same run |
| Step time, steps 2 to 100 | 0.476 s | 0.242 s | 1.97x | D (47.10 / 99 for base repeat 3, 23.96 / 99 for head repeat 1: the median repeat of each side) | same run, step times |
| Step time, kit window steps 6 to 100 | 0.473 s | 0.239 s | 1.98x | D (44.93 / 95 for base repeat 3, 22.72 / 95 for head repeat 1: the same two median repeats) | same run, step times |
| Run clock, launch out, an assumed 2,985 steps and an assumed data step of 25.84 s on both sides | 1,438 s | 740 s | 1.943x | E (2,985 x 0.4729 s = 1,412 s and 2,985 x 0.2392 s = 714 s, each plus 25.84 s; at the steps 2 to 100 rates 1.935x) | arithmetic on the run above |
| Same clock with an assumed data slice of 0.51 s on the head | 1,438 s | 714 s | 2.012x | E (714 + 0.51 s; the slice is not measured on this head) | arithmetic on the run above |
| Side evidence, not the declared clock: data + launch wall | 157.6 s | 112.1 s | 1.406x | D (kit launch medians 137.6 and 92.1 s plus 20 s data, assumed) | same result file |
| Side evidence: cold first launch, base first / head first | 274.6 s | 135.3 s | 2.030x / 0.742x | M | same result file |

Ceiling: 2.90x at the step roofline of 0.159 s (E: 0.242 s x (1 - 0.344), an idle share of an SFT H200 trace that this tree does not carry; E: (1,420 + 25.84) / (473 + 25.84) = 2.90x, 1,420 s = 2,985 x 0.4758 s (47.10 s / 99, base repeat 3) and 473 s = 2,985 x 0.1586 s, the steps 2 to 100 rates). The step is 336 TFLOPS, 14.9 percent of the bf16 peak (E, not derivable from this tree). No B300 trace of the offline row exists, so every step share of the ceiling is scaled from that SFT trace.

## 4. Side rows

Each is a separate kit row on the same branch. None is in the declared row's gain. SFT figures are one launch a side (one repeat; the kit needs 3 a side, `MIN_REPEATS` in `scripts/benchmarks/reference/judging.py`) of the measured tree, not re-measured on earlier heads of this history (section 5), recorded in `competition/results/side-rows/result.md`: diagnostics, not a kit result block.

| Row | Reading | Mark | Source |
| --- | --- | --- | --- |
| SFT `gpt-oss-20b-sft-ep8`, 8x H200, kit window tokens/s/GPU | 8192x2: 11,259 to 14,683, **1.304x**. 16384x1: 10,622 to 13,596, **1.280x**. 1024x1: 4,899 to 4,992, **1.019x**. Geomean of the three points with a base 1.194x. At 4096x5 the base ran out of memory and the head ran 15,317 at 101.4 GiB | M rates, D ratios | `competition/results/side-rows/result.md` |
| SFT on the reference run clock (the stack's data slice on the head) | 8192x2 **1.337x**, 16384x1 **1.310x**, 1024x1 **1.030x**, geomean 1.218x of the three points with a base. These are the same rates as the row above on a different clock, which is why they are higher | D, E basis (the stack's data slice is assumed) | arithmetic on the pair above |
| Expert placement on measured load behind a memory gate (LPT fit carrying the rank load across layers) | 8192x2 1.114x (3 repeats a side, greedy fit); LPT paired run 1.1870x over base (13,383.18 against 11,274.84, one launch each); peak 98.55 to 83.41 GiB | M | `competition/results/side-rows/result.md`; gate credits in `agent-docs/optimization/gpt-oss-switches.md` |
| Expert activation recompute | 0.9938x of the LPT arm at 8192x2, 83.41 to 75.27 GiB peak allocated, which admits 4096x5 where the base runs out of memory | M, one launch | `competition/results/side-rows/result.md` |
| QuACK varlen expert GEMMs | +8.79 percent at 8192x2 and +9.29 percent at 4096x5, one launch a side on 8x H200, not bitwise equal; +2.17 and +3.25 GiB | M | `competition/results/side-rows/result.md`; the memory figures also in `agent-docs/optimization/gpt-oss-switches.md` |
| Fused linear cross entropy as the default, supervised rows gather before the head | FLCE 1.0157x at 8192x1, one launch a side; the gather reads 69.98 against 83.83 ms at head level on 1 H200, step level not measured | M | `competition/results/side-rows/result.md` |
| Hopper AdamW multi tensor launch | 1.160x at 1024x1 on its own branch, 3 launches a side (the measured tree's pair reads 1.019x at that point, cause not investigated) | M | `competition/results/side-rows/result.md` |
| `gpt-oss-20b-tokenization-cpu16`, `gpt-oss-20b-data-processing-cpu16` (compiled o200k encoder, native Parquet read, packed stream, direct artifact write) | tokenization **64.5x** (4.46M against 287.9M text-tokens/s), data processing **60.1x** (4,253 against 255,754 rows/s), the kit's own `run` on earlier heads of this history (section 5) against the base, 3 repeats a side, kit verdict pass; an earlier run on a commit with the same data code read 66.5x and 56.7x, so the two rows vary by a few percent between runs. On the run clock above this is worth 1.035x end to end (E, 2.012x over 1.943x) | M, kit verdict, one die of one CPU not the judges' | kit `run` on earlier heads of this history (limits) in the judges' image, 2026-12-08, `competition/results/side-rows/result.md` (raw output not in this tree) |

Switches, all off for the declared command: placement runs only with `HALO_EP_PLACEMENT_WARMUP` set, recompute is `auto` (on where the memory gate needs it), quack is `auto` and off on non-Hopper GPUs, the Hopper AdamW change adds only sm_90 to the base's own gate, the stack's compiled path covers text-mode bakes and the offline row's bake never reaches it.

## 5. Limits

- step 1 loss: the pack moves it by 0.895 percent of the base's (1 percent band); the cause is the packed rows' restarted rope positions, whose bf16 tables differ from the padded forward's (comment in `halo/trainers/grpo/offline/offline_rules.py`). Two switches, default off and not enabled here, address it: `HALO_OFFLINE_GRPO_PACK_COLUMN_POSITIONS=1` keeps each packed row's padded column positions and `HALO_OFFLINE_GRPO_PACK_BF16_LOGITS=1` rounds the packed head's logits to bf16 (`tests/cpu/grpo/test_offline_grpo_pack_column_positions.py`). Neither has a GPU read, and no effect size is claimed. The same cause moves the step 1 gradient norm, which the kit prints and does not judge: base 3.0848 (range 3.0845 to 3.0857), head 3.3600 (3.3540 to 3.3641), +8.9 percent (`competition/results/offline-grpo-ep8-6144x8/result.json`).
- sm120 (RTX PRO 6000): in one try on 2026-12-08 the row's pinned FA4 (4.0.0b37, `Dockerfile`) refused learnable sinks there (message in `competition/results/side-rows/result.md`, no log kept), so the row stops at its first attention call on the base and on this head alike.

- The measured block is 1.978x on the tree of commit `c35bde567` (the kit's run, raw `competition/results/offline-grpo-ep8-6144x8/result.json`). The shipped head is the later commits of the branch (git rev-list --count c35bde567..HEAD) and has no B300 read. Over `halo` and `scripts` the head differs from commit `c35bde567` in these files only (`git diff c35bde567 HEAD -- halo scripts`, 37 files, +2,984/-1,182): `halo/data`, 29 files +2,917/-760, the compiled tokenization and data stack (11 of its modules are imported when the row's launch starts; at import they hash their own source files, define ctypes structure classes and constants, and do not compile, load a library, read the environment, start a thread or write a file; the row reads `ultrachat.jsonl` through the JSON builder and `prepare_generative_row`, which call none of them); the two default-off pack switches, `halo/kernels/head_logprobs.py` +22/-3 and four files of `halo/trainers/grpo` +45/-11; `halo/trainers/distributed_trainer.py` +2/-4 (the placement fit read as its default `lpt`; placement is off on this row); and two benchmark scripts under `scripts/benchmarks/` deleted, a memory-fit check and a rows-gather parity check (-408). Every other halo file the launch imports (`halo/kernels` fused_glu, moe_permute and quack_expert; `halo/distributed`; `halo/configs`; `halo/entrypoints`; `halo/model_loading`; `halo/models`; `halo/optimizers`) has the text of `c35bde567`. Tests and docs differ. CPU gates on this head (the image, no network, a cache holding the Qwen3-0.6B tokenizer): `tests/cpu/grpo` and `tests/cpu/data` 4,996 passed, 217 skipped, 0 failed; `tests/cpu/kernels`, `conventions`, `config`, the checkpoint, EP, placement and ETP files of `tests/cpu/parallelism` and the benchmarks 6,565 passed, 609 skipped, and 3 failing tests that the restore of the measured text exposed (uncatalogued variables, an undocumented config field), fixed in docs and test expectations and passing. Not run: the rest of `tests/cpu`, the GPU tests, any kit row on this head.
- Kit checks, from the kit run: step1_loss sits 0.895 percent of the base off the base's value against the 1 percent floor (the kit band is 0.033131 to 0.033800, the head reads 0.033165). loss_mean passed; the kit allows the larger of 0.5 percent of the base's mean and 4.55 standard errors of the difference at 3 launches a side (`LOSS_MEAN_FLOOR`, `LOSS_MEAN_SE_K` in `judging.py`) and refuses the check below 3; no pass probability for a rerun is claimed.
- The run clock 1.943x (E) is arithmetic on measured step rates and two assumed inputs (2,985 steps, a 25.84 s data step); the step reaches 14.9 percent of the bf16 peak and the 2.90x ceiling is arithmetic on an SFT trace's idle share, not a demonstrated path. The cold first launch depends on order: 2.030x with the base first, 0.742x with the head first.
- Step arms on the B300 offline row (8x B300, `competition/results/side-rows/result.md`): placement was admitted (predicted 123.0 GB against a 273.1 GB limit) and read 30.75 samples/s/GPU against a cold-launch control of 28.56, a warm control of 33.978 and the kit head of 33.456, so no gain is established; the quack GEMMs exit at step 0 with an illegal memory access on sm103. Both are off for the B300 row. The token balance across ranks is not shipped.
- The SFT row has a point where the base ran out of memory in our single launch (4096x5), so our geomean is over three points. The kit takes the gain over the points both sides fit and fails a point where a side fits in some repeats only (`fit_problems` in `judging.py`): how that reads for this row is a question for the organizers. The SFT numbers are single launches (one repeat) on H200 only. The side row levers are not bit identical to the base except the recompute and the AdamW launch (CPU tests; GPU equality of the recompute is not tested).
- Default-on levers of the side rows have no kit run of their own: the fused linear cross entropy default for gpt-oss, the supervised rows gather (`HALO_LOSS_ROWS_GATHER=auto`), the quack GEMMs (auto, Hopper only) and the Hopper AdamW multi tensor launch. Their figures are the single launches of section 4; the kit run of `c35bde567` ran with their code and defaults present, and none of them is isolated by it. Single launch figures with no raw file in this tree (the SFT pair, geomeans, spend cells) are diagnostics from `competition/results/side-rows/result.md`, transcribed.
- The two CPU rows' raw kit results are in `competition/results/side-rows/cpu-rows/` (tokenization 64.49x, data processing 60.13x, 3 repeats a side, verdict pass); they were read on earlier heads of this history (`6a8cbfe15cbc`, `6c2f430456d4`, pre-scrub commits) that differ from this head in one comment line, the 3 line `names_content` fix in `halo/data/pipeline/map_cache_key.py` (not called by those rows), tests and docs.
## 6. Reproduce

The declared command, the same on both trees, on one node of 8x B300, no environment variable (the pack lever defaults to `auto`):

```
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-offline-grpo-ep8 --point 6144x8
```

Config `scripts/benchmarks/reference/configs/gpt-oss-20b-offline-grpo-ep8.yaml`, seed and data_seed 42. The kit's own form, with the block of section 3: `python scripts/benchmarks/reference/compare.py run gpt-oss-20b-offline-grpo-ep8 --base f08583f65e4bb927f0f3d61d6d16daaa01ef7824 --repeats 3`.

Side row, SFT (not the declared command), one node of 8x H200:

```
HALO_EP_PLACEMENT_WARMUP=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-sft-ep8 --point 8192x2
```

Side rows, CPU: the kit's own `compare.py run` on `gpt-oss-20b-tokenization-cpu16` and `gpt-oss-20b-data-processing-cpu16` (3 repeats a side, 16 pinned CPUs).

## 7. Platforms used

- Compute, not a partner track: preemptible 8x B300 nodes of a cloud provider for the offline GRPO pair runs and the kit run of the measured tree; preemptible 8x H200 nodes for the SFT step pair. The full spend of the entry is not tallied.
- Benchwarden, our own tool for the Modal runs: it capped each run in dollars (the cap becomes Modal's function timeout) and booked it in a shared ledger first, https://github.com/ilyas-mallah/benchwarden.
- Modal: 8x H200 and 8x B300 apps for the SFT and offline GRPO paired runs and one offline GRPO smoke, 16 core containers for the CPU row reads.
- Hugging Face Jobs: 8x H200 for the SFT lever pairs (placement, quack, FLCE, AdamW).
- Baseten: Baseten Model APIs drove coding agents on two days; no GPU work ran there.
- Baseten spend: about $300 for the whole team, shared by all seven entries; token counts were not tallied.
- Lovable: the entry page, https://optimizing-halo.lovable.app/opt-gpt-oss.

## 8. What the row calls

- FlashAttention-4 varlen attention (the base image's own kernel, unchanged): the packed forward calls it.
- Liger Kernel 0.8.4 (LinkedIn, BSD 2 Clause): the fused linear cross entropy of the SFT row's loss.
- DeepEP (DeepSeek, MIT): the expert parallel dispatch of the base image, unchanged.
- quack-kernels 0.6.4 (Dao-AILab, Apache-2.0): the varlen expert GEMMs of the SFT row, in the judged image.
- Model `unsloth/gpt-oss-20b-BF16` (revision cc89b3e7fd423253264883a80a4fa5abc619649f, the kit's own pin of `openai/gpt-oss-20b`); data `openbmb/UltraFeedback` (the row's pinned 2,048 groups, revision 40b43656).

## 9. Team and acknowledgment

- Team lead: @ilyas-mallah
- Branch of the public fork that holds the final code: `opt-gpt-oss-final`
- Coding agents used: Claude Code (claude-sonnet-5-5 and claude-opus-5-5), Mistral Vibe (DeepSeek V4.1 Flash and GLM 5.3 Flash, hosted by Mistral), Codex (gpt-6.2-sol).
- Rules read and accepted by: @ilyas-mallah, 2026-12-14
- Agent trajectories (cleaned sessions of the team's coding agents, Apache-2.0): https://huggingface.co/datasets/ilyas-mallah/halo-agent-trajectories
