# gpt-oss 20B on Halo: offline GRPO packed into one FA4 varlen call, 1.978x on the kit

Marks: M measured, D derived from measured numbers (arithmetic shown), E estimate, TODO no source yet. Head `gptoss-step1-fp32` 5758d49d5 (ship-all 8204c3db5 plus two default-off pack switches), base `f08583f65e`.

## 1. What we did and why

The Halo reference row `gpt-oss-20b-offline-grpo-ep8` (offline GRPO, 8,192 rollout rows, 100 steps at 6144x8, 8x B300) pads every micro-batch to its longest row: 55.8 percent of the forwarded tokens are pads (padded over real tokens 2.265, `reports/2026-12-06-lever1-offline-grpo-pack.md`). Our branch forwards only the real tokens, so the step does less work and holds less memory. This is the declared main row: the pack lever is its whole gain, +143/-8 lines for **1.978x (M)** on the kit's own measure, 16.9 to 33.5 samples/s/GPU, 3 repeats a side after one discarded warm-up, all four kit checks passing on every repeat. The row is the stock row, declared with its own `compare.py measure` command (section 6).

The same branch also carries the work we did on two other kit rows, switched and off for the declared command: the SFT step set of `gpt-oss-20b-sft-ep8` (8x H200) and the compiled tokenization and data stack of the two CPU rows. Section 4 lists them with their own numbers.

## 2. Method: the pack lever

1. The padded forward holds batch x (longest prompt + longest completion) tokens; the row's pads are 55.8 percent of that.
2. The lever packs the rows of a micro-batch into one FA4 varlen call over their real tokens (`HALO_OFFLINE_GRPO_PACK_ROWS`, default `auto`).
3. It packs only when attention resolved to FA4, batch is above 1, there is no dropout, no CP, PP or cross-domain EP and the position is only rope; otherwise the padded forward stays and one line says why.
4. The loss, the batch digests and the data order are untouched; step1_loss moves 0.90 percent (0.033465 base, 0.033165 head), inside the kit's 1 percent floor.
5. It is +143/-8 lines in three files (`halo/trainers/grpo/`). The whole branch over the base is +7,595/-210 halo lines (D, `git diff --numstat`, `reports/2026-12-07-ship-all-head.md`), the rest being the side rows' code.

## 3. Numbers (8x B300, kit run of the earlier head `gptoss-final-c9-ogrpo` b47ff7d81 against base `f08583f65e`; that head carries the same pack lever and the same SFT step set; the shipped head's own read is TODO)

| Reading | Base | Head | Gain | Mark | Source |
| --- | --- | --- | --- | --- | --- |
| Kit window, steps 6 to 100, samples/s/GPU | 16.9 | 33.5 | **1.978x** | M, kit block, 3 repeats, all checks pass | run `gptoss-ogrpo-c9-kitrun-b300-20261206-114540`, `result.json` verdict.gain 1.97797 |
| Peak allocated memory, GiB | 66.7 | 39.8 | 0.60x | M | same run |
| Step time, steps 2 to 100 | 0.476 s | 0.242 s | 1.97x | D (47.16 / 99, 23.96 / 99) | `ceiling.md` s1 |
| Step time, kit window steps 6 to 100 | 0.473 s | 0.239 s | 1.98x | D (44.93 / 95, 22.72 / 95) | `ceiling.md` s2 |
| Reference run clock (one full run of the 100k sample, launch out), data step at the base's 25.84 s on both sides | 1,447 s | 740 s | 1.956x | D (2,985 steps at the measured step rates, 1,421 s and 714 s, plus 25.84 s) | `ceiling.md` s5 |
| Same clock with the stack's data slice of 0.51 s on the head | 1,447 s | 715 s | 2.025x | E (the `-tok` slice; the carve branch's own re-measure is TODO) | `ceiling.md` s5 |
| Side evidence, not the declared clock: data + launch wall | 157.6 s | 112.1 s | 1.406x | D (kit launch medians 137.6 and 92.1 s plus 20 s data, assumed) | `custom-row.md` s4, s9 |
| Side evidence: cold first launch, base first / head first | 274.6 s | 135.3 s | 2.030x / 0.742x | M | `ceiling.md` s2, `custom-row.md` s9 |
| Cost of the kit run | | | | 35.2 min, $4.72 | `tooling//` |

Ceiling: 2.90x at the step roofline of 0.159 s (E: 0.242 s x (1 - 0.344), the sibling SFT trace's idle share, `ceiling.md` s3; D: (1,421 + 25.84) / (473 + 25.84) = 2.90x, 473 s = 2,985 steps x 0.1586 s). The measured step is 336 TFLOPS, 14.9 percent of the bf16 peak. No B300 trace of the offline row exists, so every step share in `ceiling.md` s6 is scaled from the SFT row's H200 trace.

## 4. Side rows

Each is a separate kit row on the same branch. None is in the declared row's gain. SFT figures are one launch a side on the c9 head (`gptoss-final-c9`), not re-read on the shipped head (TODO), and are diagnostics, not a kit result block.

| Row | Reading | Mark | Source |
| --- | --- | --- | --- |
| SFT `gpt-oss-20b-sft-ep8`, 8x H200, kit window tokens/s/GPU | 8192x2: 11,259 to 14,683, **1.304x**. 16384x1: 10,622 to 13,596, **1.280x**. 1024x1: 4,899 to 4,992, **1.019x**. Geomean of the three points with a base 1.194x. At 4096x5 the base ran out of memory and the head ran 15,317 at 101.4 GiB | M rates, D ratios | `reports/2026-12-06-c9-step-pair-read.md` |
| SFT on the reference run clock (the stack's data slice on the head) | 8192x2 **1.337x**, 16384x1 **1.310x**, 1024x1 **1.030x**, geomean 1.218x of the three points with a base. These are the same rates as the row above on a different clock, which is why they are higher | D, E basis | `ceiling.md` s5 |
| Expert placement on measured load behind a memory gate (LPT fit carrying the rank load across layers) | 8192x2 1.114x (3 repeats a side, job , greedy fit); LPT lab pair 1.1870x over base (13,383.18 against 11,274.84, one launch each); peak 98.55 to 83.41 GiB | M | `sft-step-time/placement/notes.md`, `sft-step-time/reports/2026-12-05-placement-lpt.md` |
| Expert activation recompute | 0.9938x of the LPT arm at 8192x2, 83.41 to 75.27 GiB peak allocated, which admits 4096x5 where the base runs out of memory | M, one launch | `sft-step-time/reports/2026-12-05-expert-act-recompute.md` |
| QuACK varlen expert GEMMs | +8.79 percent at 8192x2 and +9.29 percent at 4096x5, one launch a side on HF h200x8 (job ), not bitwise equal; +2.17 and +3.25 GiB | M | `sft-step-time/reports/2026-12-05-quack-step-pair-ready.md` s6 |
| Fused linear cross entropy as the default, supervised rows gather before the head | FLCE 1.0157x at 8192x1, one launch a side; the gather reads 69.98 against 83.83 ms at head level on 1 H200, step level not measured | M | `sft-step-time/flce/REPORT.md`, `ideas.md` |
| Hopper AdamW multi tensor launch | 1.160x at 1024x1 on its own branch, 3 launches a side (the c9 pair reads 1.019x at that point, cause unread: TODO) | M | `sft-step-time/reports/2026-12-05-hopper-adamw.md`, `ideas.md` |
| `gpt-oss-20b-tokenization-cpu16`, `gpt-oss-20b-data-processing-cpu16` (compiled o200k encoder, native Parquet read, packed stream, direct artifact write) | tokenization **66.5x** (4.19M against 278.6M text-tokens/s), data processing **56.7x** (4,568 against 259,067 rows/s), the kit's own `run` on the shipped head against the base, 3 repeats a side, kit verdict pass. On the reference run clock this is worth 1.035x end to end (E, 2.025x over 1.956x, `ceiling.md` s5) | M, kit verdict, our dev CPU not the judges' | `reports/2026-12-08-freeze-rehearsal.md`, `ceiling.md` s5 |

Switches, all off for the declared command: placement runs only with `HALO_EP_PLACEMENT_WARMUP` set, recompute is `auto` (on where the memory gate needs it), quack is `auto` and off on non-Hopper GPUs, the Hopper AdamW change adds only sm_90 to the base's own gate, the stack's compiled path covers text-mode bakes and the offline row's bake never reaches it.

## 5. Limits

- step 1 loss: the pack moves it by 0.895 percent of the base's (1 percent band); the cause is the packed rows' restarted rope positions. A default-off switch (`HALO_OFFLINE_GRPO_PACK_COLUMN_POSITIONS=1`) cut the shift 5x to 16x in a one rank read of the real 20B on 1x B200 (2026-12-08); it is not enabled here and has no read at 6144x8.
- sm120 (RTX PRO 6000): measured 2026-12-08, the row's pinned FA4 (b37) refuses learnable sinks there, so the row fails at its first attention call on the base and on this head alike; no sm120 run of the row can exist (HF job ).

- The measured block is 1.978x on the earlier head; the shipped head `gptoss-ship-all` has no B300 read yet (TODO) and its gates were CPU only (ruff, `tests/cpu/grpo` 2,554 passed, the stack and lever test sets; not run: the whole `tests/cpu`, GPU tests, the kit rows on this head, `reports/2026-12-07-ship-all-head.md`). The dead code cut changed two Triton kernels' signatures: identical TTIR and PTX opcodes without a GPU, a GPU parity read is TODO.
- Kit checks, from the kit run: step1_loss sits 0.104 percent of the base inside the 1 percent floor (deterministic). loss_mean passes with probability 0.97 to 0.99 at 3 repeats (0.965 with the sample's parameter uncertainty, 10 to 90 percent 0.92 to 0.99, bar 0.9, `reports/2026-12-07-loss-mean-pass-probability.md`); with one repeat and the floor alone it is 0.24 to 0.49.
- The reference-run clock 1.956x is arithmetic on measured step rates; the step reaches 14.9 percent of the bf16 peak and the 2.90x ceiling is arithmetic on a sibling's idle share, not a demonstrated path. The cold first launch depends on order: 2.030x with the base first, 0.742x with the head first (`custom-row.md` s9).
- Step arms on the B300 offline row (`reports/2026-12-07-step-arms-retry-read.md`): placement was admitted (predicted 123.0 GB against a 273.1 GB limit) and read 30.75 samples/s/GPU against a cold-launch control of 28.56, a warm control of 33.978 and the kit head of 33.456, so no gain is established; the quack GEMMs exit at step 0 with an illegal memory access on sm103. Both are off for the B300 row. The token balance across ranks is not shipped.
- The SFT row has a point where the base does not fit (4096x5), so its geomean is over three points; a partial base fit withholds its result block, a fit question for the organizers. The SFT numbers are single launches on H200 only. The side row levers are not bit identical to the base except the recompute and the AdamW launch (CPU tests; GPU equality of the recompute is not tested).

## 6. Reproduce

The declared command, the same on both trees, on one node of 8x B300, no environment variable (the pack lever defaults to `auto`):

```
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-offline-grpo-ep8 --point 6144x8
```

Config `scripts/benchmarks/reference/configs/gpt-oss-20b-offline-grpo-ep8.yaml`, seed and data_seed 42. The kit's own form, with the block of section 3: `compare.py run` on the row (3 repeats a side).

Side row, SFT (not the declared command), one node of 8x H200:

```
HALO_EP_PLACEMENT_WARMUP=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-sft-ep8 --point 8192x2
```

Side rows, CPU: the kit's own `compare.py run` on `gpt-oss-20b-tokenization-cpu16` and `gpt-oss-20b-data-processing-cpu16` (3 repeats a side, 16 pinned CPUs).

## 7. Platforms used

- Compute, not a partner track: Nebius preemptible VMs, 8x B300 (uk-south1) for the offline GRPO pair runs, the step arms retry (35.9 min, $7.10) and the kit run of the earlier head (35.2 min, $4.72); 8x H200 (eu-west1) for the SFT step pair (44.0 min, $4.65, 8 GPUs at $0.79 per GPU hour). The full spend of the entry is TODO.
- Modal: 8x H200 and 8x B300 apps for the SFT and offline GRPO lab pairs and one offline GRPO smoke, 16 core containers for the CPU row reads (hours: TODO).
- Hugging Face Jobs: 8x H200 for the SFT lever pairs (placement, quack, FLCE, AdamW; job ids in the reports, hours and cost: TODO).
- Baseten: Open models on Baseten Model APIs drove coding agents on 2026-12-03 and 12-04; no GPU work ran there.
- Lovable: the entry page.

## 8. Third-party materials

- FlashAttention-4 varlen attention (the base image's own kernel, unchanged): the packed forward calls it.
- Liger Kernel 0.8.4 (LinkedIn, BSD 2 Clause): the fused linear cross entropy of the SFT row's loss.
- DeepEP (DeepSeek, MIT): the expert parallel dispatch of the base image, unchanged.
- quack-kernels 0.6.4 (Dao-AILab, Apache-2.0): the varlen expert GEMMs of the SFT row, in the judged image.
- Model `unsloth/gpt-oss-20b-BF16` (revision cc89b3e7fd423253264883a80a4fa5abc619649f, the kit's own pin of `openai/gpt-oss-20b`); data `openbmb/UltraFeedback` (the row's pinned 2,048 groups, revision 40b43656).

Team lead: TODO
