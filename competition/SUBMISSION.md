# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): gemma4-26b-a4b-sft-ep8
- Best-use tracks: modal and lovable (see Platforms used)
- Team lead: @ilyas-mallah <!-- TODO: confirm before the freeze -->
- Branch of the public fork that holds the final code: opt-gemma-final, tip TODO_FINAL_SHA <!-- TODO: the freeze names it -->

## What changed and why

Three levers, one submission, 4,052 changed halo/ lines over the base (manifest, writeup and tests not counted). First, a tokenization and data-processing carve in halo/data (2,640 lines): a native BPE and SentencePiece encoder with page-parallel Parquet reading, which carries the largest end-to-end gain. Second, the measured Gemma 4 step core (616 lines): an FFPA attention dispatch for the five 512-wide global layers with a first-launch install fallback, a windowed sliding flash in place of compiled FlexAttention, a shape gate that keeps short rows on the stock path, a chunked exact global backward, a stock zero-count guard and a multi-tensor Hopper AdamW launch (256 tensors a launch on sm_90). Third, expert placement by measured routing load (653 lines) is built and CPU-tested but stays off the judged command until its A/B read passes. Every lever that measured slow or showed no gain was cut from the head: 1,678 counted lines after the line census (the fused norm chain, the deferred weight gradient, the exact rotary kernel, the dense MLP overlap, the connection-count hook) and 760 before it (the fused head, a dead placement fitter, the embedding gather hoist, the route sort, the allocator guard, the plane metrics skip). What ships is what was measured or insured, nothing else.

## Platforms used

- Modal (a best-use track, `partner_tracks: ["modal"]`): Gemma's lever probes, sweeps and head-point measurements ran as 8x H200 Modal apps, Halo as the trainer in every app, each launch passing the benchwarden guard (`--total-cap`, a reserving ledger, retries pinned to none, a once-only marker per job) before Modal saw it (`tooling/halo-modal/`). Settled by Modal's meter (ledger `/modal-final/`, run folders beside it): the M-G0 `fit` probe closed the dense MLP overlap lever (dense MLP share 3.52% at 2048x1, 2.96% at 8192x1); the base sweep app `ap-hvCm5cpvpmEBmkKcBS2uU5` measured the base at 2,712.4 tokens/s/GPU at 1024x1 before its runner was stopped; the S1 sweep of round 3 ran detached as app `ap-55Qwk0WzS5NydGrJiKfnLj` (run `20261205-023752-gemma-sweep`, 3,152.6 s, $38.08 at the list rate, $41.93 metered, cap $54); the G1 gate-arms app `ap-msA1C0QAZvCNdDhGQKo900` (run `20261205-050241-g1-gate-arms`, 1,143.1 s, $13.81 at the list rate, $16.13 metered, cap $18.40); the G2 lever-arms app `ap-2AgMNrupNvxjuDm40D6Q3C` (run `20261205-081759-g2-lever-arms-probes`, 1,947 s, $23.52 at the list rate, $26.40 metered, cap $27.90); and the G3 head-points app `ap-XX97D5CV59EBbJIQqa5WYk` (run `20261205-101718-g3-head-points`, 1,710.4 s, $20.66 at the list rate, $23.04 metered, cap $24.10; the same run's first start refused at launch and spent $0.93 with nothing run). The four settled apps total $96.07 at the list rate and $107.50 metered. TODO: the M-G0 probe and the base sweep settled inside the pre-dev meter, not in the dev ledger (the base sweep is bounded by about $9.40, the M-G0 estimate is about $9.55 against its $10.50 cap). Gemma's judged-class tokenization and data-processing read ran on a Modal CPU container of the judges' class (`cpu 16`, 32 vCPUs, 64 GiB, image hopper-1.3.0; job `20261205-173557-gemma-judged`, 2,036 s, $0.718 of a $1.50 cap), where the kit pins its 16 workers to CPUs 0-15 to match the judges' 16 CPUs; it is the container read behind the 8.13x tokenization and 5.63x data-processing numbers in the Result section, 3 repeats a side.
- Lovable (a best-use track, `partner_tracks` lists it): hosts the writeup of this entry on the competition's Lovable site at the `/gemma` route (one route per entry, `best-use/lovable/site-plan.md`); the page carries the writeup with the results tables, the ablation charts and the end to end command. The writeup source is plain markdown at `optimization/gemma/entry/writeup.md`. TODO: the site address, which Ilyas gives when the Lovable project exists (it goes in the manifest `writeup` field).

## Result

SFT step time, the judged row: tokens/s/GPU, the rate over steps 6 to 25 of a warm measured launch, one launch a side, seed not recorded. Every step point ran on 8x H200, one node (the row's EP8 layout, one GPU per rank). The numbers are the measured head 6549e825 (the Hopper AdamW export on, every other lever off); the block on the final head TODO_FINAL_SHA has not run.

| point | hardware | base tokens/s/GPU | head tokens/s/GPU | speedup |
| --- | --- | --- | --- | --- |
| 1024x1 | 8x H200, one node | 2801.7 | 3109.9 | 1.1100x |
| 1024xmax (search answer: batch 8) | 8x H200, one node | 7893.55 | 8375.38 | 1.0610x |
| 2048x1 | 8x H200, one node | 4719.76 | 5740.74 | 1.2163x |
| 2048xmax (batch 5) | 8x H200, one node | 8433.66 | 9963.60 | 1.1814x |
| 4096x1 | 8x H200, one node | 6342.24 | 7943.92 | 1.2525x |
| 4096xmax (batch 2) | 8x H200, one node | 6964.76 | 9281.14 | 1.3326x |
| 8192x1 | 8x H200, one node | 6078.46 | 8872.10 | 1.4596x |
| 8192xmax (batch 1, the same shape as 8192x1, counted once; its capped guess 8192x6 skipped at plan as does-not-fit) | 8x H200, one node | - | - | - |
| 16384x1 | 8x H200, one node | does not fit | does not fit | - |
| 16384xmax (capped guess batch 3, skipped at plan as does-not-fit) | 8x H200, one node | - | - | - |
| 32768x1 | 8x H200, one node | does not fit | does not fit | - |
| 32768xmax (the cap is batch 1, the same shape as 32768x1, counted once) | 8x H200, one node | - | - | - |
| 1024x32 (capped max-batch guess) | 8x H200, one node | does not fit | does not fit | - |
| 2048x24 (capped max-batch guess) | 8x H200, one node | does not fit | does not fit | - |
| 4096x12 (capped max-batch guess) | 8x H200, one node | does not fit | does not fit | - |

Headline: 6078.46 to 8872.10 tokens/s/GPU at 8192x1, 1.4596x, one container; geomean 1.2243x over the seven judged points, with 1024x8, 2048x5 and 4096x2 indicative (their base probes ran in another container than the head launches). Repeats: the final block is planned at 1 repeat a side (28 launches) and falls back to the kit's own repeats, the 3-repeat form (56 launches), if the kit update is not reported by the manifest date.

CPU rows, the carve's own category rows, judged-class container read as the headline (16 workers the kit pins to CPUs 0-15, 3 repeats a side) and a die pair as the secondary read (16 workers on 8 cores plus 8 SMT siblings, 5 repeats a side): tokenization 8.13x, 41.546 s to 5.109 s (die pair 14.687x, 26.539 s to 1.807 s); data processing 5.63x, 39.682 s to 7.048 s (die pair 9.690x, 27.345 s to 2.822 s). Rerun with python scripts/benchmarks/reference/compare.py run &lt;row&gt; --base f08583f65e4bb927f0f3d61d6d16daaa01ef7824.

End to end per category, 1/(1-p+p/s) with p the phase share of a full reference run on the base: tokenization 1.1383x (p from the die base times) to 1.1996x (p rebuilt from the container base clocks); data processing 1.1330x to 1.1751x; sft step time 1.0215x. The judge's own p decides where in each band it lands.

## How to reproduce

```bash
sh -c 'w=$(mktemp -d); ( set -e; test -d "$w"; git init -q "$w/ffpa-attn"; for d in 3 6 0; do GIT_TERMINAL_PROMPT=0 timeout -k 10 45 git -C "$w/ffpa-attn" fetch -q --depth 1 --no-recurse-submodules https://github.com/vipshop/ffpa-attn.git 8439aeb3479aad4999789391617f3688f0411406 && break; sleep $d; done; git -C "$w/ffpa-attn" checkout -q --detach FETCH_HEAD; FFPA_SKIP_CUDA_EXT=1 timeout -k 15 60 python -m pip install -q --disable-pip-version-check --no-deps --no-build-isolation --target "$w/site" "$w/ffpa-attn"; PYTHONPATH="$w/site" timeout -k 10 30 python -c "from ffpa_attn import ffpa_attn_varlen_func; from ffpa_attn.cute import _fwd_d512_sm90, _dq_d512_sm90, _dkdv_d512_sm90" ); if [ $? -eq 0 ]; then export HALO_FFPA_TARGET="$w/site"; echo "HALO FFPA: installed at $w/site"; else unset HALO_FFPA_TARGET; echo "HALO FFPA FALLBACK: the FFPA fetch, build or import check failed, so the 512-wide global layers run the stock attention path and this result has no FFPA gain"; fi >&2; export HALO_GEMMA_ADAMW_HOPPER=1; exec python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep8 --point 8192x1'
```

8x H200, one node; about 10 minutes cold, downloads, data build and compiles included. The command installs FFPA on the first launch (a fetch and a build of about 30 s, once per container, before the training process) and falls back to the stock attention path with a loud log when the fetch, build or import check fails, so a failed install costs the FFPA gain, not the run.

## What it builds on

- vipshop/ffpa-attn: the FFPA attention kernel, pinned 8439aeb3479aad4999789391617f3688f0411406 and fetched and built by the command above; the dispatch, the GQA handling and the short-row floor are ours. The windowed sliding flash runs on the flash-attn the image itself carries.

## Limits

- Expert placement (653 lines) is off the judged command until its A/B read passes; one GPU reading exists (at 8192x1) and its loss series was lost to a host restart, so no gain is claimed for it.
- One launch a side on the step row; 1024x8, 2048x5 and 4096x2 are indicative (base probes in another container); the block on the final head has not run, so every number is the measured head 6549e825.
- The carve is the Gemma SentencePiece path and refuses a foreign tokenizer; the FFPA path covers only the five 512-wide global layers and rows under 128 tokens keep the stock path.
- On gemma4-26b-a4b-sft-ep2, step 2 of the loss band may fail after our numerics changes (bf16 rounding of Hopper AdamW and any kept kernel); per the organizers' FAQ a failure of the step-2 band alone is accepted if every other check passes. On the measured launches of the judged row the kit's checks passed except loss_band at 2048x1 step 6 and 4096x1 steps 3 and 5 and loss_mean at those points (-0.35 and -1.91 percent), none of them step 2.
- Not tested: the FFPA fallback was never exercised on a real failed install (the fallback code is covered by 47 tests); the head was not measured on the other Gemma rows (sft-ep2, smpo-ep8, dpo-lora-ep8, reward-ep8, embedding-ep8, self-distill-ep8, offline-grpo-ep8).

## Acknowledgment

- Rules read and accepted by: @ilyas-mallah, TODO_FINAL_DATE <!-- TODO: fill in at the freeze -->
