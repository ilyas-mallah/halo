# Submission

<!-- One page at most. Says in words what submission.yaml says in fields; no number the manifest does not hold,
except the side rows. The long form is the writeup page (Lovable); sections point into it. -->

## Track
- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: modal, lovable, baseten (see Platforms used)
- Team lead: @ilyas-mallah
- Branch of the public fork that holds the final code: `opt-inkling-final`
- Agents used: Claude Code (claude-sonnet-5-5 and claude-opus-5-5), Mistral Vibe (DeepSeek V4.1 Flash and GLM 5.3 Flash, hosted by Mistral), Codex (gpt-6.2-sol)

## What changed and why
The judged row trains Inkling-2-Mini with LoRA r16 on the text tower's attention linears, on one H200, with reentrant
gradient checkpointing. The release is a looped MoE, so a step runs 48 layer calls. Upstream runs the glue of every
layer as eager fp32 chains, FlexAttention once per row and a checkpoint plan that recomputes every call. Each fused kernel pair below has its own backward and a name in `HALO_UNFUSED_KERNELS` (for an A/B); the checkpoint plan, the micro-batch split and AdamW's multi tensor path have switches of their own (`gradient_checkpointing_plan`, `HALO_MICRO_BATCH_ROWS`, `HALO_ADAMW_BF16_MULTI_TENSOR`); the aligned loss head has none. Measured deltas per lever: writeup 2.1, 2.2.

- Fused Triton kernel pairs in `halo/kernels/`: RMS norm, L2 clips, softcapped SwiGLU, message gate mix, casts, sink
  rescale, short convolution (batch 1), the three query attention residual read; Liger fused head cross entropy. Short convolution fused against unfused: +5.4 percent at 4096x1 (M, 4 launches each, earlier head; `competition/results/lever-readings.md`). The
  one-query read has its own path (`HALO_INKLING2_ONE_QUERY_READ`).
- FlexAttention once per batch with 128 wide key tiles in the backward; keys beyond the 1,024 key bias window on
  FlashAttention 3 (Hopper), near keys on FlexAttention, merged exactly through their log sum exps and the sink
  (`halo/models/attention/inkling2_far_attention.py`).
- Row wise micro-batch split (rows of 4096 tokens or more; one row a micro-batch by default), AdamW's multi tensor path on Hopper (default on).
- Checkpoint plan by layer call, up to 90 percent of the card, 48 rungs, fewest saved bytes left unchecked first
  (`halo/models/gradient_checkpointing_plan.py`; `gradient_checkpointing_plan` defaults to `loops`, on for a looped decoder).
- Our additions, each measured against the plain form (writeup 2.3): SwiGLU written in place and strided gate views
  read in place (bit identical to the base, 28 of 28 tensors); the loss head padded to 200,064 columns; the slot tile
  sized to the call; the exact LoRA epilogue (−11.4 ms of 241.0 ms in a microbench, 0 differing elements); the cost
  ordered keep set (small). Microbench deltas are M, in a step E.
- Also in the diff, default on, with no step reading of their own: the four-query message read's pass-invariant norm computed once per loop pass (`halo/models/families/inkling2_message_read.py`, `HALO_INKLING2_SHARED_MESSAGE_READ=0` keeps the eager read); grouped matmul operands saved only where their gradient is wanted (`halo/kernels/grouped_mm.py`, `HALO_GROUPED_MM_MIN_SAVE=0` restores both); the checkpoint's generator stash turned off for Mini's text tower when nothing in it draws random numbers (`halo/models/gradient_checkpointing.py`). The code's own docstrings state the first two bit identical to the eager gradients; no GPU comparison is carried here.
- Backbone CUDA graph for the host bound rows (`halo/models/families/inkling2_graph.py`, `inkling2_backbone.py`): the backbone's
  forward and backward replay as one graph at rows of at most 2,048 tokens with all 48 layer calls unchecked (1024x1 and
  2048x1). The capture is kept only if one replay equals the eager backbone in every bit (hidden states and every trainable
  gradient, on a random loss, against an eager repeat); otherwise the eager backbone runs. `HALO_INKLING2_BACKBONE_GRAPH=0` turns it off.
  On and off on one node: 2,045.8 to 4,434.3 tokens/s at 1024x1 and 3,996.9 to 5,636.1 at 2048x1, losses identical over 25 steps (M, one launch each; `competition/results/step-pair-graph-head/dev/`).
- Data rows (declared side rows): the shared encoder and data core as 17 commits (`halo/data/`), prebuilt libraries
  committed, text bakes only (Limits, writeup 2.4). That core is the team's own shared work, carried once here (we
  claim the Inkling rows, the o200k class table and our data-row levers); the head calls FlashAttention 3, Liger
  Kernel and PEFT's LoRA layer as the Halo image provides them; the far key merge is the standard log sum exp merge. The first implementation of the far key split read +17.1 percent at 16384x1 and +7.6 percent at 8192x1 against the same earlier stack without it (M, n=1 a side; `competition/results/lever-readings.md`); the shipped file, a later rewrite, was not measured alone.

## Result
Main row under the reference run clock: the e2e gain is one full run of the kit's 100k
FineWeb-Edu sample, launch out, so at most the step ratio, **2.4669x SINGLE LAUNCH** (below). The one whole command read, on an earlier head, is an extra row below (1.847x, n=1).
`competition/results/step-pair-graph-head.md`: the geometric mean of nine ratios measured in one job on one node, one cold launch a side at each shape, base and head on the same node (a rented cloud H200,
Intel Xeon Platinum 8468 host CPU), over base `db5cca3f2`, judged with the kit's `judge_point` (loss_mean left out at one launch): every check one launch can feed passes at all nine
points, no OOM. The result block is this pair, not a kit result block (the kit needs three repeats a side). Head over base, one launch:

| 1024x1 | 2048x1 | 4096x1 | 8192x1 | 16384x1 | 1024x16 | 2048x8 | 4096x5 | 8192x2 | geomean |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3.9757x | 2.5762x | 2.3752x | 2.4381x | 2.3364x | 2.2649x | 2.0277x | 2.2697x | 2.3419x | 2.4669x |

Thinnest kit margins: `step1_loss` +0.581 percent at 1024x1 of ±1; `loss_band` +3.610 percent at 1024x1 step 4 of ±5; single launch loss mean gaps −0.0385% to +0.0508% (floor 0.5%, not judged at one launch).
Two points are host bound (1024x1 and 2048x1) and depend on the host CPU: the base reads 1,117.2 tokens/s/GPU at 1024x1 on this node and read 1,303.6 on the node of the earlier read below.
Measured head: commit `d6477defc`. The submitted tip differs from it by one gate commit (the certified entry takes only the forwards that run the relative flex attention, which the measured launches ran) and by files under `competition/`. A head-only confirmation of the tip (`competition/results/step-pair-graph-head/tip-confirmation.md`, a separate read, not the result): the graph captured at 1024x1 and 2048x1 with the loss series bit equal to the measured launches, rates +0.7 and +0.9 percent over the first measured launches (one launch each).
Separate read, earlier head of this stack (before the graph), another host (Hugging Face Jobs H200): 2.2324x SINGLE LAUNCH (`competition/results/step-pair-nine-points.md`).

## How to reproduce
```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

One H200. A launch took 127.4 s on the base and 97.2 s on the head at 4096x1 (cold first launch, n=1, `competition/results/step-pair-graph-head/arms.jsonl`); `run.minutes` carries that wall: 2.2
minutes for one launch, about 7.5 for two repeats a side (D), inside the 30 minute window. Submitted code: the tip of
the entry's branch; the pair ran on `d6477defc`, which the tip differs from by the gate commit named above.
This command measures one point, 4096x1 (2.3752x in the pair); the 2.4669x is the geometric mean over the nine points, each read with its own `--point`.

## Limits and open items
- Labels: M measured, D derived from measured values by arithmetic or a counting command, E estimate or code reading. An M or D figure that names no file under `competition/results/` is a reading of job output that this branch does not carry.

- n=1 per side, cold first launches, 25 steps, not a kit result block. One launch carries 2 to 3 percent noise at GPU bound
  points and more at the host bound ones: in the same job the second launches read 3.9963x at 1024x1 and 2.6013x at 2048x1 (nine point geomean 2.4709x, D).
  The earlier pair read 1.8446x and 2.0584x there on another host. Plan, keep set and fusion gains overlap and do not add (writeup 2.2).
- The graph engages at rows of at most 2,048 tokens with all 48 calls unchecked only (two of the nine points); its pool holds 14 GiB (1024 tokens) and 29 GiB (2048 tokens) beyond the eager peak.
- Not bit identical to the base: the far attention file, the aligned loss head, the slot tile and FlashAttention 3's
  atomic backward are ulp class (E, no GPU bit comparison of their own); the fused SwiGLU, gate kernels and the LoRA
  epilogue are bit identical on the GPU.
- Not shipped: B2 and fusion C (bit moving, unread on the GPU), the finer checkpoint cut (no gain). Short convolution is batch 1 only; no micro-batch split
  below 4096 tokens.
- Other GPUs, E, not measured: the far key split needs Hopper and falls back to FlexAttention with a logged reason; on
  SM100 the plan budget is larger. On SM120 (96 GB) the
  fix is in the submitted head; a smoke on one RTX PRO 6000 Blackwell (a Hugging Face job) ran 25 steps of the 1024x1
  launch (1,361.9 tokens/s, peak 64.93 GiB; M, one launch, output not carried here), no base side.
- Memory: the head peaks at most 121.46 GiB over the nine points of a 140.4 GiB card (the base 137.77 GiB; the 20 further shapes of the previous head peak at 123.21 GiB, 2048x4); over 94 GiB
  at 8 of 9 points (base 5 of 9), and the row text says an H200 capped at 94 GiB (open question to the organizers).
- Submitted head against the measured one: the tip adds the gate commit and `competition/` files to `d6477defc` (E for the step; M for the pair). The earlier head's carve touches
  `halo/data`, its tests and docs and the prebuilt libraries only (E for the step, M for the reads). Where the encoder runs, ids equal
  stock (digests 845dd38663fc and c7415b4f7c9a, 20,000 kit rows plus 38 handmade strings, 0 id mismatches). The
  libraries need glibc 2.34; the judge image has 2.39, else the CPU rows build in the launch (step row unaffected).
- Load and encode overlap on the two CPU rows, disclosed:
  the encoder's library build and table read start inside the timed path, in `load_tokenizer`
  (`halo/data/pipeline/native_bpe.py`, `build_ahead`), never at import; no id cache, no zygote (writeup 2.4). Also in
  `load_tokenizer`, on by default: the decode of a local Parquet input runs in a forked child beside the tokenizer parse
  (`halo/data/preprocessed/input_overlap.py`; HALO_NATIVE_PARQUET=0 turns the native decoder off), the cyclic collector is
  held off during the load and the heap frozen after it (HALO_TOK_GC_FREEZE=0 pauses without freezing), and a saved
  tokenizer config without an `added_tokens_decoder` gets an empty map, which skips the legacy re-read of `tokenizer.json`
  (ids unchanged, no switch).
- Open: no per lever split of the final pair; no container pass of the CPU rows on the submitted head. The manifest's result block is the step row's and carries no CPU row figure.

## Extra measured rows
Evidence the judges may rerun a sample of, none of it the manifest's result block; the encoder
and data lines are declared side rows of this entry. Per point rates and kit checks:
`competition/results/step-pair-graph-head.md`.

| Row | Reading (label, host) | Source |
| --- | --- | --- |
| Step pair of the earlier head of this stack (before the graph), a Hugging Face Jobs H200 node | 2.2324x (SINGLE LAUNCH) | `competition/results/step-pair-nine-points.md` |
| Step pairs of older heads: the head before the LoRA epilogue; an older head (nine point pairs on one H200) | 2.2051x raw (M, n=1); 1.9666x raw, 1.9741x kit rule (M) | the two jobs' judged output (not carried in this branch) |
| Custom whole command, 16384x1, 100 steps, the CPU-row head (an earlier head, before the shared encoder and data carve), one job on one H200 | 1.847x (M, n=1) | the job's printed output (not carried in this branch) |
| Tokenization and data processing, the CPU-row head over `db5cca3f2`, Modal 16 core container, 3 repeats a side, kit checks pass | 7.05x and 7.37x (M; margins 29.0% and 4.8%) | `competition/results/cpu-rows-timing.md` section 1 |
| Same rows on the submitted head, kit `run` through a thin driver script, 16 pinned cores of a dual socket server with SMT siblings, 3 repeats after 2 warm-ups, host load 15 to 46, a later kit base commit (the cached `db5cca3f2` tree failed its export check), PASS | 37.79x and 30.72x (M, loaded server, not the judges' node, in a host Python environment with tokenizers 0.23.3 and datasets 5.2.0 against the image's 0.23.1 and 5.0.1; the old head 19.06x and 28.75x; the carve 2.0x and 2.1x the old head's rate, no per row switch). The host moves the figure: a container pass and a pinned die read differently | `competition/results/cpu-rows-timing.md` section 2 |
| Memory: `--point 2048x10`; the 20 hidden shapes before the LoRA epilogue (not re-run on the measured head) | 104.23 GiB reserved of 140.40 GiB (M); all 20 complete 25 steps, worst 123.2 GiB at 1024x8 (M) | the jobs' own output (not carried in this branch) |

## Platforms used
- **Rented cloud GPU instances (H200, not a best-use track):** the nine point pair of the graph head, the graph's on and off arms and the second launches, one interactive instance of 2.31 h, one earlier attempt of 0.53 h and the tip confirmation of 0.64 h, $22.55 (D, at $6.48 an hour; `competition/results/step-pair-graph-head/`).
- **Hugging Face Jobs (H200):** the earlier step time measurements, OOM probes and ablations, costs in writeup
  section 7 (the earlier head's pair about $3.75, the previous pair about $4.08). One job on `rtx-pro-6000`
  (about $0.18, pinned `halo:hopper-1.3.0` image), ran the sm120 smoke named under Limits.
- **Modal:** the two CPU rows on a 16 core CPU container, the closest to the judges' CPUs
  ($0.359): 7.05x and 7.37x on the CPU-row head; no container pass was run on the submitted head.
- **Lovable:** hosts this writeup at https://optimizing-halo.lovable.app/opt-inkling, the charts and the end to end command (the custom command row above).
- **Baseten:** an Inkling builder on `bt2-deepseek-v4-pro` measured the L2 clip lever at 1.1246x at 4096x1 and the
- Baseten spend: about $300 for the whole team, shared by all seven entries; token counts were not tallied.
  head-ce build 1.115x at 4096x1 ($1.67; operator figures, no file carried here); the log does not split these builds between Baseten agents and Codex. Halo was the trainer; no sandbox, rollout or data generation.
- **Compute, not a best-use track: Nebius AI Cloud.** Three stages on 1x preemptible H200 nodes, 1.69 GPU hours, $1.40 (operator figures, no file carried here);
  two closed a lever, one measured nothing. GPU compute only, no Token Factory or inference API.

## Acknowledgment
<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @ilyas-mallah, 2026-12-14
- Agent trajectories (cleaned sessions of the team's coding agents, Apache-2.0): https://huggingface.co/datasets/ilyas-mallah/halo-agent-trajectories
