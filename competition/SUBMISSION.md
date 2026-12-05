# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): nemotron-3.5-lightning-sft-ep8
- Best-use tracks: none
- Team lead: TODO: @github-handle
- Branch of the public fork that holds the final code: TODO: branch name

## What changed and why

The step of Nemotron 3.5 Lightning (23 Mamba-2, 23 MoE and 6 attention layers, EP8 on one node) is spent in the Mamba-2 chunk scan, the MoE route and expert chain, and the recompute of a fully checkpointed backward. The Mamba-2 scan, mixer, conv and epilogue run as Triton kernels for the SSD algorithm (`halo/kernels/mamba2_*.py`). The MoE route, gate weights, expert activation and permute are shortened and fused (`gateless_expert_ffn.py`, `relu_squared.py`, `moe_permute.py`, `moe_route_sort.py`, `nemotron_gate_weights.py`). Activation checkpointing is planned from a probe of the running step: the layers whose predicted peak fits in memory keep their activations and the rest recompute (`halo/callbacks/gradient_checkpointing_plan.py`). Smaller changes cut host launches: a multi-tensor AdamW launch on Hopper, a fused loss head chunked near 1,024 rows on short batches, fewer per-step walks over the module tree, and an allocator default that turns on expandable segments. The loss, data order and batch digests stay those of the base: the kit's seven checks passed on every repeat.

TODO: the final branch also carries the bundle rows still to merge (compiled tokenizer encoder with the Tekken grammar, data-processing path, unpadded offline GRPO step, startup levers). Describe each in one sentence once its code is in the head, and name only the main row above.

## Result

<!-- TODO before the final push: this is the block f0, run on tree 72c69c0a (head 1cd47b8a). The block f1 of the final head replaces it, here and in submission.yaml. Delete this comment then. -->

Tokens per second per GPU, geometric mean over the 11 points of the reference row: 6,647.0 on the base db5cca3f2f529557a50dc9c76d116469dfbbdb32, 12,928.5 on this branch, a gain of 1.945 (+94.5%). 8x H200, seed 42, 3 interleaved repeats a side after one discarded warm-up launch, 25 steps a launch. Every kit check passed on every repeat. Peak memory is higher than the base at the larger shapes (see Limits).

| Point | Base tokens/s/GPU | This branch tokens/s/GPU |
|---|---:|---:|
| seq 1k, batch 1 | 2,706.5 | 5,544.4 |
| seq 1k, largest batch that fits (32) | 8,155.4 | 15,809.9 |
| seq 2k, batch 1 | 4,897.1 | 9,326.1 |
| seq 2k, largest batch that fits (20) | 8,194.4 | 15,457.1 |
| seq 4k, batch 1 | 6,424.1 | 12,805.8 |
| seq 4k, largest batch that fits (11) | 8,136.0 | 15,214.0 |
| seq 8k, batch 1 | 7,263.2 | 14,917.6 |
| seq 8k, largest batch that fits (6) | 7,959.3 | 14,853.8 |
| seq 16k, batch 1 | 7,474.0 | 15,706.6 |
| seq 16k, largest batch that fits (3) | 7,682.7 | 14,361.1 |
| seq 32k, batch 1 | 7,282.0 | 13,707.1 |
| seq 32k, largest batch that fits (1) | 7,282.0 | 13,707.1 |

The last two points are the same shape (32k tokens, batch 1 is the largest batch that fits).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-sft-ep8 --point 8192x1
```

It needs 8 GPUs on one node, measured on H200. Minutes: TODO: not timed cold yet. Read the second launch: the first launch in a fresh container compiles kernels inside its measured steps. The command exports no scratch directory and changes no config.

## What it builds on

- Hugging Face Transformers 5.24.1, `modeling_nemotron_h.py` (Apache 2.0): `halo/kernels/mamba2_einsum.py` moves the base's grouped chunk scan, which adapts it. It is the CPU path, test oracle and fallback.
- Liger Kernel 0.8.4: the head loss adapts `fused_linear_cross_entropy_backward` without its host synchronizing guard.
- The SSD algorithm (Dao and Gu, arXiv 2405.21060) was implemented from the paper. `mamba-ssm` and Megatron-Core were read as references and no code was taken. Halo's kit, DeepEP and FlashAttention are used as shipped.
- Coding agents: Claude Code and Mistral Vibe (see `agents` in `submission.yaml`).

## Limits

- The reference row is measured on H200 only. No H100, B200 or B300 run of it exists, and no fallback is built for B200 or H100.
- Peak allocated memory is higher than the base at the larger shapes: 101.5 GiB against 72.0 at 32k tokens, batch 1, and 96.8 against 71.9 at 1k tokens, batch 32.
- The kit trains 25 steps, so loss and loss band are checked over 25 steps only.
- A cold first launch reads about 5 percent low at the shortest point, because kernels compile inside its measured steps.
- `run.command` is one measure line at one point (8192x1), so the rerun verifies one point of eleven; the block reports all of them.
- No other model's row has been measured on this branch. TODO: the shared levers on other rows, once measured.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @ilyas-mallah, 2026-12-01
