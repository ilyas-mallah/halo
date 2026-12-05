# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): async-rl
- Reference row (optimization tracks): muse-glimmer-30b-offline-grpo-fsdp2
- Best-use tracks: none
- Team lead: @ilyas-mallah
- Branch of the public fork that holds the final code: opt-meta-final-gr1

## What changed and why

The offline GRPO step padded every completion of a batch to the longest one, so the pads of every row ran through
every transformer block. The unpadded step packs the batch's real tokens into one row with cumulative sequence lengths
and scores it through Halo's existing packed scorer inside the chunked log prob path
(`halo/trainers/grpo/offline/unpadded_rows.py`, `halo/trainers/grpo/logprob_scoring.py`). The loss, its masks and its
reduction stay those of the padded step, and the batch digests are equal on both sides. A gate refuses the step at
batch 1, under pipeline parallelism, on sdpa and on FA4, whose rows already forward one by one. Two defaults let a run
take it: the chunked scorer is on when the unpadded step takes the run, and off Blackwell the offline script loads the
flash varlen kernel in place of sdpa (`scripts/training/grpo/offline.py`).

## Result

1.53 samples/s/GPU without the change and 3.05 with it, 1.999x, on 8x H200, Muse Glimmer 30B at the reference
row's one point (completions up to 4,096 tokens, batch 8, 100 steps), seed 42, 2 interleaved repeats a side after one
warm-up each, as the row allows. Every repeat passes the kit's checks: finite loss, equal batch digests, step 1 loss
and loss mean. Peak allocated memory drops from 94.8 to 88.8 GiB. A whole launch is 1.688x faster, 635.5 s to
376.5 s, and the seconds from launch to the measured window are 125.2 and 116.0.

- seq 4k, batch 8: 1.53 to 3.05 samples/s/GPU

The same levers on the Qwen 4B offline GRPO row (`qwen3-4b-offline-grpo-1gpu`, 1x H200, three interleaved repeats a
side after one warm-up) read a tie at batch 1 and 1.9618 at batch 8, geometric mean 1.3990 over its two points. An
extra row counts for modularity and creativity, not for the gain above.

- 6144x1: 4.5352 to 4.5249 samples/s/GPU, 0.9977
- 6144x8: 11.3857 to 22.3362 samples/s/GPU, 1.9618

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-offline-grpo-fsdp2 --point 4096x8
```

8 GPUs, measured on H200, 6.3 minutes a launch on this branch and 10.6 on the base. Run it in a checkout of `base_commit` and in this branch, each with its own `--root`. The second row is `python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu --point 6144x8` (or `--point 6144x1`) on 1 GPU of the same type.

## What it builds on

Nothing published by another participant. Halo's own packed scorer and the image's FlashAttention 3 varlen kernel
are reused as they are.

## Limits

- Every switch it adds: `HALO_UNPADDED_GRPO`, unset means on and `0` runs the padded step,
  `HALO_UNPADDED_MIN_SHARE`, default 0.10, the padded share below which the padded path stays, and
  `HALO_OFFLINE_GRPO_LIGER`, unset means on and `0` runs the Liger roles below eager, with `HALO_OFFLINE_GRPO_LIGER_NORMS`,
  `HALO_OFFLINE_GRPO_LIGER_SWIGLU` and `HALO_OFFLINE_GRPO_LIGER_ROPE` switching one role off each.
- A third default moves with no key set, for a run that takes the unpadded step on Hopper whose YAML leaves
  `use_liger_kernel` off: Muse Glimmer's four `1 + w` norms (Liger's RMSNorm), its SwiGLU (Halo's fused GLU kernel) and its
  rotary (Liger's) run as kernels, the loss stays eager, a warning at load names the roles, and the kernels are launched
  once at load so no step compiles one. They are not bit identical to the eager modules (the norm differs by the reduction
  order of its row mean, the GLU and possibly the rotary by one bf16 rounding point). The result above was measured
  without them.
- Two defaults move with no key set, only for a run that takes the unpadded step: the chunked scorer turns on, and a
  run whose YAML pins no attention backend asks the loader for the image's flash varlen kernel in place of the padded
  sdpa default, which is the default on every host but Blackwell, whose own default is the loader's pick already.
- The gate refuses batch 1, pipeline parallelism, an attention backend pinned to sdpa, FA4, a family whose attention
  reads a row's token positions, and anything Halo's packable check refuses.
- The step is not bit identical: step 1 loss is -0.127336 on the base and -0.127398 on the head, with batch digests
  equal on both sides.
- Blackwell loads FA4, whose rows already forward one by one, so the gate refuses there and the step runs padded.
- The chunked scorer replaces the full logits head where the unpadded step takes the run, which costs 3.8 percent on
  its own in the split measurement; an unpadded path on the full logits head is not built.
- On the Qwen row the 6144x1 point is a tie by construction, because a batch of one row is refused there.
