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
- Branch of the public fork that holds the final code: opt-meta-gr1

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

<!-- Filled from `compare.py report` of the kit run on 8x H200. -->

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-offline-grpo-fsdp2 --point 4096x8
```

8 GPUs, measured on H200. Run it in a checkout of `base_commit` and in this branch, each with its own `--root`.

## What it builds on

Nothing published by another participant. Halo's own packed scorer and the image's FlashAttention 3 varlen kernel
are reused as they are.

## Limits

- Blackwell loads FA4, whose rows already forward one by one, so the gate refuses there and the step runs padded.
- Batch 1 has no pads to drop, and the gate refuses it.
- The chunked scorer replaces the full logits head where the unpadded step takes the run, which costs a little on its
  own; an unpadded path on the full logits head is not built.
