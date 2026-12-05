# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): gpt-oss-20b-sft-ep8
- Best-use tracks: none
- Team lead: <!-- TODO the participant's GitHub handle -->
- Branch of the public fork that holds the final code: <!-- TODO the branch the final commit is pushed to -->

## What changed and why

The stock 8 GPU row splits gpt-oss-20b's 32 experts into contiguous blocks of four by expert id, so the busiest
experts can share a rank and every rank pays for its busiest block. With `HALO_EP_PLACEMENT_WARMUP` set, the
branch counts routed tokens per expert per layer over the first four steps, fits an equal size permutation of the
expert to slot map per layer, and moves the expert weights and optimizer rows once, with the router's expert ids
held stable behind the map. The fit is longest processing time first: each layer's experts are cut into eight
groups of four with the least busy busiest group, and the heaviest group goes to the rank that carries the least
load from the layers before it, so the activations every rank saves over the 24 layers are level. A memory gate
prices every point off one line in the tokens a rank trains, less a credit for the LPT table and for the
recompute, and refuses a point it prices over 95 percent of the card, which leaves the contiguous layout in place
rather than failing the launch. The expert activation recompute saves the GLU's two halves and not its output, and
the placement step turns it on only where the gate would otherwise refuse the point or hold under 5 GiB of room.
gpt-oss scores its loss inside Liger's own training forward, so only the rows that carry a label reach the rows by
vocabulary projection, and the spec makes the fused linear cross entropy the default, so the recipe file stays
byte identical to the base commit's own copy. On Hopper, AdamWBF16 steps up to 256 tensors a launch instead of one. The run line sets
the allocator option `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, which the compare driver passes to both sides
(it is a difference in how the run is launched, listed below).

## Every difference from the base

| Change | Bit identical to the base | Default and its off switch |
| --- | --- | --- |
| Expert placement fitted from warm-up steps, moved once | No, sums run in another slot order | off until `HALO_EP_PLACEMENT_WARMUP` names a window; the run line sets 4 |
| LPT fit with the load carried through the layers | No, as above | `HALO_EP_PLACEMENT_FIT=lpt`, `greedy` is the earlier fit |
| Memory gate priced with the LPT and recompute credits (0.51 and 0.405 GiB per 1,024 tokens a rank) | Decides the placement only | active with placement; `HALO_EP_PLACEMENT_GATE_CREDIT_GIB_PER_1K` adds a credit |
| Expert activation recompute | Bitwise equal on CPU tests; GPU equality not tested (two GPU launches of one tree differ in the 4th digit of the printed loss) | `HALO_EP_RECOMPUTE_EXPERT_ACT=auto`, `0` never, `1` always; margin `HALO_EP_RECOMPUTE_AUTO_MARGIN_GIB` |
| Fused linear cross entropy as the gpt-oss default | No, the loss values move | on, `liger_kernel_config` keys win |
| Supervised rows gathered before the fused head | No, checked in fp64 on CPU only | on with the fused head, `HALO_LOSS_ROWS_GATHER=0` |
| Many tensor AdamWBF16 launch on Hopper | Yes on CPU in the image and on 2 of 2 equal cases on one H200 | on at sm_90, `HALO_ADAMW_BF16_HOPPER_MULTI_TENSOR=0` |
| Expert layout selector (EP1 where it fits) | Not used by default | off, `HALO_EP_LAYOUT=ep8` |
| Expert bias fold into the GLU and unpermute | Yes, GPU parity test passed 6 of 6 on one H200 (job ``) | off, `HALO_EP_FOLD_EXPERT_BIAS` |
| Quack varlen GEMM hybrid for the expert FFN, with its own recompute rule | No, the GEMMs round differently | off, `HALO_EP_QUACK_GEMM=off`, `HALO_EP_QUACK_RECOMPUTE=1`; not used (it fell back to the stock kernels on the Modal image) |
| Gate credit reads whether the recompute is effective on the rank, loud log reasons of the rows gather | Decides the placement only, log only | with placement and with the fused head |
| Allocator option `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` in the run line | Same math, memory layout only | set by the run line for both sides, `unset` to remove |
| ZeRO-2 shard group size, slot table cache, empty receive guards, checkpoint save in canonical order when placed | Yes at the defaults | off or inert in the row |
| Compiled raw text encoder carved to o200k, in process packer (with the worker wait fix), one pass artifact write | Same token ids, not reached by the SFT row | `HALO_NATIVE_BPE_LIBRARY`, `HALO_SCRATCH` |
| CPU fit check and CPU parity scripts of the rows gather | n/a | not run by the row |

## Result

Not yet measured, so `result` is empty in the manifest. Single launch diagnostics at 8192x2 on Modal 8x H200
(lab commit `1396a5cb`, tokens/s/GPU): base 11,275, head with the greedy fit 12,910, LPT 13,383, LPT with the
recompute 13,300; at 4096x5 the base ran out of memory and LPT with the recompute ran 13,903. These are one
launch each, not a result.

## How to reproduce

```bash
HALO_EP_PLACEMENT_WARMUP=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-sft-ep8 --point 8192x2
```

One node of 8 H200 GPUs, about 2.3 minutes for one execution of the slower side. The window is set because the code
reads 0 when it is unset; every other lever is on by default. The allocator option reaches both sides, because the
compare driver passes its own environment to every launch. At 4096x5 on Modal 8x H200, one launch each, LPT with the
recompute read 14,003.47 tokens/s/GPU and 117.7 GiB reserved without it and 14,008.96 and 102.2 GiB with it; no base
launch under it has been measured.

## What it builds on

Liger Kernel 0.8.4 (LinkedIn, BSD 2 Clause) for the fused linear cross entropy, and DeepEP (DeepSeek, MIT) for the
expert parallel exchange of the base image. The quack kernels are present in the code, off by default and not used
(quack-kernels is Apache-2.0 if they are ever turned on).

## Limits

The row cannot produce a judged block while the base side does not fit 4096x5, and 32768x1 fits on neither side.
Placement is calibrated on this row and this model, so a second model or a different card needs its own numbers.
The credits come from one launch at 8192x2. The recompute costs one more GLU pass a layer, 0.62 percent of a step at
8192x2 on one launch each. The bias fold has no step rate on a device. The allocator option was measured with the head
only, never with the base side. Measured on H200 at 8 GPUs only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- TODO @github-handle, YYYY-MM-DD -->
