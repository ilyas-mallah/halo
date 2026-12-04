# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: none
- Team lead: <!-- TODO the participant's GitHub handle -->
- Branch of the public fork that holds the final code: <!-- TODO the branch the final commit is pushed to -->

## What changed and why

The judged row trains Inkling-2-Mini with LoRA r16 on the text tower's attention linears, on one H200, with
reentrant gradient checkpointing on every decoder block. The release is a looped MoE: 24 layers of which layers 6
to 17 run three times a pass. Its text tower adds a learned query over the six finished attention residual blocks
and the partial one at every sublayer, and the looped layers read the previous pass's block states with four
queries at the message step. Upstream runs each of those reads as an eager chain, a cat with an fp32 cast of every
block state, an unweighted norm, two matmuls and a softmax over the blocks, and it saves the whole fp32 stack for
the backward. This branch replaces that chain on CUDA with one Triton launch per read and its own analytic
backward, in `halo/kernels/block_residual.py` and called from `halo/models/families/inkling2.py`. The patched
forward hands the kernel the query as fp32 `[queries, hidden]`, the shape its tiles read, so a one-query read and
the four-query message read both reach it instead of falling back to eager, and the message reads of a pass share
one contiguous copy of the sliced previous pass states. A read the tiles do not hold keeps the eager chain and
warns once with its reason. The same patch turns the sink rescale and the copy to the token major layout into one
fused kernel pair with our own backward (`halo/kernels/sink_rescale.py`), and it carries the entry's earlier fused
paths: L2 clip, the gated output and residual add casts, the softcapped SwiGLU on the fused expert GLU, the gate
lerp, RMS norm, and the fused head cross entropy. `HALO_UNFUSED_KERNELS` turns any one of those paths off by name,
back to the eager chain, for an A/B.

## Result

Not yet measured on this head, so `result` is empty in the manifest and no number is claimed here. The op is
measured: at the judged width, hidden 4608 over 8,192 tokens with three queries, forward and backward on one H200,
the residual kernel runs 1.10x the eager chain's time and peaks at 2.00 GiB against its 8.02 GiB, and at one query
it runs 1.13x. That memory margin is the three-query case; at one query the probe prints 7.73 GiB on both sides, a
margin under 5 MB, which one GPU step of the pair settles. The step level figures on this line belong to older
heads and are not this entry's: 1.2306x over 2048x1, 4096x1, 8192x1 and 16384x1 was measured on `a6e61a81`, thirteen
commits behind this head and before any residual read was fused, and 1.278x at 4096x1 belongs to `inkling2-final`.
The paired run that fills this section is the one recorded in the shared notes as `inkling-pair-result.md`, three
repeats a side plus one discarded warm-up a side, base `db5cca3f2` against head `51d3dfae` in one job.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

One H200, at most about 1.8 minutes for one execution of the slower side, which is an estimate and not a launch of
this command: the recorded base step at 4096x1 is 1.5366 s, so 25 steps is 38.4 s, and about 45 s of process start
is a stage plan split, for near 84 s a launch. The judged clock counts the 20 measured steps only, 30.7 s base and
27.3 s head. The one time 52.8 GB model download sits outside both.

## What it builds on

Nothing, so `builds_on` is empty. Another team's `opt-inkling` branch carries a fused softcapped SwiGLU and a
softcap aware fused loss in the same files; we read only their recorded mechanisms and no part of their diff or
fork is on this branch.

## Limits

This head has no GPU run, so it has no step number and this entry claims none. The 1.10x and the peaks are one op
at one shape on one H200 and not a step, and the kernel's arithmetic is held on CPU under Triton's interpreter
rather than on a device. GPU parity for the reads this branch made live, the one-query reads, the message read and
the sink rescale, has not been run and gates the pair. On this row LoRA freezes the block and message queries, so their
gradient kernels do not run, and the flavour that could lose a gradient, a bf16 query, is unreachable because the
patched forward passes fp32. The staged query gradient does sum one compensated chain's error a second time. Two
commits of the stack measure nothing here: the checkpoint stash flip is keyed on a model
type this row does not have, and the single launch only applies at 16 positions or fewer, while 4,096 positions
take 256 chunks. Held memory at max batch rests on a CPU model and not a trace, and in that model the base is
already out of memory at 16384x1 and 32768x1, so those judged points may be base side voids and the row may not be
judgeable in full. Measured on H200 at one GPU only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- TODO @github-handle, YYYY-MM-DD -->
