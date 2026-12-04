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
expert to slot map per layer by sending the busiest remaining expert to the least loaded rank, and moves the
expert weights and optimizer rows once, with the router's expert ids held stable behind the map. A memory gate
prices every point off one line in the tokens a rank trains, the row's measured growth of its peak plus the
allocator's share of the card, and refuses a point it prices over 95 percent of the card, which leaves the
contiguous layout in place rather than failing the launch. gpt-oss scores its loss inside Liger's own training forward, so the
supervised row gather is bound there: only the rows that carry a label reach the rows by vocabulary projection,
which shrinks that projection and its chunk. The gpt-oss spec also makes the fused linear cross entropy its
default, so the row reaches the fused head with no recipe key and the recipe file stays byte identical to the
base commit's own copy. Separately, `HALO_EP_FOLD_EXPERT_BIAS=1` adds the gate and up biases inside the packed GLU
and the down bias inside the weighted unpermute, bit for bit the eager sums, which removes three broadcast planes
and three adds from each layer call; it is off by default.

## Result

Not yet measured, so `result` is empty in the manifest and no number is claimed here. The one pair this row has
seen is `gptoss-ep8-placement-p1-20261204-004634`, head `ba79da640` against base `db5cca3f2` on 8x H200 with
three repeats a side, and the kit withheld the whole block on one failed check: at seq 4k, batch 5 the base fit in
1 repeat of 3 at 118.74 GiB allocated and the head fitted in 0 of 3. That is open as admin question 1. The
planned pair that fills this section is the `gptoss-ep8-placement-final` row on 2026-12-10, three repeats a side
plus one discarded warm-up a side, after a CPU fit check at every judged point.

## How to reproduce

```bash
HALO_EP_PLACEMENT_WARMUP=4 python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-sft-ep8 --point 8192x2
```

One node of 8 H200 GPUs, about 1.4 minutes for one execution of the slower side, which is an estimate from the
79 to 82 s of launch recorded at that shape.

## What it builds on

Nothing, so `builds_on` is empty. The tokenization code in the diff came with the entry's base and is not claimed
here.

## Limits

The row cannot produce a judged block today, because 4096x5 is a base side void and 32768x1 fits on neither side.
Placement is calibrated on this row and this model: one line in the tokens a rank trains, the row's measured growth
of its peak plus the allocator's 16 percent share of the card, so it admits a point it prices under 95 percent of
the card, about 16,500 tokens a rank on the H200, and a second model or a different card needs its own two numbers.
The four warm-up steps it counts cost launch time that was never
timed. The bias fold has no device number and its GPU parity test has not been run, so its bit for bit claim rests
on the CPU work. Measured on H200 at 8 GPUs only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- TODO @github-handle, YYYY-MM-DD -->
