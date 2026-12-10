# Not shipped, and why

Work that was costed or tried and is not in this head. The figures are estimates or decisions of the development, taken on earlier trees; no raw output of them is in this branch, and none of them enters a number of the submission.

- Fused q/k norm: 24.7 ms a step in an isolated kernel over 52 layers, 1.55 percent of an earlier tree's step (estimated), for 296 lines; cut.
- Seam prefetch (gathers the first forward waits on, issued after the rank deal): 21 lines, bit equal in a CPU test, never run on a GPU, estimated 20.8 ms; not shipped.
- Tail fold on the AdamW launch and q/k fold: estimated 3.6 ms and 8.6 ms for about 35 and 115 lines; cut before building.
- Start-up cuts: 0 s in 12 launch logs against 35.8 s projected; reverted.
- FP8 linears: the e4m3 rounding floor is 3.75 percent per projection, an estimated loss shift of 1.3 to 4.0 percent over 416 projections (CPU parity, calibrated on other tensors) against the kit's 1 percent step 1 band; closed.
- Weight sync: 233 lines, no GPU number, row dropped.
- Also not in this head: the deferred clip scale.
