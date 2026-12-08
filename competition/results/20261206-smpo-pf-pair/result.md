# SMPO padding-free, base against head, cloud 8x H200, 2026-12-06

Run `nemotron-smpo-pf-pair-20261206-130131` (a cloud node, preemptible), status DONE, verdict PASS (5 ok, 0 failed), row `nemotron-3.5-lightning-smpo-ep8` at 4096x4, 100 steps, base db5cca3f2 against `nemo-h6-smpo-pf` 416166b4f (nemo-h6 plus the padding_free default, 49 net lines). One launch per cell; the kit's judge (3 repeats a side) has not run. Order: base, head (both discarded warm-ups), base control, head, head padded.

| Launch | Arm | tokens/s/GPU | Launch wall s | ttfs s | Steps sum s | Steady step s | Peak reserved GiB | Step 1 loss | Mean logps chosen / rejected |
|---|---|--:|--:|--:|--:|--:|--:|--:|---|
| 00 | base (first on node) | 1,466.0 | 340.7 | 73.0 | | | 130.67 | 2.18430 | -0.95273 / -0.79980 |
| 01 | head padding-free (discarded, first head launch) | 6,033.7 | 138.3 | 66.8 | | | 49.39 | 2.18611 | -0.95229 / -0.79956 |
| 02 | base control | 1,466.1 | 314.8 | 58.7 | 249.5 | 2.379 | 130.82 | 2.18430 | -0.95262 / -0.79979 |
| 03 | head padding-free | 7,257.0 | 107.5 | 46.4 | 54.1 | 0.483 | 49.39 | 2.18611 | -0.95254 / -0.79952 |
| 04 | head padded (`HALO_SMPO_PADDING_FREE=0`) | 2,600.2 | 204.0 | 50.8 | 148.0 | 1.323 | 90.24 | 2.18662 | -0.95294 / -0.79985 |

Data phase (driver): base 40 s, head 33 s. Batch digests identical in all five (`de0d5163...`). The trainer logged `padding_free unset, on (flash_attention_3)` at launch 01 and, by the rate, at 03; launch 04 ran padded by the switch.

Ratios against the control 02, one launch each (D):
| Clock | Padding-free head (03) | Padded head (04) | Padding-free over padded |
|---|--:|--:|--:|
| Kit window (steps 6 to 100) | **4.950x** | 1.774x | 2.79x |
| All 100 steps | 4.61x | 1.69x | |
| Data + steps | 3.32x | | |
| Launch wall | 2.93x | 1.54x | 1.90x |
| Data + launch (the e2e command) | **2.53x** | 1.50x | |
The discarded first head launch (01) reads 4.116x window and 2.46x wall: the first launch on a node compiles inside its steps.

Split: the head's model levers alone (scan, gated norm, MoE chain, loss head, the plan-free path; the padded arm) give 1.77x; unpadding adds 2.79x on top; together 4.95x. Memory: 130.8 GiB base, 90.2 padded head, 49.4 padding-free head (the base fits the H200 by 0.2 GiB under the 131 gate). Loss: step 1 differs by 0.08 percent (padding-free) and 0.10 percent (padded) against the control; the driver compare's max relative per-step loss gap is 5.5 percent (03) and 3.3 percent (04); the row's checks are `batch_digests` and the two signals (means over 100 steps equal to 0.0001 and 0.0003): the kit's judge decides on 3 repeats.
