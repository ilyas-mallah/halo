# Tip confirmation, head only (a separate read, not the headline)

The nine point pair of `step-pair-graph-head.md` measured commit `d6477defc`. The submitted tip differs from it by one gate commit (`0622c008a`: the certified entry only for the relative flex attention, one condition in `halo/models/families/inkling2_backbone.py` and its test) and by files under `competition/`. This read runs the code of the tip, head only (no base side), at the two points the graph serves.

Setup: a second rented cloud instance, one NVIDIA H200 (driver 580.196.07), host CPU Intel Xeon Platinum 8468 (the model of the pair's node), image `halo:hopper-1.3.0`, 2026-12-13; the tree is `git archive` of `0622c008a`; the kit's `compare.py measure` per point, 25 steps, one launch each, the graph on by default. `arms-tip.jsonl` holds the launch records; the harness field `setup_error` (a `git rev-parse` of the archive, which has no history) is a check of the harness, not of the launch.

| Point | Tip rate tokens/s/GPU | Measured launches of `d6477defc` (first, second) | Gap to the first | Graph | Unchecked calls of 48 | Peak reserved GiB (tip / measured) | Loss series |
| --- | ---: | ---: | ---: | --- | ---: | --- | --- |
| 1024x1 | 4,473.80 | 4,441.74, 4,452.05 | +0.72% | captured, 6.1 s, reserved 50.33 to 79.43 GiB | 48 | 79.43 / 79.41 | bit equal to both measured launches (25 of 25 steps) |
| 2048x1 | 5,669.23 | 5,615.69, 5,630.21 | +0.95% | captured, 6.4 s, reserved 50.31 to 108.21 GiB | 48 | 108.21 / 108.23 | bit equal to both measured launches (25 of 25 steps) |

The tip rates sit +0.5 to +1.0 percent above the measured launches, inside the 2 to 3 percent single launch scatter. SINGLE LAUNCH, one launch each, head only; the rates are not a ratio over a base.
Instance time 38.5 minutes from the create command to the confirmed delete, $4.16 at $6.48 an hour.
