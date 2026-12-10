# Kit preview of the tip, 1 repeat a side (2026-12-10)

Run `nemotron-smpo-final-run-nebius-20261210-195126`: a preemptible cloud node of 8x H200, status DONE, settled 39.9 min, $12.32. The kit's preview run (`competition/relaxed_repeats.py preview run`) of the row `nemotron-3.5-lightning-smpo-ep8`, point 4096x4, 100 steps, seed 42, one discarded warm-up launch and one measured launch a side, no environment set on the head. Base `12fac07e14228bdd873c2dd06283f4f0325bb36f`, head `6c7c825178ec0e432cc2989566e1d689d8694abe` (the code of this branch's tip; later commits change `competition/` only). `result.json`: `kit_modified: false`, `head.modified: false`, versions torch 2.11.0+cu130, CUDA 13.0, Transformers 5.24.1. Raw files in this directory: `result.json`, `report.txt` (the kit's table), `status.json`, `machine.json`.

| | base | head |
|---|--:|--:|
| tokens/s/GPU, measured launch | 1,468.6 | 10,331.9 |
| tokens/s/GPU, warm-up launch | 1,468.2 | 10,341.8 |
| peak allocated, GiB | 75.9 | 62.5 |
| peak reserved, GiB | 130.2 | 66.4 |
| median step, s (slowest) | 2.379 (3.725, step 60) | 0.340 (0.847, step 3) |
| step 1 loss | 2.184304 | 2.186226 |

Raw ratio 7.035. Kit checks on the measured launch: finite_loss ok, batch_digests ok, order ok, data ok, signals ok. Batch digests head equal base: true (the recorder digests the sampler's rows before rank balance's regroup). Mean log-probs: chosen -0.95233 head, mean gap -4.28e-04; rejected -0.79965, gap -3.12e-04. The kit prints "PREVIEW at 1 repeat per side, never a judged result": one launch a side has no spread, so no noise margin and no verdict, `loss_mean` is not computed, and a loss or signal band is its floor alone. The manifest's `result:` block is generated from `result.json` by the kit's own rounding rules.
