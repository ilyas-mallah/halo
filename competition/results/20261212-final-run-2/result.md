# Second kit preview of the tip, 1 repeat a side (2026-12-12)

The second preview run, 2026-12-12: a cloud node of 8x H200 (a different provider and host from the first preview), status ok, 0.669 node hours, $27.95. The kit's preview run (`competition/relaxed_repeats.py preview run`) of the row `nemotron-3.5-lightning-smpo-ep8`, point 4096x4, 100 steps, seed 42, one discarded warm-up launch and one measured launch a side, no environment set on the head. Base `12fac07e14228bdd873c2dd06283f4f0325bb36f`, head `6c7c825178ec0e432cc2989566e1d689d8694abe` (the same code as the first preview). `result.json`: `kit_modified: false`, `head.modified: false`, kit wall 989.9 s. Raw files in this directory: `result.json`, `report.txt` (the kit's table), `status.json`, `machine.json`.

| | base | head |
|---|--:|--:|
| tokens/s/GPU, measured launch | 1,464.7 | 9,378.9 |
| tokens/s/GPU, warm-up launch | 1,463.6 | 9,550.1 |
| peak allocated, GiB | 75.4 | 62.5 |
| peak reserved, GiB | 130.9 | 66.4 |
| median step, s (slowest) | 2.391 (3.717, step 60) | 0.376 (1.085, step 3) |
| step 1 loss | 2.184304 | 2.186226 |

Raw ratio 6.403. Kit checks on the measured launch: finite_loss ok, batch_digests ok, order ok, data ok, signals ok; batch digests head equal base. The kit prints "PREVIEW at 1 repeat per side, never a judged result": one launch a side has no spread, no noise margin and no verdict. Against the first preview (1,468.6 to 10,331.9 = 7.035x) the base reads within 0.3% and the head 9.2% lower (9,378.9 / 10,331.9); the cause is not isolated.
