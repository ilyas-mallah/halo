# One launch each of the base and an earlier head, 2026-12-07

Raw records of three launches of the kit's `compare.py measure` at the row's single point on one 8x NVIDIA B300 SXM6 AC
node (torch 2.11.0+cu130, CUDA 13.0, transformers 5.24.1), `mistral-small-4-offline-grpo-ep8`, 6144x8, 100 steps, seed
and data of the row. A diagnostic: one launch each is not a kit pair (the kit judges a pair from 3 repeats a side) and no
result block was printed.

| File prefix | Tree | Launch |
| --- | --- | --- |
| `base-` | base `12fac07e1` | the row as the organizers ship it |
| `head-` | the earlier head, `halo_commit a77569315` (not a commit of this branch; its `halo/`, `scripts/` and `tests/` trees equal those of commit `21b73f1da` of this branch), all switches at their defaults, native RMSNorm on | the step path of this head |
| `head-liger-norm-` | the same head with `HALO_MISTRAL_NATIVE_RMSNORM=0` | Liger's norm kernel |

`*-measure.json` is the kit's own measure record (rate, peak memory, step 1 loss, data sha, batch digests, the hashes of
the 74 kit files, equal in the three); `*-recording.json` is the per-step record (step times, losses, gradient norms,
token counts). The three launches share the data sha (`41fa6a12...`) and the batch digests (`cf81a8c6...`).

`python3 -I summarize.py` recomputes the table below from the recordings only:

| Launch | samples/s/GPU | Step | Peak allocated | Step 1 loss | `loss_mean` (steps 2 to 100) | Gap to base | Floor 0.005 x abs(base mean) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 1.8391 | 4.350 s | 240.77 GiB | -0.115518 | -0.152480 | | 0.000762 |
| head | 14.6368 | 0.547 s | 206.20 GiB | -0.115095 | -0.152973 | -0.000493 (65 percent) | |
| head, Liger norm | 13.5131 | 0.592 s | 206.20 GiB | -0.115894 | -0.152495 | -0.000015 (2 percent) | |

Head over base 7.959x, Liger-norm head over base 7.348x, native over Liger norm 1.083x (ratios of the unrounded rates;
step is 8 rows divided by the rate). The kit's `loss_mean` check needs at least 3 launches a side, so these single
launches carry no kit verdict.
