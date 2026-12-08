# SMPO arms2 on HF (2026-12-07): plan3, prompt skip, W26 on the shipping head's branch

Job `` (HF Jobs h200x8, attempt 2 of `nemotron-smpo-arms2`; attempt 1 failed at launch 00 on a missing `arms` map, $1.33), COMPLETED, 5 of 5 launches ok, 770 s running, $8.67 estimate (usage page settles it). Tree `nemo-h6-smpo-arms2` 4c41990a6, point 4096x4, 100 steps, one launch per arm in this order (n = 1 each, control twice).

| Arm (env) | tokens/s/GPU (window) | vs control mean 6,839.8 | peak allocated / reserved GiB | step 1 loss |
|---|--:|--:|--:|--:|
| ctl-warmup (`HALO_SMPO_PROMPT_SKIP=0`, discarded) | 4,701.7 | - | 45.5 / 49.37 | 2.186 |
| ctl (`HALO_SMPO_PROMPT_SKIP=0`) | 6,835.7 | - | 45.51 / 49.39 | 2.186 |
| skip + W26 (`HALO_EP_DEFER_DP_PARAMS=1`) | 6,947.6 | +1.57% | 40.86 / 43.92 | 2.186 |
| skip + W26 + plan3 (`HALO_SMPO_CHECKPOINT_PLAN=1`) | 7,277.1 | **+6.39%** (+4.74% over skip + W26) | 50.4 / 53.6 | 2.186 |
| ctl-b (bracket) | 6,843.9 | - | 45.50 / 49.39 | 2.186 |

Control repeatability: ctl vs ctl-b 0.12%. Plan line (driver log): "Checkpointing plan at step 2: **16 of 52 layers kept** unchecked [1, 3, 5, 9, 12, 13, 15, 19, 27, 29, 31, 33, 43, 45, 47, 49], predicted peak 114.66 GiB allocated at 10849 tokens"; the exact-bound pricing (10,849 tokens) works where the worst-case bound kept 0. The measured peak allocated is 50.4 GiB against 114.66 predicted, so the plan's per-layer price is pessimistic and more layers fit (closed-loop headroom, E). The prompt skip + W26 arm here reads +1.57%; prompt skip and W26 stay inseparable (the control sets only `PROMPT_SKIP=0`, the other arms leave it default on, W26 is the added switch: the 1.57% is skip + W26 together). Not measured: batch digests and signals of the arms (the stage runs `measure` arms; they were equal in the kit block for the padding-free head, plan and W26 change the order of float sums only). n = 1 per arm: the +6.39% is one launch against two control launches.
