# Varlen set built once: the same tree with the change on and off

Date: 2026-12-07. Platform: Hugging Face Jobs, one node of 8x NVIDIA H200.

## What was run

- Row `muse-glimmer-30b-offline-grpo-fsdp2`, point `4096x8`, 100 steps, the kit's `compare.py measure` once per launch, the row unmodified. Base commit of the branch: `f08583f65e4bb927f0f3d61d6d16daaa01ef7824`.
- One tree, four launches, one switch: `HALO_PACKED_VARLEN_SET=0` (off, flash attention reads its maximum sequence length back to the host as before) against `=1` (on, the packed rows' varlen set built once per micro-batch, the change committed here as `65fd546f6`). Order: L0 off (warm-up, discarded), L1 off (control), L2 on, L3 off (control again, to read the drift of the platform).
- The tree is the head's code without the compiled data stack (`halo/data`): outside `halo/data` its `halo` and `scripts` files equal the head's. It was committed on a branch that was later rebuilt into this branch's history, so its own commit is not in this branch; the change in this branch is `65fd546f6`. To repeat the measurement on the head, run the row above twice with the switch at `0` and once at `1`.
- There is no base launch in this run. It measures one change against itself, not the entry against the base.

## Result

| Launch | Switch | Samples/s/GPU | Median step, steps 6 to 100 | Step 1 loss | Step 1 grad norm | Last step loss |
| --- | --- | --: | --: | --: | --: | --: |
| L0 warm-up | off | 5.4497 | 1.4638 s | -0.127375 | 1.4375 | -0.151226 |
| L1 control | off | 5.4578 | 1.4649 s | -0.127375 | 1.4375 | -0.138216 |
| L2 | on | 5.7472 | 1.3924 s | -0.127375 | 1.4375 | -0.164993 |
| L3 control | off | 5.4525 | 1.4680 s | -0.127375 | 1.4375 | -0.140294 |

- Control median step: 1.4664 s (the mean of L1 and L3). With the change on: 1.3924 s. Difference 74.0 ms, 5.05 percent of the control (74.0 / 1466.4). Step by step over steps 6 to 100 the paired median ratio of L2 to the control mean is 0.94953.
- Drift: L3 over L1, paired median step ratio 1.00077 (0.077 percent), so the two controls agree to under 0.1 percent and the 5.05 percent is far above the platform's drift in this job.
- On L1, L2 and L3: the batch digest, step 1 loss and step 1 gradient norm are bit equal, every loss is finite and the peak reserved memory is 133.09 GiB on all of them. The last step loss differs between launches, including between the two controls, so no equality is claimed beyond step 1.

## How to read it

One launch with the change on and two with it off, in one container. It is a measured delta of one change, not a kit block and not a speedup of the entry. The result is in `result.json`.

Data stack of the head, after this run: this run was taken on a tree without the compiled data stack, as said above. The code commit of this branch carries the compiled data stack of `halo/data` in the form of ten commits on top of `9e420fceb`. The files that define this row's data stream and the whole kit are the same in `9e420fceb` and in this branch's code commit, and eight import-glue files of the launch's import closure differ, none of whose functions runs on this row. The numbers above are unchanged.
