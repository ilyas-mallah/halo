# CPU rows on a cloud B200 node, 2026-12-06

Run `nemotron-b200-cpu-20261206-032239` (a cloud node, 1x B200, 20 vcpu, 220 GB RAM, image `halo:blackwell-1.3.0`), status DONE, verdict PASS, 3 repeats a side plus a warm up, kit `compare.py`, 16 workers pinned to CPUs 0 to 15. Kit checks ok on every launch, none failed.

| Row | Head | base rate | head rate | gain |
|---|---|--:|--:|--:|
| tokenization (text-tokens/s) | nemo-h6 44d876545 | 3,634,064 | 188,286,501 | 51.81x |
| data processing (rows/s) | nemo-h6 | 2,966 | 143,885 | 48.51x |
| tokenization | nemo-h2 55d6c583 | 3,591,943 | 168,715,617 | 46.97x |
| data processing | nemo-h2 | 2,949 | 132,275 | 44.85x |

Reading: on a B200 node CPU the base is no faster than in our container, the head reads 47x to 52x (tokenization) and 45x to 49x (data). Limits: 16 pinned CPUs are probably SMT siblings of a 20 vcpu VM, and the judged node's CPU is still not stated in any file; one point (whole sample) per row; B200 node here is a cloud VM, not the judges' machine.
