# Glimmer CPU side rows: the kit's compare.py run, two data stacks in turn

Date: 2026-12-08. One development machine, 16 CPUs pinned, no GPU. Rows `muse-glimmer-30b-tokenization-cpu16` and `muse-glimmer-30b-data-processing-cpu16`, base `f08583f65e4bb927f0f3d61d6d16daaa01ef7824`, 5 repeats a side after one warm-up launch a side, model `meta-models/Muse-Glimmer-30B` revision `1297fd7dfeac4598948a5d15886968435c81c2b7`. The kit is unmodified (`kit_modified` false) and the head tree did not change during a run, on all four runs. The kit's checks (inputs, batch digests, cold launches, whole launch) pass.

Two head trees ran in turn on the same host: "stack of 9e420fceb", a tree whose `halo` and `scripts` files equal those of commit `9e420fceb`, and "this stack", the tree of this branch's ten data commits, whose Python files equal those of the branch's `c7214e2a3` apart from comments and docstrings. This code commit adds eight commits over `c7214e2a3`: two in `halo/env.py`, `halo/models/introspection/unwrapping.py` and `scripts/training/grpo/offline.py`, one in three test files and five in seven test files, none in `halo/data`.

| Row (unit) | Stack of 9e420fceb: base, head, gain | This stack: base, head, gain |
| --- | --- | --- |
| Tokenization (text tokens/s) | 3.99 M, 84.4 M, 21.1x | 4.02 M, 251.1 M, 62.5x; head repeats 246.3 to 263.4 M |
| Data processing (rows/s) | 4.01k, 85.8k, 21.4x | 3.72k, 216.9k, 58.3x; head repeats 210.1k to 227.3k |

Each run measured its own base, so the base medians differ. This stack is 251.1 / 84.4 = 2.98x and 216.9 / 85.8 = 2.53x over the stack of `9e420fceb`. Every repeat is in `side-rows.json`; the kit's printed summaries and the host load at the start and end of each run are in `summary-lines.txt`. To repeat: `python scripts/benchmarks/reference/compare.py run <row> --base f08583f65e --repeats 5`.
