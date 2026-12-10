# CPU tests on this head

Commands run with pytest in the Halo CPU image (`hopper-1.3.0`), `-m cpu`, on the tree of commit `026efb061` of this branch
(the code of commit `186af2a8d`; the commits after it change only `competition/`). No GPU, no network.

| Run | Paths | Result |
| --- | --- | --- |
| 1 | `tests/cpu/config`, `tests/cpu/conventions`, `tests/cpu/data`, `tests/cpu/optimizers`, `tests/cpu/trainers`, and the files this branch touches or adds in `tests/cpu/grpo`, `tests/cpu/models` and `tests/cpu/parallelism` (the offline GRPO pack, dead eval pass, KL reference, reference input gate, short rows and step normalizer tests; the Mistral4 packed isolation and retention gate tests; the lm_head early reduce, presence agreement skip, final defaults and stack composes tests) | 7,262 passed, 835 skipped, 0 failed, exit 0, 2,902 s |
| 2 | `tests/cpu/models` (whole directory) | 2,708 passed, 116 skipped, 0 failed, 822 s |

The skips are tests that need a tokenizer or model that is not in the offline Hub cache of the image. The step path of this
head (EP layers, FSDP, grouped GEMM, gradient checkpointing, retention gate) is the text the GPU launches in
`competition/results/earlier-head-pair-20261207/` ran, so these tests exercise the code of that read; they are CPU tests
and say nothing about GPU speed.
