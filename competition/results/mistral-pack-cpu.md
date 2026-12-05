# Mistral offline GRPO row packing

The CPU run compares one DAPO microbatch of eight unequal rows with the same rows scored individually.
Each row restarts its positions for YaRN and Mistral's stepped query scale. The fixture uses Transformers 5.24.1 and
Torch 2.11 CPU, with scaled dot product attention standing in for the CUDA kernel at the FA4 entry points.

| Model | Precision | Per-row loss | Packed loss | Max absolute gradient delta | Expert selection |
|---|---|---:|---:|---:|---|
| Mistral3 wrapper with Mistral4 MoE tower | fp32 | 1.3658199310302734 | 1.3658199310302734 | 8.9406967163e-8 | Identical |
| Mistral4 MoE text model | fp64 | 1.3162699937820435 | 1.3162699937820435 | 1.6653345369e-16 | Identical |

Both runs check explicit int32 document offsets and maximum row length at the FA4 varlen interface. Backbone
forwards drop from eight to one, and reentrant recomputes drop from eight to one. The gate tests also cover evaluation
and gapped masks. Reproduce the comparison with `python -m pytest -q tests/cpu/grpo/test_offline_grpo_mistral_pack.py`.

The Mistral, offline GRPO, and shared packed-scorer suites passed 116 tests on dev through `heavy`. Ruff 0.9.10
passed lint and formatting. Pyright 1.1.414 reported the same 59 diagnostics as `db5cca3f2` in the checked files.

The scorer and row construction come from `db5cca3f2`. GR1 shares the packed-row mechanism. This branch starts
from the same base and can be stacked with `mistral-cast-once` after measuring the two changes independently.

P1 compares `db5cca3f2` and this branch on the kit's `mistral-small-4-offline-grpo-ep8` row at 6144 by 8 on
8 B300s. Check that the packed CUDA forward and backward run, record step time and peak allocated and reserved
memory, and compare batch digests, step 1 loss, and mean loss across the required launches. Compare the first
transient bias update's expert load counts and watch for routing drift and a larger DeepEP dispatch arena.
