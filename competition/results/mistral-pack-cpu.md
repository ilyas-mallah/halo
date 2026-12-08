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

The Mistral, offline GRPO, and shared packed-scorer suites passed 116 tests. Ruff 0.9.10
passed lint and formatting. Pyright 1.1.414 reported the same 59 diagnostics as `db5cca3f2` in the checked files.
