# quack production probe

`probe_quack_production_layer.py` runs the production quack expert path (`halo/kernels/quack_expert.py`,
`HALO_EP_QUACK_GEMM`) on one gpt-oss-20b expert layer at the row's hidden shapes; its case list is pinned on CPU by
`tests/cpu/parallelism/test_ep_quack_probe_cases.py`. The microbenchmark that timed quack against `F.grouped_mm`
(`bench_quack_vs_grouped_mm.py`) is kept on the private branch `gptoss-quack-bench-evidence`, not in this tree.
