# quack vs F.grouped_mm expert microbenchmark

`bench_quack_vs_grouped_mm.py` times one gpt-oss-20b expert layer on one H200 with the head's `F.grouped_mm` path and with
quack 0.6.4 varlen GEMMs and epilogues (Apache-2.0, library in the image). The production path it times (`halo/kernels/quack_expert.py`, `HALO_EP_QUACK_GEMM=hybrid`)
holds the forward epilogue quack lacks (gpt-oss clamp and expert bias). Run from the repo root:

    python bench/bench_quack_vs_grouped_mm.py --smoke --exposure      # 1 minute, every variant must run
    python bench/bench_quack_vs_grouped_mm.py --exposure --out bench/quack_bench.json   # current, quack, hybrid, plain_all
    python bench/bench_quack_vs_grouped_mm.py --variants hybrid_fwdepi_plaingemm_bwd,plain_all --exposure
    python bench/bench_quack_vs_grouped_mm.py --dry-run               # shape plan only, no GPU, no torch

Launch, pass criteria and the integration plan: `optimization/gpt-oss/sft-step-time/reports/2026-12-05-quack-gemm-plan.md`
in the `halo-competition` notes repo.
