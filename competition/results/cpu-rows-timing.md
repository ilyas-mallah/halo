# CPU rows of the Inkling 2 small model: tokenization and data processing

Rows `inkling2-small-tokenization-cpu16` and `inkling2-small-data-processing-cpu16`. Side rows of this entry; the main row is the
kit step row.

## 1. Modal container, the CPU-row head, 2026-12-05

The CPU-row head against the stock base db5cca3f2f529557a50dc9c76d116469dfbbdb32, one
16 core container (cpu 16 = 32 vCPUs, image hopper-1.3.0), 3 repeats a side, kit pin on cores 0 to 15. The kit's four checks pass in
both rows, 0 stock fallback or refusal lines. Cost $0.359 (an earlier attempt died at the tokenizer fetch,
$0.054).

| Row | Control (stock base) | Head | Kit gain | Margin | Head per repeat |
| --- | ---: | ---: | ---: | ---: | --- |
| tokenization | 28.630 s | 4.062 s | 7.05x | 29.0% | 4.062, 4.317, 3.657 |
| data processing | 31.643 s | 4.294 s | 7.37x | 4.8% | 4.342, 4.294, 4.240 |

## 2. The submitted head, pinned die of a dual socket server, 2026-12-08

The kit's own `compare.py run` through a thin driver script (kit unchanged), 3 repeats a side after 2 discarded warm-ups, 16 pinned
cores with their SMT siblings, a later kit base commit and not the declared base: the cached tree of the
declared base failed its export check in the first two attempts. Heads: the submitted head (the shared encoder and data core), the old head (the encoder and data code of the CPU-row head). All four verdicts PASS (inputs,
digests and checks pass, 0 'fell back to the STOCK' lines). One-minute host load 15 to 46 while running, other jobs on the host.

| Row | Head | Base rate (median of 3) | Head rate (repeats) | Kit speedup | Verdict |
| --- | --- | ---: | --- | ---: | --- |
| tokenization | submitted head | 2.618M tok/s | 98.93M (85.0M, 98.9M, 106.8M) | 37.79x | PASS |
| tokenization | old head | 2.605M tok/s | 49.64M (49.6M, 40.8M, 80.0M) | 19.06x | PASS |
| data processing | submitted head | 2,821 rows/s | 86,655 (83,752; 86,655; 103,520) | 30.72x | PASS |
| data processing | old head | 1,437 rows/s | 41,322 (35,663; 41,322; 41,876) | 28.75x | PASS |

- Rule fixed before the run: if the new code is slower than the old code on a row at the kit's own measure, the old code stays for
  that row. It is faster on both rows: tokenization 98.9M against 49.6M tok/s (2.0x), data processing 86.7k against 41.3k rows/s
  (2.1x; the base rate of this pair is lower, so the kit speedups read 30.7x against 28.8x). No per row switch.
- Caveats (D): a later kit base commit instead of the declared base; the old head's tokenization repeats scatter 40.8M to 80.0M (noise margin
  121%), so the 19.06x is noisy and the 2.0x ratio of absolute rates is the safer figure; the host ran at load 15 to 46; the
  container reads of section 1 are a different measure (the CPU-row head, container, declared base) and stay labelled as such.
- Software: the kit records the Python environment of each run in `result.json` (`versions`; the five result files are in `competition/results/cpu-die-reads/`). The container read ran in the image's environment (Python 3.12.3, tokenizers 0.23.1, datasets 5.0.1). These die reads ran in a host environment with Python 3.12.16, tokenizers 0.23.3 and datasets 5.2.0 (transformers 5.24.1 and pyarrow 24.0.0 equal), not in the image.
- An earlier attempt of the same day read the old head (an earlier head, before the shared encoder and data core) against the declared base db5cca3f2 on tokenization only: 20.82M against 0.90M tok/s, 23.09x, PASS; its base repeats scatter 0.84M to 1.24M tok/s, so it is listed for completeness and not used (`competition/results/cpu-die-reads/inkling2-small-tokenization-cpu16-old5b49-db5cca3f.result.json`).
- The run was held on the cores of one socket, but the kit's result files record the cores of the other socket as pinned. These are
  screens at moderate load, not quiet reads; a clean read is a container pass on the submitted head.
