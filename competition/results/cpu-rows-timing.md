# CPU rows of the Inkling 2 small model: tokenization and data processing

Rows `inkling2-small-tokenization-cpu16` and `inkling2-small-data-processing-cpu16`. Side rows of this entry; the main row is the
kit step row.

## 1. Modal container, head 6920ced7, 2026-12-05 (job 20261205-212535)

Head `inkling-cut-2` 6920ced7491c03734c80b04946e088cc78683e40 against the stock base db5cca3f2f529557a50dc9c76d116469dfbbdb32, one
16 core container (cpu 16 = 32 vCPUs, image hopper-1.3.0), 3 repeats a side, kit pin on cores 0 to 15. The kit's four checks pass in
both rows, 0 stock fallback or refusal lines. Cost $0.359 (an earlier attempt, job 20261205-210605, died at the tokenizer fetch,
$0.054).

| Row | Control (stock base) | Head | Kit gain | Margin | Head per repeat |
| --- | ---: | ---: | ---: | ---: | --- |
| tokenization | 28.630 s | 4.062 s | 7.05x | 29.0% | 4.062, 4.317, 3.657 |
| data processing | 31.643 s | 4.294 s | 7.37x | 4.8% | 4.342, 4.294, 4.240 |

## 2. `inkling-final-7`, pinned die of a dual socket server, 2026-12-08

The kit's own `compare.py run` through a thin driver script (kit unchanged), 3 repeats a side after 2 discarded warm-ups, 16 pinned
cores with their SMT siblings, base f08583f65e4bb927f0f3d61d6d16daaa01ef7824 and not the declared base: the cached tree of the
declared base failed its export check in the first two attempts. Heads: `final7` = `inkling-final-7` ea0874abaceb785618f0a870589b85b6d652b055
(the shared encoder and data core), `old5b49` = 5b4916bd4 (the encoder and data code of 6920ced7). All four verdicts PASS (inputs,
digests and checks pass, 0 'fell back to the STOCK' lines). One-minute host load 15 to 46 while running, other jobs on the host.

| Row | Head | Base rate (median of 3) | Head rate (repeats) | Kit speedup | Verdict |
| --- | --- | ---: | --- | ---: | --- |
| tokenization | final-7 | 2.618M tok/s | 98.93M (85.0M, 98.9M, 106.8M) | 37.79x | PASS |
| tokenization | old 5b4916bd4 | 2.605M tok/s | 49.64M (49.6M, 40.8M, 80.0M) | 19.06x | PASS |
| data processing | final-7 | 2,821 rows/s | 86,655 (83,752; 86,655; 103,520) | 30.72x | PASS |
| data processing | old 5b4916bd4 | 1,437 rows/s | 41,322 (35,663; 41,322; 41,876) | 28.75x | PASS |

- Rule fixed before the run: if the new code is slower than the old code on a row at the kit's own measure, the old code stays for
  that row. It is faster on both rows: tokenization 98.9M against 49.6M tok/s (2.0x), data processing 86.7k against 41.3k rows/s
  (2.1x; the base rate of this pair is lower, so the kit speedups read 30.7x against 28.8x). No per row switch.
- Caveats (D): base f08583f65 instead of the declared base; the old head's tokenization repeats scatter 40.8M to 80.0M (noise margin
  121%), so the 19.06x is noisy and the 2.0x ratio of absolute rates is the safer figure; the host ran at load 15 to 46; the
  container reads of section 1 are a different measure (head 6920ced7, container, declared base) and stay labelled as such.
- The run was held on the cores of one socket, but the kit's result files record the cores of the other socket as pinned. These are
  screens at moderate load, not quiet reads; a clean read is a container pass on final-7.
