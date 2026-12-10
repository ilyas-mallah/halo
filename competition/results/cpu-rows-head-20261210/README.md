# CPU rows of the kit on this head, 2026-12-10

`compare.py run <row> --base 12fac07e14228bdd873c2dd06283f4f0325bb36f --repeats 3` for `mistral-small-4-tokenization-cpu16` and
`mistral-small-4-data-processing-cpu16`, head `cdc7dac0e`, 3 measured launches a side after one discarded warm-up launch a side, the
organizers' public Halo 1.3.0 image, no network, `kit_modified: false`, kit verdict `pass`, the four CPU checks (`inputs`,
`batch_digests`, `cold_launches`, `whole_launch`) passed. Host: AMD Ryzen 9 9950X3D (16 cores, 32 threads); the kit pinned its 16 map
workers to CPUs 0-7 and 16-23, that is one die (8 cores with their SMT siblings). A read on one local CPU set, not on the organizers'
hardware. The files are the kit's `result.json` and the text `compare.py report` prints for it (the dir fields of the result name
temporary directories of the run).

| Row | Base median | Head median | Speedup |
|---|---|---|---|
| tokenization | 3,568,214.1 text-tokens/s (`tokenize_s` 29.326 s) | 238,285,949.3 text-tokens/s (0.439 s) | 66.780x |
| data processing | 3,085.9 rows/s (`total_s` 32.405 s) | 156,985.9 rows/s (0.637 s) | 50.871x |

Whole launch: 40.7 s to 9.9 s (tokenization), 44.7 s to 10.2 s (data processing). The earlier read of these rows, on an earlier build of the
data stack in a container, is in `../data-stack-cpu-earlier-build-20261205/`.
