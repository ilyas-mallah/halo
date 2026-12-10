# CPU rows of the kit on an earlier build of the data stack, 2026-12-05

The kit's `result.json` of two CPU rows, `mistral-small-4-tokenization-cpu16` and `mistral-small-4-data-processing-cpu16`,
run in one container pinned to 16 CPUs, 5 repeats a side after a warm-up launch, base `12fac07e1` against an earlier build
of the data stack (commit `faa0e808d4c7642760433853277e465dee3ff45b`, not a commit of this branch; this head's own
reads of these rows are in `../cpu-rows-head-20261210/`). A container read, not a kit pair on the judges' hardware, and the kit's own
verdict is `pass` for both.

| Row | Base | Head | Gain |
| --- | ---: | ---: | ---: |
| tokenization (`tokenize_s`, median of 5) | 27.362 s | 1.005 s | 27.2x (`verdict.gain` 27.218) |
| data processing (`total_s`, median of 5) | 29.280 s | 1.386 s | 21.1x (`verdict.gain` 21.126) |

The `dir` fields inside the records name temporary directories of the container.
