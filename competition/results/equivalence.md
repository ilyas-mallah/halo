# The main row's number and this head

The 3.775x of the declared row was read on commit `9e420fceb`, an ancestor of this branch (`competition/results/early-test/`). The code commit of this branch, `2174e670b25194297832365c995d9949c3f65f5b`, has not run on a GPU. This file says why the number carries over: the head differs from `9e420fceb` in the data-preparation files that this row does not run, in two convention fixes, and in comments and tests.

## What differs

- Ten commits replace the compiled data stack in `halo/data` (encoder, packer, direct artifact write, Parquet decoder, header-only tokenizer backend, committed libraries).
- Two convention fixes, 11 lines added and 6 removed in three files outside `halo/data`, no change of behaviour: the offline script sets its forward-prefetch default through a new helper of `halo/env.py` that runs the same `os.environ.setdefault` (the variable reads `1` when unset and keeps any value already set; checked in fresh processes with it unset, `0`, `1`, empty and `false`, on this code commit and on `c7214e2a3`, with the same result; `equivalence/forward-prefetch-default.txt`), and `halo/models/introspection/unwrapping.py` renames its cache (the same syntax tree up to that name; `equivalence/ast-check.txt`).
- Four more files of the launch (`fsdp.py`, `rank_balance.py`, `selective_checkpoint_budget.py`, `unpadded_rows.py`) differ in comments and docstrings only.
- Tests: a commit that adds the pytest main entry the test conventions require to the end of three test files, and five commits that bring the stubs and expectations of seven test files up to the entry's own defaults. No file of `halo` or `scripts` changes in them.
- Three commits change files under `competition/` only.

## Why the swap does not reach the main row's launch

The launch reads `canonical.jsonl` through the dataset loader's JSON builder (the Parquet decoder is reached only for a `.parquet` input), renders the rows with the model's chat template and tokenizes them with the model's Hugging Face tokenizer through the map pool. The compiled encoder is built only for the text mode of the data preparation tool (`halo/data/preprocessed/tokenization.py`), which neither the launch nor the kit's data step for this row calls (that step writes the pinned source file as text and runs no tokenizer).

The launch imports the eight changed modules and runs none of their functions: a function-entry trace of its three data passes, taken on `9e420fceb` and on this code commit, enters only code that executes when the modules are imported (module and class bodies and one generator expression). The files that define the data stream (`coordinated_map.py`, `map_cache_key.py`, `text_rows.py`, `prompt_completion.py`, `rejected_rows.py`, `loading.py`, `corpus.py`, `data_setup.py`, `group_rows.py`, `group_sampler.py` and `collators/offline_grpo.py`) and the whole kit are byte identical in `9e420fceb` and this code commit.

## What was compared on a CPU

On a CPU, the five digests of the launch's data passes, the four map cache keys, the kit's data step digest (`41fa6a12783b...`) and the digest of the first 100 micro-batches of 8 ranks (`33efa298a818...`, the string the GPU launches carry) equal the values of `9e420fceb`. The values are in `equivalence/data-digests.txt`; the GPU launches of `early-test/` print the same two digests.

## What the digests do not see

Padding, the 1,792 of 8,192 train rows that no micro-batch of 100 steps takes (the pass digests do cover them), and the time and memory of the in-launch data passes; the byte identity of the stream files covers those. No GPU read of this code commit exists.

## The step time of the data stack on the main row

The median step of the measured commit in `early-test/` (1.3722 s) is 94 ms under the control median of `h5-arm/` (1.4664 s, the same code without the compiled data stack and with the varlen set off) and 20 ms under that code with the varlen set on (1.3924 s). The two jobs ran in different containers, so the data stack of that commit shows no step cost beyond container noise.
