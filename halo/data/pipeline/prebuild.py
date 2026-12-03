"""The prebuild before the kit: python -m halo.data.pipeline.prebuild [scratch] [--tokenizer REPO[@REVISION]]. It builds
the compiled parts into the scratch and saves the tables of the named tokenizers, so no measured launch compiles or
builds tables. It exits 1 when any part or named tokenizer would run stock."""

import argparse
import sys
from pathlib import Path

from transformers import AutoTokenizer

from halo.data.pipeline.native_bpe import build_native_bpe, build_native_bpe_library
from halo.data.pipeline.parquet_pages import build_parquet_pages_library
from halo.env import env_str


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch", type=Path, nargs="?")
    parser.add_argument("--tokenizer", action="append", default=[], help="REPO[@REVISION] whose tables to save too")
    args = parser.parse_args()
    if args.scratch is None and not Path(env_str("HALO_SCRATCH", "")).is_absolute():
        sys.exit("prebuild: export HALO_SCRATCH as an absolute path, or each launch builds again")
    library = build_native_bpe_library(args.scratch)
    reader = build_parquet_pages_library(args.scratch)
    stock = library is None or reader is None
    for name in args.tokenizer if library else ():
        repo, _, revision = name.partition("@")
        tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision or None)
        stock |= build_native_bpe(tokenizer.backend_tokenizer, str(library)) is None
    return 1 if stock else 0


if __name__ == "__main__":
    raise SystemExit(main())
