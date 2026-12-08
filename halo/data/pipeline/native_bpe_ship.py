"""Writes what is committed beside the encoder's sources: the library built from them, named by the hash of the
sources and flags so a stale one is never loaded, and the packer and the Parquet decoder built the same way.
SentencePiece keeps no class table beside it. Run
``python -m halo.data.pipeline.native_bpe_ship`` after a change to the C sources or flags, in the run's image."""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from halo.data.pipeline.compiled_library import build_library
from halo.data.pipeline.native_bpe import _FLAGS, _HEADERS, _UNITS, SHIPPED
from halo.data.pipeline.native_pack import _FLAGS as _PACK_FLAGS
from halo.data.pipeline.native_pack import _SOURCE as _PACK_SOURCE
from halo.data.sources.native_parquet import _FLAGS as _PARQUET_FLAGS
from halo.data.sources.native_parquet import _SOURCE as _PARQUET_SOURCE


def main() -> None:
    SHIPPED.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        built = [
            build_library(_UNITS, _FLAGS, Path(scratch), None, None, _HEADERS, None),
            build_library((_PACK_SOURCE,), _PACK_FLAGS, Path(scratch)),
            build_library((_PARQUET_SOURCE,), _PARQUET_FLAGS, Path(scratch)),
        ]
        if None in built:
            raise SystemExit("a library did not build")
        for pattern in ("native_bpe-*.so", "native_pack-*.so", "native_parquet-*.so"):
            for stale in SHIPPED.glob(pattern):
                stale.unlink()
        targets = [shutil.copyfile(library, SHIPPED / f"{library.parent.name}.so") for library in built]
    for target in map(Path, targets):
        needed = subprocess.run(["objdump", "-T", str(target)], capture_output=True, text=True).stdout
        versions = sorted(
            {word.strip("()") for line in needed.splitlines() for word in line.split() if "GLIBC_" in word}
        )
        sys.stdout.write(f"{target.name} {target.stat().st_size} bytes, needs {versions}\n")


if __name__ == "__main__":
    main()
