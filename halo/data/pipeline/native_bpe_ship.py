"""Writes what is committed beside the encoder's sources: the library built from them, named by the hash of the
sources and flags so a stale one is never loaded, the class table for this ``tokenizers`` and Unicode data version, and
the Parquet decoder and the packer built from their own sources the same way. Run
``python -m halo.data.pipeline.native_bpe_ship`` after a change to the C sources or flags, in the run's image."""

import shutil
import subprocess
import sys
import tempfile
import unicodedata
import zlib
from pathlib import Path

import tokenizers

from halo.data.pipeline.compiled_library import build_library
from halo.data.pipeline.native_bpe import _FLAGS, _HEADERS, _UNITS
from halo.data.pipeline.native_bpe_classes import SHIPPED, build_classes, save_classes
from halo.data.pipeline.native_pack import _FLAGS as _PACK_FLAGS
from halo.data.pipeline.native_pack import _SOURCE as _PACK_SOURCE
from halo.data.sources.native_parquet import _FLAGS as _PARQUET_FLAGS
from halo.data.sources.native_parquet import _SOURCE as _PARQUET_SOURCE


def main() -> None:
    SHIPPED.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        built = build_library(_UNITS, _FLAGS, Path(scratch), save_classes, None, _HEADERS, None)
        decoder = build_library((_PARQUET_SOURCE,), _PARQUET_FLAGS, Path(scratch))
        packer = build_library((_PACK_SOURCE,), _PACK_FLAGS, Path(scratch))
        if built is None or decoder is None or packer is None:
            raise SystemExit("a library did not build")
        for pattern in ("native_bpe-*.so", "native_parquet-*.so", "native_pack-*.so"):
            for stale in SHIPPED.glob(pattern):
                stale.unlink()
        shutil.copyfile(built, encoder := SHIPPED / f"{built.parent.name}.so")
        shutil.copyfile(decoder, prebuilt := SHIPPED / f"{decoder.parent.name}.so")
        shutil.copyfile(packer, shipped_packer := SHIPPED / f"{packer.parent.name}.so")
    table = SHIPPED / f"classes-{tokenizers.__version__}-{unicodedata.unidata_version}.zlib"
    table.write_bytes(zlib.compress(build_classes().tobytes(), 9))
    for library in (encoder, prebuilt, shipped_packer):
        needed = subprocess.run(["objdump", "-T", str(library)], capture_output=True, text=True).stdout
        versions = sorted(
            {word.strip("()") for line in needed.splitlines() for word in line.split() if "GLIBC_" in word}
        )
        sys.stdout.write(f"{library.name} {library.stat().st_size} bytes, needs {versions}\n")
    sys.stdout.write(f"{table.name} {table.stat().st_size} bytes\n")


if __name__ == "__main__":
    main()
