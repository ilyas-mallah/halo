"""Writes what is committed beside the encoder's sources: the library built from them, named by the hash of the
sources and flags so a stale one is never loaded, and the class table for this ``tokenizers`` and Unicode data version.
Run ``python -m halo.data.pipeline.native_bpe_ship`` after a change to the C sources or flags, in the run's image."""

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


def main() -> None:
    SHIPPED.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        built = build_library(_UNITS, _FLAGS, Path(scratch), save_classes, None, _HEADERS, None)
        if built is None:
            raise SystemExit("the library did not build")
        for stale in SHIPPED.glob("native_bpe-*.so"):
            stale.unlink()
        shutil.copyfile(built, target := SHIPPED / f"{built.parent.name}.so")
    table = SHIPPED / f"classes-{tokenizers.__version__}-{unicodedata.unidata_version}.zlib"
    table.write_bytes(zlib.compress(build_classes().tobytes(), 9))
    needed = subprocess.run(["objdump", "-T", str(target)], capture_output=True, text=True).stdout
    versions = sorted({word.strip("()") for line in needed.splitlines() for word in line.split() if "GLIBC_" in word})
    sys.stdout.write(
        f"{target.name} {target.stat().st_size} bytes, needs {versions}; {table.name} {table.stat().st_size} bytes\n"
    )


if __name__ == "__main__":
    main()
