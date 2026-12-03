"""The class table of the native encoder: one byte of regex classes per code point, from the regex engine the
stock split runs on, and the NFC stop bit."""

import functools
import hashlib
import unicodedata
from pathlib import Path

import numpy as np
import tokenizers
from tokenizers import Regex
from tokenizers.pre_tokenizers import Split

from halo.data.pipeline.native_bpe_tables import LOWERS, UPPERS

# Class bits of native_bpe.c, each read from the regex engine the stock pre-tokenizer runs on.
CLASSES = (r"\p{L}", r"\p{N}", r"\s", UPPERS, LOWERS, r"[\r\n]")
NFC_STOP_BIT = 1 << len(CLASSES)  # a code point after which NFC may differ from its input
_SOURCE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]  # a generator edit builds a new table


def save_classes(library: Path) -> list[Path]:
    unicode_classes(None).tofile(saved := classes_file(library))
    return [saved]


def classes_file(library: Path) -> Path:
    return library.with_name(f"classes-{tokenizers.__version__}-{unicodedata.unidata_version}-{_SOURCE}.bin")


@functools.lru_cache(maxsize=2)
def unicode_classes(library: Path | None) -> np.ndarray:
    """Reads or builds one byte of stock regex classes per code point."""
    saved = classes_file(library) if library is not None else None
    if saved is not None and saved.exists():
        classes = np.fromfile(saved, dtype=np.uint8)
        if classes.size == 0x110000:
            return classes
    classes = np.zeros(0x110000, dtype=np.uint8)
    chunk = 1 << 16
    for bit, pattern in enumerate(CLASSES):
        keep = Split(Regex(pattern + "+"), "removed", invert=True)
        for left in range(0, 0x110000, chunk):
            points = [p for p in range(left, left + chunk) if not 0xD800 <= p < 0xE000]
            text = "".join(map(chr, points))
            for _, (begin, end) in keep.pre_tokenize_str(text):
                classes[points[begin:end]] |= 1 << bit
    classes[_nfc_stop_points()] |= NFC_STOP_BIT
    return classes


def _nfc_stop_points() -> list[int]:
    """Finds non-ASCII inputs NFC can change, including unknown points and composition tails."""
    stop = {*range(0x1161, 0x1176), *range(0x11A8, 0x11C3)}
    for cp in range(0x80, 0x110000):
        c = chr(cp)
        if unicodedata.category(c) in ("Cn", "Cs") or unicodedata.combining(c) or unicodedata.normalize("NFC", c) != c:
            stop.add(cp)
        parts = unicodedata.decomposition(c).split()
        if len(parts) == 2 and not parts[0].startswith("<"):
            stop.add(int(parts[1], 16))
    return sorted(stop)
