"""The class table of the native encoder: one byte of regex classes per code point, from the regex engine the
stock split runs on, and the NFC stop bit."""

import functools
import hashlib
import multiprocessing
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
    with multiprocessing.get_context("fork").Pool(len(CLASSES) + 1) as pool:  # a cold launch has idle CPUs
        for bit, points in enumerate(pool.map(_class_points, range(len(CLASSES) + 1))):
            classes[points] |= 1 << bit
    return classes


def _class_points(bit: int) -> np.ndarray:
    """The code points of one class bit: a regex class, or last the non-ASCII inputs NFC can change."""
    if bit < len(CLASSES):
        points = [p for p in range(0x110000) if not 0xD800 <= p < 0xE000]
        runs = [points[left : left + (1 << 16)] for left in range(0, len(points), 1 << 16)]  # a long text is slower
        spans = Split(Regex(CLASSES[bit] + "+"), "removed", invert=True).pre_tokenize_str
        return np.array([p for run in runs for _, (b, e) in spans("".join(map(chr, run))) for p in run[b:e]], int)
    stop = {*range(0x1161, 0x1176), *range(0x11A8, 0x11C3)}  # composition tails, then changed and unknown points
    for cp, c in enumerate(map(chr, range(0x80, 0x110000)), 0x80):
        if unicodedata.category(c) in ("Cn", "Cs") or unicodedata.combining(c) or unicodedata.normalize("NFC", c) != c:
            stop.add(cp)
        parts = unicodedata.decomposition(c).split()
        if len(parts) == 2 and not parts[0].startswith("<"):
            stop.add(int(parts[1], 16))
    return np.array(sorted(stop))
