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
# Every code point of CLASSES is in this union: \p{L} covers \p{Lu}, \p{Lt}, \p{Lm} and \p{Lo}, and the marks come with
# UPPERS and LOWERS. Scanning the union once leaves six scans over a seventh of the code points instead of six over all.
UNION = r"[\p{L}\p{N}\p{M}\s]+"
NFC_STOP_BIT = 1 << len(CLASSES)  # a code point after which NFC may differ from its input
_SCAN_CHARS = 1 << 13  # the splitter costs more than it gains per char on a longer text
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
    return build_classes()


def build_classes() -> np.ndarray:
    """The table from the regex engine and unicodedata, about half a CPU second in one process."""
    classes = np.zeros(0x110000, dtype=np.uint8)
    points, text = _union()
    for bit, pattern in enumerate(CLASSES):
        for begin, end in _spans(pattern + "+", text):
            classes[points[begin:end]] |= 1 << bit
    classes[_nfc_stop_points()] |= NFC_STOP_BIT
    return classes


def _text(points: np.ndarray) -> str:
    return points.tobytes().decode("utf-32-le")


def _spans(pattern: str, text: str) -> list[tuple[int, int]]:
    """Character spans of ``pattern``'s matches in ``text``, scanned a chunk at a time."""
    split = Split(Regex(pattern), "removed", invert=True).pre_tokenize_str
    found = []
    for left in range(0, len(text), _SCAN_CHARS):
        chunk = text[left : left + _SCAN_CHARS]
        for _, (begin, end) in split(chunk):
            found.append((left + begin, left + end))
    return found


@functools.lru_cache(maxsize=1)
def _union() -> tuple[np.ndarray, str]:
    """The code points of every class together, in order, and their text."""
    points = np.arange(0x110000, dtype=np.uint32)
    points = points[(points < 0xD800) | (points >= 0xE000)]  # no lone surrogate is text
    text = _text(points)
    spans = _spans(UNION, text)
    return np.concatenate([points[begin:end] for begin, end in spans]), "".join(
        text[begin:end] for begin, end in spans
    )


def _class_points(bit: int) -> np.ndarray:
    """The code points of one class bit, scanned over the whole range."""
    points = np.arange(0x110000, dtype=np.uint32)
    points = points[(points < 0xD800) | (points >= 0xE000)]
    found = [points[begin:end] for begin, end in _spans(CLASSES[bit] + "+", _text(points))]
    return np.concatenate(found) if found else np.zeros(0, np.uint32)


def _nfc_stop_points() -> np.ndarray:
    """The code points after which NFC can differ: composition tails, unknown ones, and inputs NFC changes."""
    stop = {*range(0x1161, 0x1176), *range(0x11A8, 0x11C3)}
    for cp, c in enumerate(map(chr, range(0x80, 0x110000)), 0x80):
        if unicodedata.category(c) in ("Cn", "Cs") or unicodedata.combining(c) or unicodedata.normalize("NFC", c) != c:
            stop.add(cp)
        parts = unicodedata.decomposition(c).split()
        if len(parts) == 2 and not parts[0].startswith("<"):
            stop.add(int(parts[1], 16))
    return np.fromiter(stop, dtype=np.int64, count=len(stop))
