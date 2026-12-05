"""The class table of the native encoder: one byte of regex classes per code point, from the regex engine the
stock split runs on, and the NFC stop bit."""

import functools
import hashlib
import multiprocessing
import os
import unicodedata
import zlib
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
SHIPPED = Path(__file__).with_name("prebuilt")  # what is committed beside the sources: the library, the class table
_BLOCK = 1 << 14  # code points a shard builds at a time
_MAX_SHARDS = 4
_HANGUL_STOPS = (*range(0x1161, 0x1176), *range(0x11A8, 0x11C3))  # stops the per code point scan does not name
_SCAN_CHARS = 1 << 13  # the splitter costs more than it gains per char on a longer text
_SOURCE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]  # a generator edit builds a new table


def save_classes(library: Path) -> list[Path]:
    unicode_classes(None).tofile(saved := classes_file(library))
    return [saved]


def classes_file(library: Path) -> Path:
    return library.with_name(f"classes-{tokenizers.__version__}-{unicodedata.unidata_version}-{_SOURCE}.bin")


def shipped_classes() -> np.ndarray | None:
    """The table committed for this ``tokenizers`` and Unicode data version, or None (it is the regex engine's answer,
    so another version of either builds its own); ``native_bpe_ship.py`` writes it."""
    shipped = SHIPPED / f"classes-{tokenizers.__version__}-{unicodedata.unidata_version}.zlib"
    try:
        classes = np.frombuffer(zlib.decompress(shipped.read_bytes()), dtype=np.uint8)
    except (OSError, zlib.error):
        return None
    return classes.copy() if classes.size == 0x110000 else None


@functools.lru_cache(maxsize=2)
def unicode_classes(library: Path | None) -> np.ndarray:
    """Reads one byte of stock regex classes per code point from the file beside ``library``, else the committed table,
    else builds it."""
    saved = classes_file(library) if library is not None else None
    if saved is not None and saved.exists():
        classes = np.fromfile(saved, dtype=np.uint8)
        if classes.size == 0x110000:
            return classes
    shipped = shipped_classes()
    return build_classes() if shipped is None else shipped


def build_classes(shards: int | None = None) -> np.ndarray:
    """The table from the regex engine and unicodedata. Blocks of code points are independent (a class holds or not
    of one code point alone), so ``shards`` forked processes take every n-th block, and the build waits for the slowest
    instead of the sum: the default is the CPUs this process may use, at most four."""
    shards = max(1, min(_MAX_SHARDS, len(os.sched_getaffinity(0)))) if shards is None else shards
    blocks = list(range(0, 0x110000, _BLOCK))
    classes, stops = np.zeros(0x110000, dtype=np.uint8), [np.fromiter(_HANGUL_STOPS, dtype=np.int64)]
    results = _run_shards([blocks[k::shards] for k in range(shards)])
    for found, stop in results:
        for lo, block in found.items():
            classes[lo : lo + len(block)] = block
        stops.append(stop)
    classes[np.unique(np.concatenate(stops))] |= NFC_STOP_BIT
    return classes


def _run_shards(shards: list[list[int]]) -> list[tuple[dict[int, np.ndarray], np.ndarray]]:
    """Every shard's blocks, the others in forked processes and the first here; all here when none can start."""
    context, started = multiprocessing.get_context("fork"), []
    try:
        for blocks in shards[1:]:
            receive, send = context.Pipe(duplex=False)
            process = context.Process(target=_send_shard, args=(send, blocks), daemon=True)
            process.start()
            send.close()
            started.append((process, receive, blocks))
    except Exception:  # a process that may start no other one
        for process, _, _ in started:
            process.terminate()
        return [_shard(blocks) for blocks in shards]
    results = [_shard(shards[0])]
    for process, receive, blocks in started:
        try:
            results.append(receive.recv())
        except EOFError:  # a shard that died is made here
            results.append(_shard(blocks))
        process.join()
    return results


def _send_shard(send, blocks: list[int]) -> None:
    try:
        send.send(_shard(blocks))
    finally:
        send.close()


def _shard(blocks: list[int]) -> tuple[dict[int, np.ndarray], np.ndarray]:
    found, stops = {}, []
    for lo in blocks:
        found[lo], stop = _block(lo, min(lo + _BLOCK, 0x110000))
        stops.append(stop)
    return found, np.concatenate(stops) if stops else np.zeros(0, np.int64)


def _block(lo: int, hi: int) -> tuple[np.ndarray, np.ndarray]:
    """The class bits of the code points ``lo`` to ``hi``, and the NFC stop points their scan finds (a stop point may
    lie in another block)."""
    classes = np.zeros(hi - lo, dtype=np.uint8)
    points = np.arange(lo, hi, dtype=np.uint32)
    points = points[(points < 0xD800) | (points >= 0xE000)]  # no lone surrogate is text
    text = _text(points)
    spans = _spans(UNION, text)
    if spans:
        union = np.concatenate([points[begin:end] for begin, end in spans])
        spelled = "".join(text[begin:end] for begin, end in spans)
        for bit, pattern in enumerate(CLASSES):
            for begin, end in _spans(pattern + "+", spelled):
                classes[union[begin:end] - lo] |= 1 << bit
    return classes, _nfc_stop_points(max(lo, 0x80), hi)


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


def _class_points(bit: int) -> np.ndarray:
    """The code points of one class bit, scanned over the whole range."""
    points = np.arange(0x110000, dtype=np.uint32)
    points = points[(points < 0xD800) | (points >= 0xE000)]
    found = [points[begin:end] for begin, end in _spans(CLASSES[bit] + "+", _text(points))]
    return np.concatenate(found) if found else np.zeros(0, np.uint32)


def _nfc_stop_points(lo: int, hi: int) -> np.ndarray:
    """The code points after which NFC can differ, found from the code points ``lo`` to ``hi``: composition tails,
    unknown ones, and inputs NFC changes."""
    stop = set()
    for cp, c in enumerate(map(chr, range(lo, hi)), lo):
        if unicodedata.category(c) in ("Cn", "Cs") or unicodedata.combining(c) or unicodedata.normalize("NFC", c) != c:
            stop.add(cp)
        parts = unicodedata.decomposition(c).split()
        if len(parts) == 2 and not parts[0].startswith("<"):
            stop.add(int(parts[1], 16))
    return np.fromiter(stop, dtype=np.int64, count=len(stop))
