"""Compiled byte level BPE for the raw text map. The tables come from the active tokenizer's own ``tokenizer.json``;
the encode runs in ``native_bpe.c``, built with the system C compiler into a scratch directory. A configuration it
does not recognise leaves the stock encoder in place, and so does a failed build, with one line on stderr."""

import argparse
import ctypes
import functools
import hashlib
import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np
import pyarrow as pa
import tokenizers
from tokenizers import Regex, Tokenizer
from tokenizers.pre_tokenizers import Split

logger = logging.getLogger(__name__)

LIBRARY_ENV = "HALO_NATIVE_BPE_LIBRARY"
_SOURCE = Path(__file__).with_suffix(".c")
_INT32_MAX = 2**31 - 1

# The two split grammars the scanner implements, keyed by the exact pattern: (contractions, longest digit run).
_UPPERS = r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]"
_LOWERS = r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]"
_LEAD = r"[^\r\n\p{L}\p{N}]?"
_CONTRACTION = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
_TAIL = r" ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
_GRAMMARS = {
    f"{_LEAD}{_UPPERS}*{_LOWERS}+{suffix}|{_LEAD}{_UPPERS}+{_LOWERS}*{suffix}|{digits}|{_TAIL}": (int(bool(suffix)), n)
    for suffix, digits, n in ((_CONTRACTION, r"\p{N}{1,3}", 3), ("", r"\p{N}", 1))
}
# Class bits of native_bpe.c, each read from the regex engine the stock pre-tokenizer runs on.
_CLASSES = (r"\p{L}", r"\p{N}", r"\s", _UPPERS, _LOWERS, r"[\r\n]")


def build_native_bpe_library(directory: Path, compiler: str | None = None) -> Path:
    """Compile the encoder into ``directory`` and return the library path. Named by the source hash, so a second call
    finds the first build, and written under a temporary name first, so a parallel build never loads a partial file."""
    digest = hashlib.sha256(_SOURCE.read_bytes()).hexdigest()[:16]
    target = Path(directory) / f"native_bpe-{digest}.so"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(f".{os.getpid()}.tmp")
        command = [
            compiler or os.environ.get("CC", "gcc"),
            "-std=c11",
            "-O3",
            "-fPIC",
            "-shared",
            "-Wall",
            "-Wextra",
            str(_SOURCE),
            "-o",
            str(partial),
        ]
        subprocess.run(command, check=True)
        partial.replace(target)
    classes = _classes_file(target)
    if not classes.exists():
        partial = classes.with_suffix(f".{os.getpid()}.tmp")
        unicode_classes(None).tofile(partial)
        partial.replace(classes)
    return target


def _classes_file(library: Path) -> Path:
    """The class table saved next to the library, named by the regex engine's version that produced it."""
    return library.with_name(f"{library.stem}-classes-{tokenizers.__version__}.bin")


@functools.lru_cache(maxsize=2)
def unicode_classes(library: Path | None) -> np.ndarray:
    """One byte of class bits per code point, from the same regex engine the stock split runs on: read from the
    table the build saved next to ``library`` for this engine version, else computed (about a second)."""
    saved = _classes_file(library) if library is not None else None
    if saved is not None and saved.exists():
        return np.fromfile(saved, dtype=np.uint8)
    classes = np.zeros(0x110000, dtype=np.uint8)
    chunk = 1 << 16
    for bit, pattern in enumerate(_CLASSES):
        keep = Split(Regex(pattern + "+"), "removed", invert=True)
        for left in range(0, 0x110000, chunk):
            points = [p for p in range(left, left + chunk) if not 0xD800 <= p < 0xE000]
            text = "".join(map(chr, points))
            for _, (begin, end) in keep.pre_tokenize_str(text):
                classes[points[begin:end]] |= 1 << bit
    return classes


def _grammar(spec: dict) -> tuple[int, int] | None:
    """The scanner settings for a tokenizer.json this encoder reproduces exactly, else None."""
    model = spec.get("model") or {}
    if (
        model.get("type") != "BPE"
        or model.get("dropout") is not None
        or model.get("unk_token") is not None
        or model.get("continuing_subword_prefix")
        or model.get("end_of_word_suffix")
        or model.get("byte_fallback")
        or spec.get("normalizer") is not None
    ):
        return None
    pre = spec.get("pre_tokenizer") or {}
    if pre.get("type") != "Sequence" or len(pre.get("pretokenizers", ())) != 2:
        return None
    split, byte_level = pre["pretokenizers"]
    if (
        split.get("type") != "Split"
        or split.get("behavior") != "Isolated"
        or split.get("invert")
        or byte_level.get("type") != "ByteLevel"
        or byte_level.get("use_regex")
        or byte_level.get("add_prefix_space")
    ):
        return None
    post = spec.get("post_processor")
    # Without special tokens neither of these changes an id.
    if post is not None and post.get("type") not in ("ByteLevel", "TemplateProcessing"):
        return None
    if any(t["single_word"] or t["lstrip"] or t["rstrip"] or not t["content"] for t in spec.get("added_tokens", ())):
        return None
    return _GRAMMARS.get((split.get("pattern") or {}).get("Regex"))


def _byte_alphabet() -> list[str]:
    """The character ByteLevel spells each byte with."""
    printable = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    shifted = iter(range(256, 512))
    return [chr(b if b in printable else next(shifted)) for b in range(256)]


class NativeBpe:
    """Holds the C model of one tokenizer. Forked map workers inherit it; pickling rebuilds it from the backend."""

    def __init__(self, library: Path, backend: Tokenizer, spec: dict, grammar: tuple[int, int]):
        self.library, self.backend = library, backend
        self.lib = _load(str(library))
        self.model = None
        self.lock = threading.Lock()
        model = spec["model"]
        vocab = model["vocab"]
        alphabet = _byte_alphabet()
        to_bytes = str.maketrans({ch: chr(b) for b, ch in enumerate(alphabet)})
        byte_ids = np.array([vocab[ch] for ch in alphabet], dtype=np.int32)
        merges = np.array(
            [
                (vocab[a], vocab[b], vocab[a + b])
                for a, b in (m.split(" ", 1) if isinstance(m, str) else m for m in model["merges"])
            ],
            dtype=np.int32,
        ).reshape(-1, 3)
        words, word_offsets, word_ids = None, np.zeros(1, np.uint32), np.zeros(0, np.int32)
        if model.get("ignore_merges"):
            spelled = [(token.translate(to_bytes).encode("latin-1"), i) for token, i in vocab.items() if token]
            words = b"".join(s for s, _ in spelled)
            word_offsets = np.concatenate(([0], np.cumsum([len(s) for s, _ in spelled]))).astype(np.uint32)
            word_ids = np.array([i for _, i in spelled], dtype=np.int32)
        added_text, added_offsets, added_ids, buckets, order, single = _added_tables(spec.get("added_tokens", ()))
        self.classes = unicode_classes(library)
        self.model = self.lib.native_bpe_open(
            byte_ids.ctypes.data,
            self.classes.ctypes.data,
            merges.ctypes.data,
            len(merges),
            words,
            word_offsets.ctypes.data,
            word_ids.ctypes.data,
            len(word_ids),
            added_text,
            added_offsets.ctypes.data,
            added_ids.ctypes.data,
            len(added_ids),
            buckets.ctypes.data,
            order.ctypes.data,
            single.ctypes.data,
            *grammar,
        )
        if not self.model:
            raise MemoryError("the native BPE tables could not be allocated")

    def __del__(self):
        if getattr(self, "model", None):
            self.lib.native_bpe_free(self.model)

    def __reduce__(self):
        return _rebuild, (self.backend, str(self.library))

    def encode(self, texts: list, cap: int | None, eos: int | None, rejection: int | None):
        """``(lengths, ids)`` for ``texts``, None marking a rejected row, or None when the texts cannot be Arrow
        strings (a lone surrogate) so the caller encodes them the stock way."""
        try:
            array = pa.array(texts, pa.string())
        except (pa.ArrowException, UnicodeError):
            return None
        validity, offsets, data = array.buffers()
        lengths = np.empty(len(texts), dtype=np.int32)
        ids = np.empty((data.size if data is not None else 0) + len(texts), dtype=np.int32)
        with self.lock:
            total = self.lib.native_bpe_encode(
                self.model,
                offsets.address,
                data.address if data is not None else None,
                validity.address if validity is not None else None,
                len(texts),
                _INT32_MAX if cap is None else cap,
                -1 if eos is None else eos,
                -1 if rejection is None else rejection,
                lengths.ctypes.data,
                ids.ctypes.data,
            )
        if total < 0:
            raise MemoryError("native BPE scratch memory")
        return lengths, ids[:total]


def _added_tables(tokens) -> tuple:
    """Added tokens for a leftmost longest match: spellings bucketed by their first two bytes, longest first."""
    spelled = [(t["content"].encode(), t["id"]) for t in tokens]
    text = b"".join(s for s, _ in spelled)
    offsets = np.concatenate(([0], np.cumsum([len(s) for s, _ in spelled]))).astype(np.uint32)
    ids = np.array([i for _, i in spelled], dtype=np.int32)
    long = sorted((s[0] << 8 | s[1], -len(s), k) for k, (s, _) in enumerate(spelled) if len(s) >= 2)
    order = np.array([k for _, _, k in long], dtype=np.uint32)
    keys = np.array([key for key, _, _ in long], dtype=np.int64)
    buckets = np.searchsorted(keys, np.arange(65537), side="left").astype(np.uint32)
    single = np.full(256, -1, dtype=np.int32)
    for s, i in spelled:
        if len(s) == 1:
            single[s[0]] = i
    return text, offsets, ids, buckets, order, single


@functools.lru_cache(maxsize=2)
def _load(path: str) -> ctypes.CDLL:
    lib = ctypes.CDLL(path)
    p, n, i32, i64 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int32, ctypes.c_int64
    lib.native_bpe_open.argtypes = [
        p,
        p,
        p,
        n,
        ctypes.c_char_p,
        p,
        p,
        n,
        ctypes.c_char_p,
        p,
        p,
        n,
        p,
        p,
        p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.native_bpe_open.restype = p
    lib.native_bpe_free.argtypes = [p]
    lib.native_bpe_free.restype = None
    lib.native_bpe_encode.argtypes = [p, p, p, p, n, i64, i32, i32, p, p]
    lib.native_bpe_encode.restype = i64
    return lib


def _rebuild(backend: Tokenizer, library: str):
    return build_native_bpe(backend, library)


@functools.lru_cache(maxsize=1)
def _report_unavailable(reason: str) -> None:
    message = f"native BPE unavailable, the stock tokenizer encodes: {reason}"
    logger.warning(message)
    sys.stderr.write(f"halo: {message}\n")


def _library() -> Path | None:
    """``HALO_NATIVE_BPE_LIBRARY`` when set (``0`` turns the encoder off), else a build in the temp directory."""
    configured = os.environ.get(LIBRARY_ENV)
    if configured == "0":
        return None
    if configured:
        return Path(configured)
    try:
        return build_native_bpe_library(Path(tempfile.gettempdir()) / "halo-native-bpe")
    except (OSError, subprocess.CalledProcessError) as error:
        _report_unavailable(f"the build failed: {error}")
        return None


def build_native_bpe(backend: Tokenizer, library: str | None = None) -> NativeBpe | None:
    """The native encoder for ``backend``, chosen from its configuration alone, or None for the stock path."""
    spec = json.loads(backend.to_str())
    grammar = _grammar(spec)
    if grammar is None:
        logger.info("native BPE does not cover this tokenizer configuration, the stock tokenizer encodes")
        return None
    ids = [*spec["model"]["vocab"].values(), *(t["id"] for t in spec.get("added_tokens", ()))]
    if max(ids, default=0) > _INT32_MAX:
        return None
    path = Path(library) if library else _library()
    if path is None:
        return None
    try:
        return NativeBpe(path, backend, spec, grammar)
    except (KeyError, ValueError, OSError, MemoryError, UnicodeError) as error:
        _report_unavailable(f"{type(error).__name__}: {error}")
        return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=build_native_bpe_library.__doc__)
    parser.add_argument("directory", type=Path)
    sys.stdout.write(f"{build_native_bpe_library(parser.parse_args().directory)}\n")
