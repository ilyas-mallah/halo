"""Compiled byte level BPE for the raw text map. The tables come from the active tokenizer's own ``tokenizer.json``;
the encode runs in ``native_bpe.c``, built with the system C compiler into a scratch directory. A configuration it
does not recognise leaves the stock encoder in place, and so does a failed build, with one line on stderr."""

import argparse
import contextlib
import ctypes
import functools
import hashlib
import json
import logging
import operator
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unicodedata
from pathlib import Path

import numpy as np
import pyarrow as pa
import tokenizers
from tokenizers import Regex, Tokenizer, models
from tokenizers.pre_tokenizers import Split
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)

LIBRARY_ENV = "HALO_NATIVE_BPE_LIBRARY"
_SOURCE = Path(__file__).with_suffix(".c")
_REPO = Path(__file__).resolve().parents[3]
# ISO C11 with no extension, so any C11 compiler builds it (the Halo image has gcc 13).
_FLAGS = ("-std=c11", "-O3", "-fPIC", "-shared", "-Wall", "-Wextra", "-Wl,-z,defs")
_INT32_MAX = 2**31 - 1
_BUILD_S = 120  # a cold build takes 0.3 to 2.5 s on dev
STATUS_KEY = "HALO_COMPILED_STATUS"  # every launch prints one line under this key, compiled or stock
_DIGEST = "sha256"

# The split grammars the scanner implements, keyed by the exact pattern: (style, contractions, longest digit run).
# Style 0 cuts words by case runs with an optional contraction suffix, style 1 takes contractions first, then letter runs.
_UPPERS = r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]"
_LOWERS = r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]"
_LEAD = r"[^\r\n\p{L}\p{N}]?"
_CONTRACTION = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
_TAIL = r" ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
_GRAMMARS = {
    **{
        f"{_LEAD}{_UPPERS}*{_LOWERS}+{suffix}|{_LEAD}{_UPPERS}+{_LOWERS}*{suffix}|{digits}|{_TAIL}": (
            0,
            int(bool(suffix)),
            n,
        )
        for suffix, digits, n in ((_CONTRACTION, r"\p{N}{1,3}", 3), ("", r"\p{N}", 1))
    },
    rf"{_CONTRACTION[:-1]}|{_LEAD}\p{{L}}+|\p{{N}}| ?[^\s\p{{L}}\p{{N}}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+": (1, 1, 1),
}
# Class bits of native_bpe.c, each read from the regex engine the stock pre-tokenizer runs on.
_CLASSES = (r"\p{L}", r"\p{N}", r"\s", _UPPERS, _LOWERS, r"[\r\n]")
_NFC_STOP_BIT = 1 << len(_CLASSES)  # a code point after which NFC may differ from its input


def build_native_bpe_library(scratch: Path | None = None) -> Path | None:
    """The one build: the system C compiler (no download) builds the encoder into ``scratch`` (``HALO_SCRATCH`` when it
    is absolute, else the temp dir), keyed by the source and flags so later calls reuse it. The library is loaded once
    as a test and saved with its class table, then published in one rename. None, announced, means the stock path."""
    named = _SOURCE.read_bytes() + " ".join(_FLAGS).encode()
    chosen = Path(os.environ.get("HALO_SCRATCH") or tempfile.gettempdir())
    chosen = Path(scratch or Path(chosen if chosen.is_absolute() else tempfile.gettempdir()) / "halo-compiled")
    root = chosen.resolve() / f"native_bpe-{hashlib.sha256(named).hexdigest()[:16]}"
    library, work = root / "native_bpe.so", root.with_name(f"{root.name}.work-{os.getpid()}")
    if _complete(library):
        _announce({"mode": "compiled", "reason": "reused", "artifact": str(library)})
        return library
    try:
        if _REPO in (root, *root.parents):
            raise ValueError("the scratch directory must be outside the repo tree")
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        built = subprocess.run(
            [cc or "cc", *_FLAGS, "-o", work / library.name, _SOURCE], capture_output=True, text=True, timeout=_BUILD_S
        )
        if built.returncode:
            raise OSError(
                f"{Path(cc or 'cc').name} exited {built.returncode}: {' '.join(built.stderr.split())[-300:]}"
            )
        load_library(work / library.name)
        unicode_classes(None).tofile(_classes_file(work / library.name))
        (work / _DIGEST).write_text(_digest(work / library.name))
        if not _complete(library):  # another process may have published the same build meanwhile
            shutil.rmtree(root, ignore_errors=True)
            with contextlib.suppress(OSError):  # a racing publisher renamed the same build first
                os.replace(work, root)
    except Exception as error:  # anything at all ends in the stock path
        _report_unavailable(f"{type(error).__name__}: {error}")
        return None
    finally:
        shutil.rmtree(work, ignore_errors=True)
    _announce({"mode": "compiled", "reason": "built", "artifact": str(library)})
    return library


def _complete(library: Path) -> bool:
    """The library and its class table as published: their digest matches the one saved beside them."""
    try:
        return library.with_name(_DIGEST).read_text() == _digest(library)
    except OSError:
        return False


def _digest(library: Path) -> str:
    return hashlib.sha256(library.read_bytes() + _classes_file(library).read_bytes()).hexdigest()


def load_library(path: Path) -> ctypes.CDLL:
    """The library at ``path``, or the same bytes through an anonymous file when its mount is noexec. That file stays
    open: the loader knows a library by its path, so a reused fd number would return the earlier library."""
    try:
        return ctypes.CDLL(str(path))
    except OSError:
        if not hasattr(os, "memfd_create"):
            raise
    fd = os.memfd_create(path.name, os.MFD_CLOEXEC)
    try:
        os.write(fd, path.read_bytes())
        return ctypes.CDLL(f"/proc/self/fd/{fd}")
    except BaseException:
        os.close(fd)
        raise


def _classes_file(library: Path) -> Path:
    """The class table saved next to the library, named by the regex engine's version that produced it."""
    return library.with_name(f"classes-{tokenizers.__version__}-{unicodedata.unidata_version}.bin")


@functools.lru_cache(maxsize=2)
def unicode_classes(library: Path | None) -> np.ndarray:
    """One byte of class bits per code point, from the same regex engine the stock split runs on: read from the
    table the build saved next to ``library`` for this engine version, else computed (about a second)."""
    saved = _classes_file(library) if library is not None else None
    if saved is not None and saved.exists():
        classes = np.fromfile(saved, dtype=np.uint8)
        if classes.size == 0x110000:
            return classes
    classes = np.zeros(0x110000, dtype=np.uint8)
    chunk = 1 << 16
    for bit, pattern in enumerate(_CLASSES):
        keep = Split(Regex(pattern + "+"), "removed", invert=True)
        for left in range(0, 0x110000, chunk):
            points = [p for p in range(left, left + chunk) if not 0xD800 <= p < 0xE000]
            text = "".join(map(chr, points))
            for _, (begin, end) in keep.pre_tokenize_str(text):
                classes[points[begin:end]] |= 1 << bit
    classes[_nfc_stop_points()] |= _NFC_STOP_BIT
    return classes


def _nfc_stop_points() -> list[int]:
    """Non ASCII code points NFC may change or compose with what precedes: unassigned in this Python's Unicode (so a
    newer or older table only stops more rows), non starters, NFC_QC No, second characters of canonical pairs, and
    Hangul vowel and trailing jamo."""
    stop = {*range(0x1161, 0x1176), *range(0x11A8, 0x11C3)}
    for cp in range(0x80, 0x110000):
        c = chr(cp)
        if unicodedata.category(c) in ("Cn", "Cs") or unicodedata.combining(c) or unicodedata.normalize("NFC", c) != c:
            stop.add(cp)
        parts = unicodedata.decomposition(c).split()
        if len(parts) == 2 and not parts[0].startswith("<"):
            stop.add(int(parts[1], 16))
    return sorted(stop)


def _grammar(spec: dict) -> tuple[tuple[int, int, int], bool] | None:
    """The scanner settings for a tokenizer.json this encoder reproduces exactly and whether it normalizes to NFC, else
    None."""
    model = spec.get("model") or {}
    added = spec.get("added_tokens", ())
    if any(t["single_word"] or t["lstrip"] or t["rstrip"] or t["normalized"] or not t["content"] for t in added):
        return None
    if (
        model.get("type") != "BPE"
        or model.get("dropout") is not None
        or model.get("unk_token") is not None
        or model.get("continuing_subword_prefix")
        or model.get("end_of_word_suffix")
        or model.get("byte_fallback")
        or spec.get("normalizer") not in (None, {"type": "NFC"})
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
    grammar = _GRAMMARS.get((split.get("pattern") or {}).get("Regex"))
    return None if grammar is None else (grammar, spec.get("normalizer") is not None)


def _byte_alphabet() -> list[str]:
    """The character ByteLevel spells each byte with."""
    printable = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    shifted = iter(range(256, 512))
    return [chr(b if b in printable else next(shifted)) for b in range(256)]


class NativeBpe:
    """Holds the C model of one tokenizer. Forked map workers inherit it; pickling rebuilds it from the backend."""

    def __init__(self, library: Path, backend: Tokenizer, tables: dict):
        self.library, self.backend = library, backend
        style, contractions, digits, nfc, has_words = (int(v) for v in tables["settings"])
        # Rows the normalizer would change take the stock call, so only text it leaves as is reaches the scanner.
        self.normalize = backend.normalizer.normalize_str if nfc else None
        self.lib = _load(str(library))
        self.model = None
        self.lock = threading.Lock()
        self.tables, self.classes = tables, unicode_classes(library)
        pointers = [tables[name].ctypes.data for name in _TABLES]
        pointers[_TABLES.index("words")] = pointers[_TABLES.index("words")] if has_words else None
        counts = [*(len(tables[name]) for name in ("merges", "word_ids", "added_ids")), style, contractions, digits]
        self.model = self.lib.native_bpe_open(
            (ctypes.c_void_p * len(pointers))(*pointers), (ctypes.c_int64 * 6)(*counts), self.classes.ctypes.data
        )
        if not self.model:
            raise MemoryError("the native BPE tables could not be allocated")

    def __del__(self):
        if getattr(self, "model", None):
            self.lib.native_bpe_free(self.model)

    def __reduce__(self):
        return _rebuild, (self.backend, str(self.library))

    def encode(self, texts_in: list, cap: int | None, eos: int | None, rejection: int | None):
        """``(lengths, ids)`` for ``texts``, None marking a rejected row, or None, announced, when the caller should
        encode the batch the stock way: texts Arrow cannot hold as one array (a lone surrogate), or any failure here."""
        try:
            return self._encode(texts_in, cap, eos, rejection)
        except Exception as error:
            _report_unavailable(f"{type(error).__name__} on a batch, which encodes the stock way: {error}")
            return None

    def _encode(self, texts_in: list, cap: int | None, eos: int | None, rejection: int | None):
        texts, changed = texts_in, []
        try:
            array = pa.array(texts, pa.string())
            if self.normalize is not None and isinstance(array, pa.StringArray):
                changed = [i for i in self._nfc_candidates(array) if self.normalize(texts[i]) != texts[i]]
                if changed:
                    texts = list(texts)
                    for i in changed:
                        texts[i] = None
                    array = pa.array(texts, pa.string())
        except (pa.ArrowException, UnicodeError, TypeError):
            array = None
        if not isinstance(array, pa.StringArray) or array.offset:  # a lone surrogate, or over 2 GiB in chunks
            _report_unavailable("a batch Arrow cannot hold as one string array encodes the stock way")
            return None
        validity, offsets, data = array.buffers()
        lengths = np.empty(len(texts), dtype=np.int32)
        ids = np.empty((data.size if data is not None else 0) + len(texts), dtype=np.int32)
        with self.lock:
            total = self.lib.native_bpe_encode(
                self.model, *_addresses(offsets, data, validity), len(texts), _INT32_MAX if cap is None else cap,
                -1 if eos is None else eos, -1 if rejection is None else rejection, lengths.ctypes.data, ids.ctypes.data
            )  # fmt: skip
        if total < 0:  # the scratch for a very long piece could not be allocated
            _report_unavailable("scratch memory for a long piece, this batch encodes the stock way")
            return None
        ids = ids[:total]
        if changed:
            lengths, ids = self._stock_rows(lengths, ids, [texts_in[i] for i in changed], changed, cap, eos)
        return lengths, ids

    def _nfc_candidates(self, array: pa.Array) -> list[int]:
        """The rows holding a code point NFC may change; every other row is NFC already."""
        validity, offsets, data = array.buffers()
        if data is None:
            return []
        marks = np.empty(len(array), dtype=np.uint8)
        marked = self.lib.native_bpe_nfc_rows(
            self.model, *_addresses(offsets, data, validity), len(array), marks.ctypes.data
        )
        return np.flatnonzero(marks).tolist() if marked else []

    def _stock_rows(self, lengths, ids, texts, rows, cap, eos):
        """Puts the stock ids of ``texts`` (cut at ``cap``, then ``eos``) in place of ``rows``."""
        pieces = np.split(ids, np.cumsum(lengths)[:-1])
        for row, encoding in zip(rows, self.backend.encode_batch_fast(texts, add_special_tokens=False), strict=True):
            row_ids = encoding.ids[:cap] if cap is not None else encoding.ids
            pieces[row] = np.array([*row_ids, *([] if eos is None else [eos])], dtype=np.int32)
            lengths[row] = len(pieces[row])
        return lengths, np.concatenate(pieces) if pieces else ids


def _addresses(*buffers) -> list:
    return [None if buffer is None else buffer.address for buffer in buffers]


def _merge_table(vocab: dict, merges: list) -> np.ndarray:
    """Rank ordered (left, right, joined) ids, looked up in bulk."""
    if not merges:
        return np.zeros((0, 3), dtype=np.int32)
    pairs = [m.split(" ", 1) for m in merges] if isinstance(merges[0], str) else merges
    lefts, rights = zip(*pairs, strict=True)
    joined = list(map(str.__add__, lefts, rights))
    ids = [operator.itemgetter(*side)(vocab) for side in (lefts, rights, joined)]
    return np.array(ids, dtype=np.int32).reshape(3, -1).T.copy()


def _word_table(vocab: dict, alphabet: list[str]) -> tuple[bytes, np.ndarray, np.ndarray]:
    """The byte spelling of every vocabulary entry spelled only in the ByteLevel alphabet, converted in one pass."""
    tokens = [token for token in vocab if token]
    points = np.frombuffer("".join(tokens).encode("utf-32-le"), dtype=np.uint32)
    to_byte = np.full(512, -1, dtype=np.int32)
    to_byte[[ord(ch) for ch in alphabet]] = np.arange(256)
    values = np.where(points < 512, to_byte[np.minimum(points, 511)], -1)
    lengths = np.fromiter(map(len, tokens), dtype=np.int64, count=len(tokens))
    starts = np.concatenate(([0], np.cumsum(lengths)[:-1]))
    keep = np.add.reduceat(values < 0, starts) == 0 if len(tokens) else np.zeros(0, dtype=bool)
    spelled = values[np.repeat(keep, lengths)].astype(np.uint8).tobytes()
    offsets = np.concatenate(([0], np.cumsum(lengths[keep]))).astype(np.uint32)
    ids = np.array(operator.itemgetter(*tokens)(vocab), dtype=np.int32).reshape(-1)[keep]
    return spelled, offsets, ids


def _added_tables(tokens) -> tuple:
    """Added tokens for a leftmost longest match: spellings bucketed by their first two bytes, longest first."""
    spelled = [(t["content"].encode(), t["id"]) for t in tokens]
    text = b"".join(s for s, _ in spelled)
    offsets = np.concatenate(([0], np.cumsum([len(s) for s, _ in spelled]))).astype(np.uint32)
    ids = np.array([i for _, i in spelled], dtype=np.int32)
    long = sorted((s[0] << 8 | s[1], -len(s), k) for k, (s, _) in enumerate(spelled) if len(s) >= 2)
    order = np.zeros(len(spelled), dtype=np.uint32)  # entries past the long tokens are never read
    order[: len(long)] = [k for _, _, k in long]
    keys = np.array([key for key, _, _ in long], dtype=np.int64)
    buckets = np.searchsorted(keys, np.arange(65537), side="left").astype(np.uint32)
    single = np.full(256, -1, dtype=np.int32)
    for s, i in spelled:
        if len(s) == 1:
            single[s[0]] = i
    return text, offsets, ids, buckets, order, single


@functools.lru_cache(maxsize=2)
def _load(path: str) -> ctypes.CDLL:
    lib = load_library(Path(path))
    p, n, i32, i64 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int32, ctypes.c_int64
    lib.native_bpe_open.argtypes = [p, p, p]
    lib.native_bpe_open.restype = p
    lib.native_bpe_free.argtypes = [p]
    lib.native_bpe_free.restype = None
    lib.native_bpe_encode.argtypes = [p, p, p, p, n, i64, i32, i32, p, p]
    lib.native_bpe_encode.restype = i64
    lib.native_bpe_nfc_rows.argtypes = [p, p, p, p, n, p]
    lib.native_bpe_nfc_rows.restype = i64
    return lib


def _rebuild(backend: Tokenizer, library: str):
    return build_native_bpe(backend, library)


@functools.lru_cache(maxsize=1)
def _report_unavailable(reason: str) -> None:
    _announce({"mode": "stock fallback", "reason": reason})


def _announce(record: dict) -> None:
    line = f"{STATUS_KEY} {json.dumps({'key': 'native_bpe', **record}, sort_keys=True)}"
    if record["mode"] != "compiled":
        line = f"WARNING native_bpe fell back to the STOCK path ({record['reason']}). {line}"
    sys.stderr.write(line + "\n")


def _library() -> Path | None:
    """``HALO_NATIVE_BPE_LIBRARY`` when set (``0`` turns the encoder off), else the build in the shared scratch."""
    configured = os.environ.get(LIBRARY_ENV)
    if configured == "0":
        return None
    return Path(configured) if configured else build_native_bpe_library()


def _tables(spec: dict) -> dict | None:
    """The flat arrays the C model is opened from, or None for a configuration the encoder does not cover."""
    settings = _grammar(spec)
    if settings is None:
        return None
    (style, contractions, digits), nfc = settings
    model, added = spec["model"], spec.get("added_tokens", ())
    vocab = model["vocab"]
    if max([*vocab.values(), *(t["id"] for t in added)], default=0) > _INT32_MAX:
        return None
    alphabet = _byte_alphabet()
    words, word_offsets, word_ids = b"", np.zeros(1, np.uint32), np.zeros(0, np.int32)
    if model.get("ignore_merges"):
        words, word_offsets, word_ids = _word_table(vocab, alphabet)
    added_text, added_offsets, added_ids, buckets, order, single = _added_tables(added)
    return {
        "settings": np.array([style, contractions, digits, nfc, bool(model.get("ignore_merges"))], dtype=np.int32),
        "byte_ids": np.array([vocab[ch] for ch in alphabet], dtype=np.int32),
        "merges": _merge_table(vocab, model["merges"]),
        "words": np.frombuffer(words, dtype=np.uint8),
        "word_offsets": word_offsets,
        "word_ids": word_ids,
        "added_text": np.frombuffer(added_text, dtype=np.uint8),
        "added_offsets": added_offsets,
        "added_ids": added_ids,
        "buckets": buckets,
        "order": order,
        "single": single,
    }


# The tables native_bpe_open reads, in its order.
_TABLES = ("byte_ids", "merges", "words", "word_offsets", "word_ids", "added_text", "added_offsets", "added_ids")
_TABLES += ("buckets", "order", "single")
_TABLES_FORMAT = "native_bpe tables 2\n"  # names the layout below in the saved file's hash


def _checked(tables: dict) -> dict:
    """``tables`` when every array has the size the C side reads, else ValueError."""
    t, words, added = tables, len(tables["word_ids"]), len(tables["added_ids"])
    sizes = {"settings": 5, "byte_ids": 256, "word_offsets": words + 1, "added_offsets": added + 1, "order": added}
    wrong = [name for name, size in {**sizes, "buckets": 65537, "single": 256}.items() if t[name].size != size]
    if t["merges"].ndim != 2 or t["merges"].shape[1] != 3:
        wrong.append("merges")
    if int(t["word_offsets"][-1]) != t["words"].size or int(t["added_offsets"][-1]) != t["added_text"].size:
        wrong.append("spellings")
    if wrong:
        raise ValueError(f"native BPE tables of the wrong size: {', '.join(wrong)}")
    return tables


def _saved_tables(backend: Tokenizer, library: Path) -> dict | None:
    """The tables of ``backend``, saved beside the library under the hash of its serialized configuration, so a later
    launch with the same tokenizer loads them instead of building them again. None when the encoder does not cover
    it, which is saved too."""
    text = backend.to_str()
    saved = library.with_name(f"tables-{hashlib.sha256((_TABLES_FORMAT + text).encode()).hexdigest()[:16]}.npz")
    if saved.exists():
        try:
            with np.load(saved) as stored:
                tables = {name: stored[name] for name in stored.files}
            return _checked(tables) if tables else None
        except Exception as error:  # a damaged file costs one build, never the run
            sys.stderr.write(f"WARNING native_bpe rebuilds the damaged table {saved.name}: {error!r}\n")
    tables = _tables(json.loads(text))
    try:
        partial = saved.with_suffix(f".{os.getpid()}.npz")
        np.savez(partial, **(_checked(tables) if tables else {}))
        partial.replace(saved)
    except OSError:
        pass  # a read only scratch only costs the next launch this build
    return tables


def build_native_bpe(backend: Tokenizer, library: str | None = None) -> NativeBpe | None:
    """The native encoder for ``backend``, chosen from its configuration alone, or None for the stock path."""
    try:
        path = Path(library) if library else _library()
        if path is None:
            return None
        tables = _saved_tables(backend, path) if isinstance(backend.model, models.BPE) else None
        if tables is None:
            _report_unavailable("the encoder does not cover this tokenizer configuration")
            return None
        return NativeBpe(path, backend, tables)
    except Exception as error:  # anything at all ends in the stock path
        _report_unavailable(f"{type(error).__name__}: {error}")
        return None


if __name__ == "__main__":
    # The prebuild before the kit, so no measured launch compiles or builds tables. It exits 1 when any named
    # tokenizer would run stock.
    parser = argparse.ArgumentParser(description=build_native_bpe_library.__doc__)
    parser.add_argument("scratch", type=Path, nargs="?")
    parser.add_argument("--tokenizer", action="append", default=[], help="REPO[@REVISION] whose tables to save too")
    args = parser.parse_args()
    if args.scratch is None and not Path(os.environ.get("HALO_SCRATCH", "")).is_absolute():
        sys.exit("native_bpe prebuild: export HALO_SCRATCH as an absolute path, or each launch builds again")
    library = build_native_bpe_library(args.scratch)
    stock = library is None
    for name in args.tokenizer if library else ():
        repo, _, revision = name.partition("@")
        tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision or None)
        stock |= build_native_bpe(tokenizer.backend_tokenizer, str(library)) is None
    raise SystemExit(1 if stock else 0)
