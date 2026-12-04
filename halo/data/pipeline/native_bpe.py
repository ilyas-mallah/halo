"""Builds a native byte level BPE encoder from the active tokenizer configuration."""

import atexit
import contextlib
import ctypes
import functools
import hashlib
import sys
import threading
from multiprocessing import connection, get_context
from pathlib import Path

import numpy as np
import pyarrow as pa
from tokenizers import Tokenizer, models
from transformers import AutoTokenizer

from halo.data.pipeline.compiled_library import build_library, load_library, report_unavailable
from halo.data.pipeline.native_bpe_classes import save_classes, unicode_classes
from halo.data.pipeline.native_bpe_tables import COUNTS, TABLES, saved_tables
from halo.env import env_str

LIBRARY_ENV = "HALO_NATIVE_BPE_LIBRARY"  # a built library to use; 0 turns the encoder off
_SOURCE = Path(__file__).with_suffix(".c")
_stock = functools.partial(report_unavailable, _SOURCE.stem)  # one STOCK line per reason
# The encoder's sources, so a change in any of them keys the text map anew, on the compiled and stock path alike.
SEMANTICS = hashlib.sha256(b"".join(p.read_bytes() for p in sorted(_SOURCE.parent.glob("native_bpe*")))).hexdigest()
_FLAGS = ("-std=c11", "-O3", "-fPIC", "-shared", "-Wall", "-Wextra", "-pthread", "-Wl,-z,defs")
_ahead: list = []  # the builds this process started ahead of its loads


def build_native_bpe_library(scratch: Path | None = None) -> Path | None:
    """The encoder built into the shared scratch with its class table (``compiled_library.build_library``)."""
    return build_library(_SOURCE, _FLAGS, scratch, save_classes)


def build_ahead(*backend: Tokenizer) -> None:
    """Runs a build in a forked process beside what a cold launch loads next: the library, or with a backend all."""
    if len(_ahead) > len(backend) or not backend and env_str(LIBRARY_ENV):  # once a process, no named or off library
        return
    with contextlib.suppress(Exception):  # a process that may not start one builds in build_native_bpe
        target = build_native_bpe if backend else build_native_bpe_library
        job = get_context("fork").Process(target=target, args=backend)
        job.start()
        atexit.register(job.terminate)  # the end of the launch stops a build still running, and joins none for long
        _ahead.append(job)


class _ArrowRange(ctypes.Structure):
    _fields_ = [
        ("offsets", ctypes.c_void_p),
        ("text", ctypes.c_void_p),
        ("valid", ctypes.c_void_p),
        ("start", ctypes.c_size_t),
        ("count", ctypes.c_size_t),
        ("out", ctypes.c_void_p),
        ("ends", ctypes.c_void_p),
        ("refused", ctypes.c_void_p),
        ("kept", ctypes.c_size_t),
        ("n_refused", ctypes.c_size_t),
    ]


class NativeBpe:
    """Holds the C model of one tokenizer. Forked map workers inherit it; pickling rebuilds it from the backend."""

    def __init__(self, library: Path, backend: Tokenizer, tables: dict):
        self.library, self.backend, self.lib = library, backend, _load(str(library))
        *settings, nfc = (int(v) for v in tables["settings"])
        self.normalize = backend.normalizer.normalize_str if nfc else None
        self.lock, self.tables, self.classes = threading.Lock(), tables, unicode_classes(library)
        pointers = np.array([tables[name].ctypes.data for name in TABLES], dtype=np.uintp)
        counts = np.array([*(len(tables[name]) for name in COUNTS), *settings], dtype=np.int64)
        self.model = self.lib.native_bpe_open(pointers.ctypes.data, counts.ctypes.data, self.classes.ctypes.data)
        if not self.model:
            raise MemoryError("the native BPE tables could not be allocated")

    def __del__(self):
        if getattr(self, "model", None):
            self.lib.native_bpe_free(self.model)

    def __reduce__(self):
        return build_native_bpe, (self.backend, str(self.library))

    def encode(self, texts_in: list, cap: int | None, eos: int | None, rejection: int | None, special: bool = False):
        """Lengths and ids, None marking a rejected row, or None, announced, when the batch needs stock encoding."""
        if special and (post := self.backend.post_processor) and post.num_special_tokens_to_add(False):
            return _stock("special tokens a post-processor adds come from the stock way")
        try:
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
                return _stock("a batch Arrow cannot hold as one string array encodes the stock way")
            if not isinstance(array, pa.StringArray) or array.offset:  # a lone surrogate, or over 2 GiB in chunks
                return _stock("a batch Arrow cannot hold as one string array encodes the stock way")
            validity, offsets, data = array.buffers()
            lengths = np.empty(len(texts), dtype=np.int32)
            ids = np.empty((data.size if data is not None else 0) + len(texts), dtype=np.int32)
            with self.lock:
                total = self.lib.native_bpe_encode(
                    self.model, *_addresses(offsets, data, validity), len(texts),
                    2**31 - 1 if cap is None else cap, -1 if eos is None else eos,
                    -1 if rejection is None else rejection, lengths.ctypes.data, ids.ctypes.data,
                )  # fmt: skip
            if total < 0:
                return _stock("the encoder could not allocate its scratch")
            long = np.flatnonzero(lengths < 0).tolist()  # lengths -1: the row holds a piece over MAX_PIECE bytes
            lengths[lengths < 0] = 0
            ids = ids[:total]
            rows = changed + long
            if rows:
                lengths, ids = self._stock_rows(lengths, ids, [texts_in[i] for i in rows], rows, cap, eos)
            return lengths, ids
        except Exception as error:
            return _stock(f"{type(error).__name__} on a batch, which encodes the stock way: {error}")

    def encode_arrow(
        self, column: pa.ChunkedArray, cap: int | None, eos: int | None, workers: int, *, with_mask: bool
    ) -> pa.Table | None:
        """Encode plain text buffers and produce compact token columns in source order."""
        try:
            max_tokens = 2**31 - 1
            if eos is not None and not 0 <= eos <= max_tokens:
                return _stock("direct Arrow text encoding requires a nonnegative 32-bit EOS token id")
            limit = max_tokens if cap is None else max(0, min(cap, max_tokens))
            return self._encode_arrow(column, limit, eos, workers, with_mask)
        except (MemoryError, OverflowError, TypeError, ValueError, pa.ArrowException) as error:
            return _stock(f"{type(error).__name__} on the Arrow text column: {error}")

    def _encode_arrow(
        self, column: pa.ChunkedArray, cap: int, eos: int | None, workers: int, with_mask: bool
    ) -> pa.Table | None:
        if column.type != pa.string() or column.nbytes >= 1 << 30:
            return _stock("direct Arrow text encoding requires a string column below 1 GiB")
        inputs: list[pa.Array] = []
        buffers: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        ranges: list[_ArrowRange] = []
        # A fixed row grain gives workers more ranges than threads, so the tail can consume uneven documents.
        for chunk in column.chunks:
            validity, offsets, data = chunk.buffers()
            bounds = np.frombuffer(offsets, dtype=np.int32)
            for base in range(0, len(chunk), 256):
                start, count = chunk.offset + base, min(len(chunk) - base, 256)
                capacity = int(bounds[start + count]) - int(bounds[start]) + count
                ids = np.empty(capacity, dtype=np.int32)
                ends = np.empty(count + 1, dtype=np.int32)
                refused = np.empty((count, 2), dtype=np.int32)
                inputs.append(chunk.slice(base, count))
                buffers.append((ids, ends, refused))
                ranges.append(
                    _ArrowRange(
                        *_addresses(offsets, data, validity),
                        start,
                        count,
                        ids.ctypes.data,
                        ends.ctypes.data,
                        refused.ctypes.data,
                    )
                )
        jobs = (_ArrowRange * len(ranges))(*ranges)
        failed = self.lib.native_bpe_encode_arrow(
            self.model, jobs, len(jobs), workers, cap, -1 if eos is None else eos, self.normalize is not None
        )
        if failed:
            return _stock("the encoder could not allocate its workers' scratch")

        texts = [
            chunk[int(row)].as_py()
            for chunk, job, (_, _, refused) in zip(inputs, jobs, buffers, strict=True)
            for row, _ in refused[: job.n_refused]
        ]
        if texts:
            _stock("individual Arrow rows with NFC candidates or overlong pieces use stock encoding")
        replacements = iter(self.backend.encode_batch_fast(texts, add_special_tokens=False) if texts else ())
        arrays = []
        for job, (ids, ends, refused) in zip(jobs, buffers, strict=True):
            offsets = ends[: job.kept + 1]
            array = pa.ListArray.from_arrays(pa.array(offsets), pa.array(ids[: offsets[-1]]))
            if job.n_refused:
                pieces = []
                first = 0
                for _, slot in refused[: job.n_refused]:
                    slot = int(slot)
                    if first < slot:
                        pieces.append(array.slice(first, slot - first))
                    stock = next(replacements).ids[:cap]
                    if eos is not None:
                        stock.append(eos)
                    if stock:
                        pieces.append(pa.array([stock], type=array.type))
                    first = slot
                if first < len(array):
                    pieces.append(array.slice(first))
                if pieces:
                    array = pa.concat_arrays(pieces)
            if len(array):
                arrays.append(array)

        columns = {"input_ids": pa.chunked_array(arrays, type=pa.list_(pa.int32()))}
        if with_mask:
            ones = pa.array(np.ones(max((len(array.values) for array in arrays), default=0), dtype=np.int8))
            masks = [pa.ListArray.from_arrays(array.offsets, ones.slice(0, len(array.values))) for array in arrays]
            columns["attention_mask"] = pa.chunked_array(masks, type=pa.list_(pa.int8()))
        return pa.table(columns)

    def _nfc_candidates(self, array: pa.Array) -> list[int]:
        """The rows holding a code point NFC may change; every other row is NFC already."""
        validity, offsets, data = array.buffers()
        marks = np.empty(len(array), dtype=np.uint8)
        self.lib.native_bpe_nfc_rows(self.model, *_addresses(offsets, data, validity), len(array), marks.ctypes.data)
        return np.flatnonzero(marks).tolist()

    def _stock_rows(self, lengths, ids, texts, rows, cap, eos):
        """Puts the stock ids of ``texts`` (cut at ``cap``, then ``eos``) in place of ``rows``."""
        pieces = np.split(ids, np.cumsum(lengths)[:-1])
        for row, encoding in zip(rows, self.backend.encode_batch_fast(texts, add_special_tokens=False), strict=True):
            pieces[row] = np.array([*encoding.ids[:cap], *([] if eos is None else [eos])], dtype=np.int32)
            lengths[row] = len(pieces[row])
        return lengths, np.concatenate(pieces) if pieces else ids


def _addresses(*buffers) -> list:
    return [None if buffer is None else buffer.address for buffer in buffers]


@functools.lru_cache(maxsize=2)
def _load(path: str) -> ctypes.CDLL:
    lib = load_library(Path(path))
    p, n, i32, i64 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int32, ctypes.c_int64
    lib.native_bpe_open.restype, lib.native_bpe_open.argtypes = p, [p, p, p]
    lib.native_bpe_free.restype, lib.native_bpe_free.argtypes = None, [p]
    lib.native_bpe_encode.restype, lib.native_bpe_encode.argtypes = i64, [p, p, p, p, n, i64, i32, i32, p, p]
    lib.native_bpe_encode_arrow.restype = ctypes.c_int
    lib.native_bpe_encode_arrow.argtypes = [p, ctypes.POINTER(_ArrowRange), n, n, i64, i32, ctypes.c_int]
    lib.native_bpe_nfc_rows.restype, lib.native_bpe_nfc_rows.argtypes = None, [p, p, p, p, i64, p]
    return lib


def build_native_bpe(backend: Tokenizer, library: str | None = None, text: str | None = None) -> NativeBpe | None:
    """The native encoder for ``backend``, chosen from its configuration alone, or None for the stock path."""
    try:
        for build in _ahead:  # wait up to 300 seconds per child before loading the files
            connection.wait([build.sentinel], 300)
        configured = library or env_str(LIBRARY_ENV)
        if not library and configured == "0":
            return None
        path = Path(configured) if configured else build_native_bpe_library()
        if path is None:
            return None
        tables = saved_tables(backend, path, text) if isinstance(backend.model, models.BPE) else None
        if tables is None:
            return _stock("the encoder does not cover this tokenizer configuration")
        return NativeBpe(path, backend, tables)
    except Exception as error:  # anything at all ends in the stock path
        return _stock(f"{type(error).__name__}: {error}")


if __name__ == "__main__":  # the prebuild before a run: python -m halo.data.pipeline.native_bpe [REPO[@REVISION] ...]
    if not Path(env_str("HALO_SCRATCH", "")).is_absolute():
        sys.exit("prebuild: export HALO_SCRATCH as an absolute path, or each launch builds again")
    library = build_native_bpe_library()
    stock = library is None  # exit 1 when the library or a named tokenizer would run stock
    for repo, _, revision in (name.partition("@") for name in sys.argv[1:] if library):
        tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision or None)
        stock |= build_native_bpe(tokenizer.backend_tokenizer, str(library)) is None
    sys.exit(int(stock))
