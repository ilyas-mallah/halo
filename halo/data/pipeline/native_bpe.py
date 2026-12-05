"""Builds a native byte level BPE encoder for the letter runs split grammar from the active tokenizer configuration."""

import atexit
import contextlib
import ctypes
import functools
import hashlib
import json
import logging
import os
import sys
import tempfile
import threading
import uuid
from multiprocessing import connection, get_context
from pathlib import Path

import numpy as np
import pyarrow as pa
from tokenizers import Tokenizer, models, normalizers
from transformers import AutoTokenizer
from transformers.utils import cached_file

from halo.data.pipeline.compiled_library import build_library, load_library, report_unavailable
from halo.data.pipeline.native_bpe_classes import save_classes, unicode_classes
from halo.data.pipeline.native_bpe_json import configure_reader, read_spec
from halo.data.pipeline.native_bpe_tables import (
    COUNTS,
    TABLES,
    load_tables,
    read_tables,
    save_tables,
    saved_tables,
    tables_name,
)
from halo.data.pipeline.parquet_pages import ENABLE_ENV as PAGES_ENV
from halo.data.pipeline.parquet_pages import build_parquet_pages_library
from halo.env import env_str

logger = logging.getLogger(__name__)

LIBRARY_ENV = "HALO_NATIVE_BPE_LIBRARY"  # a built library to use; 0 turns the encoder off
_SOURCE = Path(__file__).with_suffix(".c")
_stock = functools.partial(report_unavailable, _SOURCE.stem)  # one STOCK line per reason
# The encoder's sources, so a change in any of them keys the text map anew, on the compiled and stock path alike.
SEMANTICS = hashlib.sha256(b"".join(p.read_bytes() for p in sorted(_SOURCE.parent.glob("native_bpe*")))).hexdigest()
_FLAGS = ("-std=c11", "-O3", "-fPIC", "-shared", "-Wall", "-Wextra", "-pthread", "-Wl,-z,defs")
# The tokenizer.json reader and the encoder are two units of the one source, compiled side by side: the reader brings
# its own copies of the hash helpers, and nothing else crosses between them.
_UNITS = (("-DHALO_READER_UNIT",), ("-DHALO_ENCODER_UNIT",))
_ARROW_WINDOW_IDS = 1 << 28
_ahead: list = []  # the build this process started ahead of its loads
_read_ahead: dict[str, Path] = {}  # a tokenizer.json that build reads, and where it leaves the tables


def build_native_bpe_library(scratch: Path | None = None) -> Path | None:
    """The encoder built into the shared scratch with its class table (``compiled_library.build_library``)."""
    return build_library(_SOURCE, _FLAGS, scratch, save_classes, _UNITS)


def _library(named: str | None = None) -> Path | None:
    """The library ``named``, else the one ``HALO_NATIVE_BPE_LIBRARY`` names, else the shared build; None when off."""
    configured = named or env_str(LIBRARY_ENV)
    if not named and configured == "0":
        return None
    return Path(configured) if configured else build_native_bpe_library()


def _tokenizer_file(source: str | None) -> str | None:
    """The real path of the tokenizer.json in the local tokenizer directory ``source``, else None."""
    file = Path(source) / "tokenizer.json" if source else None
    return os.path.realpath(file) if file is not None and file.is_file() else None


def build_ahead(source: str | None = None) -> None:
    """Forks, once a process, the library build beside what a cold launch loads next. With ``source``, a local
    tokenizer directory, the child also reads its tokenizer.json into tables; the encoder checks them before use."""
    if _ahead or env_str(LIBRARY_ENV) == "0":
        return
    file = _tokenizer_file(source)
    tables = Path(tempfile.gettempdir()) / f"halo-native-bpe-{os.getpid()}-{uuid.uuid4().hex[:8]}.npz"
    with contextlib.suppress(Exception):  # a process that may not start one builds in build_native_bpe
        job = get_context("fork").Process(target=_build_and_read, args=(file, tables))
        job.start()
        atexit.register(lambda: (job.terminate(), job.join(5)))  # a stop that ends its compilers, and a bounded wait
        atexit.register(tables.unlink, missing_ok=True)
        _ahead.append(job)
        if file is not None:
            _read_ahead[file] = tables


def _build_and_read(file: str | None, tables: Path) -> None:
    # The Parquet page reader's library builds beside the encoder's, so that the map finds it built.
    pages = None if env_str(PAGES_ENV) == "0" else threading.Thread(target=build_parquet_pages_library)
    if pages is not None:
        pages.start()
    try:
        _read_beside(file, tables)
    finally:
        if pages is not None:
            pages.join()


def _read_beside(file: str | None, tables: Path) -> None:
    library = _library()
    if library is not None and file is not None:
        read = read_tables(Path(file).read_bytes(), functools.partial(read_spec, lib=_load(str(library))))
        if read is not None:
            save_tables(read, tables)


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
    """Holds the C model of one tokenizer. Forked map workers inherit it; pickling rebuilds it from the backend.
    ``serialized`` is the backend serialization the tables were built from. None marks tables read ahead from the
    tokenizer's file, which the first encode checks against the backend's own before any id leaves it."""

    def __init__(self, library: Path, backend: Tokenizer | None, tables: dict, serialized: str | None):
        self.library, self.backend, self.lib = library, backend, _load(str(library))
        self.serialized, self.model, self.lock = serialized, None, threading.Lock()
        self._open(tables)

    def _open(self, tables: dict) -> None:
        if self.model:
            self.lib.native_bpe_free(self.model)
            self.model = None
        backend = self.backend
        # NFC is the one normalizer the tables accept, so a saved encoder checks its rows with no backend.
        self.normalize = (normalizers.NFC() if backend is None else backend.normalizer).normalize_str
        self.nfc_literals = (
            tuple(token.content for token in backend.get_added_tokens_decoder().values())
            if backend is not None
            else ()
        )
        self.tables, self.classes = tables, unicode_classes(self.library)
        pointers = np.array([tables[name].ctypes.data for name in TABLES], dtype=np.uintp)
        counts = np.array([len(tables[name]) for name in COUNTS], dtype=np.int64)
        self.model = self.lib.native_bpe_open(pointers.ctypes.data, counts.ctypes.data, self.classes.ctypes.data)
        if not self.model:
            raise MemoryError("the native BPE tables could not be allocated")

    def __del__(self):
        if getattr(self, "model", None):
            self.lib.native_bpe_free(self.model)

    def __reduce__(self):
        return build_native_bpe, (self.backend, str(self.library))

    def _own_tables(self) -> tuple[str, dict | None]:
        """The backend's serialization and the tables built from it, None for a configuration the encoder skips."""
        text = self.backend.to_str()
        read = functools.partial(read_spec, lib=self.lib)
        return text, saved_tables(self.backend, self.library, text, read) if isinstance(
            self.backend.model, models.BPE
        ) else None

    def _adopt(self, text: str, tables: dict | None) -> bool:
        """Keeps the tables read ahead when they are the backend's own, else opens its own; False when it has none."""
        if tables is None:
            return False
        if not _same_tables(tables, self.tables):
            logger.warning("The tokenizer differs from its tokenizer.json, so it encodes with tables of its own")
            self._open(tables)
        self.serialized = text
        return True

    def encode(
        self,
        texts_in: list | pa.StringArray,
        cap: int | None,
        eos: int | None,
        rejection: int | None,
        special: bool = False,
    ):
        """Lengths and ids, None marking a rejected row, or None, announced, when the batch needs stock encoding."""
        if special and self.backend is None:
            return _stock("special tokens are the tokenizer's to add, which a saved encoder does not hold")
        if special and (post := self.backend.post_processor) and post.num_special_tokens_to_add(False):
            return _stock("special tokens a post-processor adds come from the stock way")
        try:
            if self.serialized is None:
                with self.lock:
                    if self.serialized is None and not self._adopt(*self._own_tables()):
                        return _stock("the encoder does not cover this tokenizer configuration")
            texts, stock = texts_in, []
            try:
                array = texts_in if isinstance(texts_in, pa.StringArray) else pa.array(texts, pa.string())
                if isinstance(array, pa.StringArray) and not array.offset:
                    edits = {}
                    for i in self._nfc_candidates(array):
                        original = array[i].as_py()
                        normalized = self.normalize(original)
                        if original == normalized:
                            continue
                        # The stock tokenizer extracts literal added tokens before NFC.
                        if any(token in original or token in normalized for token in self.nfc_literals):
                            stock.append(i)
                            edits[i] = None
                        else:
                            edits[i] = normalized
                    if edits and self.backend is None:
                        return _stock("a row NFC changes, which a saved encoder leaves to the tokenizer")
                    if edits:
                        texts = array.to_pylist()
                        for i, text in edits.items():
                            texts[i] = text
                        array = pa.array(texts, pa.string())
            except (pa.ArrowException, UnicodeError, TypeError):
                return _stock("a batch Arrow cannot hold as one string array encodes the stock way")
            if not isinstance(array, pa.StringArray) or array.offset:  # a lone surrogate, or over 2 GiB in chunks
                return _stock("a batch Arrow cannot hold as one string array encodes the stock way")
            validity, offsets, data = array.buffers()
            lengths = np.empty(len(array), dtype=np.int32)
            ids = np.empty((data.size if data is not None else 0) + len(array), dtype=np.int32)
            with self.lock:
                total = self.lib.native_bpe_encode(
                    self.model, *_addresses(offsets, data, validity), len(array),
                    2**31 - 1 if cap is None else cap, -1 if eos is None else eos,
                    -1 if rejection is None else rejection, lengths.ctypes.data, ids.ctypes.data,
                )  # fmt: skip
            if total < 0:
                return _stock("the encoder could not allocate its scratch")
            long = np.flatnonzero(lengths < 0).tolist()  # lengths -1: the row holds a piece over MAX_PIECE bytes
            lengths[lengths < 0] = 0
            ids = ids[:total]
            rows = stock + long
            if rows:
                logger.info("The stock tokenizer encodes %d of this batch's rows", len(rows))
                originals = [texts_in[i] for i in rows]
                originals = [t.as_py() if isinstance(t, pa.Scalar) else t for t in originals]
                lengths, ids = self._stock_rows(lengths, ids, originals, rows, cap, eos)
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
            if self.serialized is None:
                # The first call may replace the model. Hold off other callers until the native workers join.
                with self.lock:
                    return self._encode_arrow(column, limit, eos, workers, with_mask)
            return self._encode_arrow(column, limit, eos, workers, with_mask)
        except (MemoryError, OverflowError, TypeError, ValueError, pa.ArrowException) as error:
            return _stock(f"{type(error).__name__} on the Arrow text column: {error}")

    def _encode_arrow(
        self, column: pa.ChunkedArray, cap: int, eos: int | None, workers: int, with_mask: bool
    ) -> pa.Table | None:
        if column.type != pa.string() or column.nbytes >= 1 << 30:
            return _stock("direct Arrow text encoding requires a string column below 1 GiB")
        arrays: list[pa.ListArray] = []
        window: list[tuple[pa.Array, int]] = []
        scheduled = 0
        # A fixed row grain gives workers more ranges than threads, so the tail can consume uneven documents.
        for chunk in column.chunks:
            chunk.validate(full=True)
            bounds = np.frombuffer(chunk.buffers()[1], dtype=np.int32)
            for base in range(0, len(chunk), 256):
                start, count = chunk.offset + base, min(len(chunk) - base, 256)
                capacity = int(bounds[start + count]) - int(bounds[start]) + count
                if capacity > _ARROW_WINDOW_IDS:
                    return _stock("an Arrow range exceeds the native encoder's output workspace")
                if scheduled + capacity > _ARROW_WINDOW_IDS:
                    result = self._encode_arrow_window(window, cap, eos, workers)
                    if result is None:
                        return None
                    arrays.extend(result)
                    window, scheduled = [], 0
                window.append((chunk.slice(base, count), capacity))
                scheduled += capacity
        if window:
            result = self._encode_arrow_window(window, cap, eos, workers)
            if result is None:
                return None
            arrays.extend(result)
        columns = {"input_ids": pa.chunked_array(arrays, type=pa.list_(pa.int32()))}
        if with_mask:
            ones = pa.array(np.ones(max((len(array.values) for array in arrays), default=0), dtype=np.int8))
            masks = [pa.ListArray.from_arrays(array.offsets, ones.slice(0, len(array.values))) for array in arrays]
            columns["attention_mask"] = pa.chunked_array(masks, type=pa.list_(pa.int8()))
        return pa.table(columns)

    def _encode_arrow_window(
        self, window: list[tuple[pa.Array, int]], cap: int, eos: int | None, workers: int
    ) -> list[pa.ListArray] | None:
        buffers: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        ranges: list[_ArrowRange] = []
        for chunk, capacity in window:
            validity, offsets, data = chunk.buffers()
            count = len(chunk)
            ids = np.empty(capacity, dtype=np.int32)
            ends = np.empty(count + 1, dtype=np.int32)
            refused = np.empty((count, 2), dtype=np.int32)
            buffers.append((ids, ends, refused))
            ranges.append(
                _ArrowRange(
                    *_addresses(offsets, data, validity),
                    chunk.offset,
                    count,
                    ids.ctypes.data,
                    ends.ctypes.data,
                    refused.ctypes.data,
                )
            )
        jobs = (_ArrowRange * len(ranges))(*ranges)
        # Tables read ahead are checked against the backend's own while the workers encode, before any id is used.
        own: list = []

        def check_tables() -> None:
            try:
                own.extend(self._own_tables())
            except Exception as error:  # the encode below reports it on the stock path
                own.append(error)

        check = None if self.serialized is not None else threading.Thread(target=check_tables)
        if check is not None:
            check.start()
        failed = self.lib.native_bpe_encode_arrow(
            self.model, jobs, len(jobs), workers, cap, -1 if eos is None else eos
        )
        if check is not None:
            check.join()
            if isinstance(own[0], Exception):
                return _stock(f"{type(own[0]).__name__} checking the tables read ahead: {own[0]}")
            tables = self.tables
            if not self._adopt(*own):
                return _stock("the encoder does not cover this tokenizer configuration")
            if self.tables is not tables:
                return self._encode_arrow_window(window, cap, eos, workers)
        if failed:
            return _stock("the encoder could not allocate its workers' scratch")

        texts = [
            chunk[int(row)].as_py()
            for (chunk, _), job, (_, _, refused) in zip(window, jobs, buffers, strict=True)
            for row, _ in refused[: job.n_refused]
        ]
        if texts:
            logger.info("The stock tokenizer encodes %d individual Arrow rows", len(texts))
        replacements = iter(self.backend.encode_batch_fast(texts, add_special_tokens=False) if texts else ())
        arrays = []
        for job, (ids, ends, refused) in zip(jobs, buffers, strict=True):
            offsets = ends[: job.kept + 1]
            # The native workers have joined and Arrow does not hold a view of these ids yet.
            ids.resize(int(offsets[-1]), refcheck=False)
            array = pa.ListArray.from_arrays(pa.array(offsets), pa.array(ids))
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

        return arrays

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


def _same_tables(left: dict, right: dict) -> bool:
    return left.keys() == right.keys() and all(
        left[name].dtype == right[name].dtype and np.array_equal(left[name], right[name]) for name in left
    )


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
    lib.native_bpe_encode_arrow.argtypes = [p, ctypes.POINTER(_ArrowRange), n, n, i64, i32]
    lib.native_bpe_nfc_rows.restype, lib.native_bpe_nfc_rows.argtypes = None, [p, p, p, p, i64, p]
    configure_reader(lib)
    return lib


def _library_path(library: str | None = None) -> Path | None:
    """The library ``library`` names, else the configured or shared one, after the build ahead finished or 300 seconds
    (per child); None when off."""
    for build in _ahead:
        connection.wait([build.sentinel], 300)
    return _library(library)


def _facts_file(library: Path, source: Path, overrides: list) -> Path:
    named = hashlib.sha256(source.read_bytes() + repr(overrides).encode() + SEMANTICS.encode()).hexdigest()[:16]
    return library.with_name(f"tokenizer-{named}.json")


def encoder_facts(backend: Tokenizer | None, serialized: str | None, eos: int | None) -> dict | None:
    """What a text map reads from a loaded tokenizer whose batches the encoder takes: its table file and EOS id."""
    if backend is None or serialized is None:
        return None
    return {"tables": tables_name(serialized), "eos": eos}


def save_encoder_facts(
    source: Path, facts: dict | None, overrides: tuple = (None, None, None, False), library: Path | None = None
) -> None:
    """Saves ``facts`` under the bytes of the tokenizer file ``source``, the load's ``overrides`` and the encoder's
    sources, beside tables that exist, so a later launch can start its map before its tokenizer has loaded."""
    try:
        library = library or _library_path()
        if facts is None or library is None or not library.with_name(facts["tables"]).exists():
            return
        saved, text = _facts_file(library, source, list(overrides)), json.dumps(facts)
        if not saved.exists() or saved.read_text() != text:
            (partial := saved.with_suffix(f".{os.getpid()}.json")).write_text(text)
            partial.replace(saved)
    except (OSError, ValueError):
        pass  # the next launch loads its tokenizer first


def saved_encoder(source: Path, overrides: tuple = (None, None, None, False)) -> tuple[NativeBpe, dict] | None:
    """The encoder and facts an earlier load of the tokenizer file ``source`` saved, with no tokenizer behind them, or
    None. The caller keeps no row before the loaded tokenizer gives the same facts."""
    try:
        library = _library_path()
        facts = json.loads(_facts_file(library, source, list(overrides)).read_text())
        tables = load_tables(library.with_name(facts["tables"]))
        if not tables:
            return None
        # No backend stands behind it, so the tables file name stands for the serialization the first encode checks.
        return NativeBpe(library, None, tables, facts["tables"]), facts
    except Exception:  # no saved facts, or anything else: the tokenizer loads first
        return None


def build_native_bpe(
    backend: Tokenizer, library: str | None = None, text: str | None = None, source: str | None = None
) -> NativeBpe | None:
    """The native encoder for ``backend``, chosen from its configuration alone, or None for the stock path. Tables a
    build ahead read from ``source``'s tokenizer.json are taken unchecked, and the first encode checks them."""
    try:
        path = _library_path(library)
        if path is None:
            return None
        file = _tokenizer_file(source) if text is None and library is None else None
        ahead = load_tables(_read_ahead.pop(file)) if file in _read_ahead else None
        if ahead:
            return NativeBpe(path, backend, ahead, None)
        text = backend.to_str() if text is None else text
        read = functools.partial(read_spec, lib=_load(str(path)))
        tables = saved_tables(backend, path, text, read) if isinstance(backend.model, models.BPE) else None
        if tables is None:
            return _stock("the encoder does not cover this tokenizer configuration")
        return NativeBpe(path, backend, tables, text)
    except Exception as error:  # anything at all ends in the stock path
        return _stock(f"{type(error).__name__}: {error}")


if __name__ == "__main__":  # the prebuild before a run: python -m halo.data.pipeline.native_bpe [REPO[@REVISION] ...]
    if not Path(env_str("HALO_SCRATCH", "")).is_absolute():
        sys.exit("prebuild: export HALO_SCRATCH as an absolute path, or each launch builds again")
    library = build_native_bpe_library()
    stock = library is None  # exit 1 when the library or a named tokenizer would run stock
    for repo, _, revision in (name.partition("@") for name in sys.argv[1:] if library):
        tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision or None)
        backend = tokenizer.backend_tokenizer
        built = build_native_bpe(backend, str(library)) is not None
        stock |= not built
        source = Path(cached_file(repo, "tokenizer.json", revision=revision or None))
        facts = encoder_facts(backend if built else None, backend.to_str(), tokenizer.eos_token_id)
        save_encoder_facts(source, facts, library=library)
    sys.exit(int(stock))
