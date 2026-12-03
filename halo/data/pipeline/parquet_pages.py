"""A local Parquet file read inside its text map: each map worker decodes its own run of pages with ``parquet_pages.c``
and encodes them at once, so the read is split across the workers instead of preceding them. A layout the reader does
not cover, a page it cannot decode and any other use of the rows read the file the stock way, with a warning."""

import ctypes as C
import functools
import logging
import os
import sys
import zlib
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset, DatasetDict

from halo.data.pipeline.compiled_library import build_library, load_library, report_unavailable
from halo.data.pipeline.coordinated_map import coordinated_map
from halo.data.sources.loading import load_dataset_from_source
from halo.data.sources.paths import data_file_builder, parse_dataset_source
from halo.env import env_str

logger = logging.getLogger(__name__)

ENABLE_ENV = "HALO_PARQUET_PAGES"  # 0 reads every file the stock way
_SOURCE = Path(__file__).with_suffix(".c")
_FLAGS = ("-std=c11", "-O3", "-fPIC", "-shared", "-Wall", "-Wextra", "-Wl,--no-as-needed,-l:libsnappy.so.1,-z,defs")
_CODECS = {"UNCOMPRESSED": 0, "SNAPPY": 1}
_PLAIN, _DICTIONARY = 0, (2, 8)  # PLAIN_DICTIONARY and RLE_DICTIONARY
_RLE = 3


class PageError(ValueError):
    """A file or page the reader does not decode: the rows are read the stock way."""


class _Header(C.Structure):
    _fields_ = [
        (name, C.c_int32) for name in ("kind", "raw", "compressed", "crc", "rows", "encoding", "levels", "crc_set")
    ]


def _warn(message: str) -> None:
    logger.warning(message)
    sys.stderr.write(f"WARNING {message}\n")


def build_parquet_pages_library(scratch: Path | None = None) -> Path | None:
    """The reader built into the shared scratch (``compiled_library.build_library``), None after a failed build."""
    return build_library(_SOURCE, _FLAGS, scratch)


@functools.lru_cache(maxsize=1)
def _library() -> C.CDLL | None:
    try:
        built = build_parquet_pages_library()
        lib = load_library(built) if built else None
    except OSError as error:
        report_unavailable("parquet_pages", f"{type(error).__name__}: {error}")
        lib = None
    if lib is None:
        return None
    lib.pq_header.argtypes = [C.c_char_p, C.c_size_t, C.POINTER(_Header)]
    lib.pq_header.restype = C.c_size_t
    lib.pq_page.argtypes = [C.c_char_p, C.c_size_t, C.c_int, C.c_void_p, C.c_size_t, C.c_uint32] + [C.c_void_p] * 3
    lib.pq_page.restype = C.c_int64
    return lib


def _identity(fd: int) -> tuple[int, ...]:
    stat = os.fstat(fd)
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def _page_headers(
    lib, fd: int, start: int, end: int, codec: int, optional: bool, dictionary: int
) -> tuple[list, tuple | None]:
    """The data pages of one column chunk as (offset, size, raw size, rows, encoding, crc or -1, codec, dictionary),
    and its dictionary page if it has one, from the page headers alone."""
    pages, words = [], None
    while start < end:
        header, length = _Header(), 0
        for window in (1 << 16, 1 << 24):  # a header holding long statistics may need the larger read
            head = os.pread(fd, min(window, end - start), start)
            length = lib.pq_header(head, len(head), C.byref(header))
            if length or len(head) < window:
                break
        body = start + length
        if not length or body + header.compressed > end:
            raise PageError(f"a page header the reader does not take (v2, empty dictionary or damage) at byte {start}")
        crc = header.crc & 0xFFFFFFFF if header.crc_set else -1
        page = (body, header.compressed, header.raw, header.rows, header.encoding, crc, codec, -1)
        if header.kind == 2 and words is None and not pages and header.encoding in (_PLAIN, 2):
            words = page
        elif (
            header.kind == 0
            and (header.encoding == _PLAIN or (header.encoding in _DICTIONARY and words))
            and (header.levels == _RLE or not optional)
        ):
            pages.append(page[:-1] + (dictionary if header.encoding else -1,))
        else:
            raise PageError(f"a page of kind {header.kind} and encoding {header.encoding}")
        start = body + header.compressed
    return pages, words


def _plan_pages(lib, path: str, column: str, identity: tuple) -> tuple[bool, list, list]:
    """(optional, data pages, dictionary pages) of ``column`` in file order; a PageError names any layout the reader
    does not cover, so the file is refused before a page is decoded."""
    with open(path, "rb") as file:
        fd = file.fileno()
        if _identity(fd) != identity:
            raise PageError("the file changed after it was opened")
        parquet = pq.ParquetFile(file)
        meta, names = parquet.metadata, [parquet.schema.column(i).path for i in range(len(parquet.schema))]
        if column not in names or parquet.schema_arrow.field(column).type != pa.string():
            raise PageError(f"{column!r} is not a top level string column")
        leaf = parquet.schema.column(names.index(column))
        if leaf.max_repetition_level or leaf.max_definition_level > 1 or leaf.physical_type != "BYTE_ARRAY":
            raise PageError(f"{column!r} is repeated or nested")
        pages, words = [], []
        for group in range(meta.num_row_groups):
            chunk = meta.row_group(group).column(names.index(column))
            if chunk.compression not in _CODECS or chunk.file_path:
                raise PageError(f"a {chunk.compression} column chunk")
            start = chunk.dictionary_page_offset if chunk.has_dictionary_page else chunk.data_page_offset
            end, codec, optional = (
                start + chunk.total_compressed_size,
                _CODECS[chunk.compression],
                leaf.max_definition_level,
            )
            found, dictionary = _page_headers(lib, fd, start, end, codec, bool(optional), len(words))
            if sum(page[3] for page in found) != meta.row_group(group).num_rows:
                raise PageError(f"row group {group}'s pages do not hold its rows")
            pages += found
            words.append(dictionary)
    return bool(leaf.max_definition_level), pages, words


def _decode(lib, fd: int, page, optional: bool, dictionary: pa.Array | None = None) -> pa.Array:
    """One page as a string array, nulls where its definition levels say so."""
    offset, size, raw, rows, _encoding, crc, codec, _ = page
    data = os.pread(fd, size, offset)
    if len(data) != size or (crc >= 0 and zlib.crc32(data) != crc):
        raise PageError(f"a short read or a checksum mismatch in the page at byte {offset}")
    buffer, offsets = np.empty(raw, np.uint8), np.empty(rows + 1, np.int32)
    levels = np.empty(rows, np.uint32) if optional else None
    indices = np.empty(rows, np.uint32) if dictionary is not None else None
    used = lib.pq_page(
        data,
        size,
        codec,
        buffer.ctypes.data,
        raw,
        rows,
        *(None if a is None else a.ctypes.data for a in (levels, indices, offsets)),
    )
    if used < 0 or (indices is not None and rows and indices.max() >= len(dictionary)):
        raise PageError(f"an undecodable page at byte {offset}")
    valid = None if levels is None else levels.astype(bool)
    try:
        if indices is not None:
            array = dictionary.take(pa.array(indices, mask=None if valid is None else ~valid))
        else:
            bitmap = None if valid is None else pa.py_buffer(np.packbits(valid, bitorder="little"))
            array = pa.StringArray.from_buffers(rows, pa.py_buffer(offsets), pa.py_buffer(buffer[:used]), bitmap)
        array.validate(full=True)
    except (pa.ArrowException, ValueError) as error:
        raise PageError(f"invalid strings in the page at byte {offset}: {error}") from None
    return array


def _encode_pages(path: str, identity: tuple, column: str, optional: bool, words: tuple, process):
    """The map callable: decodes a worker's run of pages, dictionaries once each, and runs ``process`` on every page."""

    def run(batch: dict) -> pa.Table:
        lib, dictionaries, tables = _library(), {}, []
        with open(path, "rb") as file:
            fd = file.fileno()
            if _identity(fd) != identity:
                raise PageError("the file changed after its pages were planned")
            for page in batch["pages"][0]:
                which = page[-1]
                if which >= 0 and which not in dictionaries:
                    dictionaries[which] = _decode(lib, fd, words[which], False)
                texts = _decode(lib, fd, page, optional, dictionaries.get(which)).to_pylist()
                tables.append(process({column: texts}))
        return pa.concat_tables(tables)

    return run


class ParquetPages:
    """Split train of a local Parquet file, read by its text map page by page (:meth:`tokenize`). Everything else a
    Dataset answers comes from the stock read, made on first use."""

    def __init__(self, source: str, path: str):
        self.source, self.path, self._stock = source, path, None
        with open(path, "rb") as file:
            self.identity = _identity(file.fileno())
            parquet = pq.ParquetFile(file)
            self.rows, self.column_names = parquet.metadata.num_rows, parquet.schema_arrow.names

    def __len__(self) -> int:
        return self.rows

    def __getattr__(self, name: str):
        if name.startswith("__") or name == "_stock":
            raise AttributeError(name)
        return getattr(self.stock(f"a caller reads Dataset.{name}"), name)

    def stock(self, reason: str) -> Dataset:
        if self._stock is None:
            _warn(f"parquet_pages reads {self.source} the stock way: {reason}")
            self._stock = load_dataset_from_source(self.source)["train"]
        return self._stock

    def tokenize(self, process, column: str, *, desc: str, num_proc: int, cache_key_extras: dict) -> Dataset | None:
        """``process`` over every row in order, each worker decoding its own run of pages, or None after taking the
        stock read when the file's layout or one of its pages is not one the reader decodes."""
        try:
            lib = _library()
            if lib is None:
                raise PageError("the reader library did not build")
            optional, pages, words = _plan_pages(lib, self.path, column, self.identity)
            workers = max(1, min(num_proc, len(pages)))
            cuts = [len(pages) * rank // workers for rank in range(workers + 1)]
            work = Dataset.from_dict({"pages": [pages[a:b] for a, b in zip(cuts, cuts[1:], strict=False)]})
            return coordinated_map(
                work,
                _encode_pages(self.path, self.identity, column, optional, tuple(words), process),
                desc=desc,
                num_proc=workers,
                batched=True,
                batch_size=1,
                remove_columns=["pages"],
                cache_key_extras={**cache_key_extras, "parquet_pages": [self.path, *self.identity, column]},
            )
        except (PageError, OSError, MemoryError, pa.ArrowException) as error:
            self.stock(str(error))
            return None


def open_parquet_pages(source: str) -> DatasetDict | None:
    """A local ``.parquet`` file as split train for the page reader, or None for the stock read."""
    source_type, _bucket, key = parse_dataset_source(source)
    if source_type != "local" or data_file_builder(key) != "parquet" or env_str(ENABLE_ENV) == "0":
        return None
    try:
        return DatasetDict({"train": ParquetPages(source, key)})
    except (OSError, pa.ArrowException) as error:
        _warn(f"parquet_pages reads {source} the stock way: {error}")
        return None
