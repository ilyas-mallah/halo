"""A local Parquet file read inside its text map: each map worker decodes its own run of pages with ``parquet_pages.c``
and encodes them at once, so the read is split across the workers instead of preceding them. A layout the reader does
not cover, a page it cannot decode and any other use of the rows read the file the stock way, with a warning."""

import ctypes as C
import functools
import logging
import os
import sys
import traceback
import zlib
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset, DatasetDict, concatenate_datasets

from halo.data.pipeline.compiled_library import build_library, load_library, report_unavailable
from halo.data.pipeline.coordinated_map import coordinated_dataset_operation
from halo.data.pipeline.direct_artifact import DirectArtifactRefused, pages_into_artifact
from halo.data.pipeline.map_cache_key import map_cache_file_name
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
        index = names.index(column)
        leaf = parquet.schema.column(index)
        if leaf.max_repetition_level or leaf.max_definition_level > 1 or leaf.physical_type != "BYTE_ARRAY":
            raise PageError(f"{column!r} is repeated or nested")
        optional = bool(leaf.max_definition_level)
        pages, words = [], []
        for group in range(meta.num_row_groups):
            row_group = meta.row_group(group)
            chunk = row_group.column(index)
            if chunk.compression not in _CODECS or chunk.file_path:
                raise PageError(f"a {chunk.compression} column chunk")
            start = chunk.dictionary_page_offset if chunk.has_dictionary_page else chunk.data_page_offset
            end = start + chunk.total_compressed_size
            found, dictionary = _page_headers(lib, fd, start, end, _CODECS[chunk.compression], optional, len(words))
            if sum(page[3] for page in found) != row_group.num_rows:
                raise PageError(f"row group {group}'s pages do not hold its rows")
            pages += found
            words.append(dictionary)
    return optional, pages, words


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


def _encode_pages(path: str, identity: tuple, column: str, optional: bool, words: tuple, process, finish=None):
    """The map callable: decodes a worker's run of pages, dictionaries once each, and runs ``process`` on the rows of
    every page that lie in the worker's range, then ``finish`` on the worker's table."""

    def run(batch: dict) -> pa.Table:
        lib, dictionaries, tables = _library(), {}, []
        with open(path, "rb") as file:
            fd = file.fileno()
            if _identity(fd) != identity:
                raise PageError("the file changed after its pages were planned")
            skip, left = batch["skip"][0], batch["rows"][0]
            for page in batch["pages"][0]:
                which = page[-1]
                if which >= 0 and which not in dictionaries:
                    dictionaries[which] = _decode(lib, fd, words[which], False)
                texts = _decode(lib, fd, page, optional, dictionaries.get(which))
                if skip or left < len(texts):  # a page the range cuts: its rows copied, so the array starts at 0
                    texts = texts.take(pa.array(np.arange(skip, min(len(texts), skip + left))))
                skip, left = 0, left - len(texts)
                tables.append(process({column: texts}))
        table = pa.concat_tables(tables)
        return table if finish is None else finish(table)

    return run


def _fork_workers(run, runs: list, shards: list[str]) -> int:
    """One forked worker per run of pages, each writing the shard it encodes; nonzero when any of them failed."""
    pids = []
    try:
        for work, shard in zip(runs, shards, strict=True):
            if not (pid := os.fork()):
                status = 1
                try:
                    table = run({name: [value] for name, value in work.items()})
                    with (
                        pa.OSFile(partial := f"{shard}.{os.getpid()}", "wb") as sink,
                        pa.ipc.new_stream(sink, table.schema) as writer,
                    ):
                        writer.write_table(table)
                    os.replace(partial, shard)
                    status = 0
                except BaseException:
                    traceback.print_exc()
                finally:
                    os._exit(status)
            pids.append(pid)
    finally:
        statuses = [os.waitpid(pid, 0)[1] for pid in pids]
    return int(any(statuses))


def _forked_map(run, runs: list, beside, *, cache_file_name: str, **_) -> Dataset:
    """The shards of ``runs`` in row order. The workers are forked by one child of this process, so their forks cost it
    a single one, and ``beside`` runs here while they work: False from it, or a failed worker, drops the shards."""
    count = len(runs)
    shards = [cache_file_name.replace(".arrow", f"_{rank:05d}_of_{count:05d}.arrow") for rank in range(count)]
    pid = None if all(map(os.path.exists, shards)) else os.fork()  # shards another rank or run wrote are read back
    if pid == 0:
        status = 1
        try:  # a fork that fails in this child must not unwind into its copy of the caller
            status = _fork_workers(run, runs, shards)
        except BaseException:
            traceback.print_exc()
        finally:
            os._exit(status)
    try:
        kept = beside is None or beside()
    finally:
        failed = pid is not None and os.waitpid(pid, 0)[1]
    if failed or not kept:
        for shard in shards:
            Path(shard).unlink(missing_ok=True)
        raise PageError("a page worker failed" if failed else "the check that ran beside the map refused it")
    return concatenate_datasets([Dataset.from_file(shard) for shard in shards])


class ParquetPages:
    """Lazy train split. The text map reads pages and other requests open the stock dataset."""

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

    def tokenize(
        self,
        process,
        column: str,
        *,
        desc: str,
        num_proc: int,
        cache_key_extras: dict,
        beside=None,
        window: int = 1,
        finish=None,
        artifact: tuple[str, str] | None = None,
    ) -> Dataset | None:
        """Map pages in row order (:func:`_forked_map`), or return None after opening the stock dataset. Every worker
        holds whole windows of ``window`` rows, and ``finish`` turns its table into the rows the map stores. With
        ``beside`` or ``finish``, a failure returns None and opens nothing."""
        try:
            lib = _library()
            if lib is None:
                raise PageError("the reader library did not build")
            optional, pages, words = _plan_pages(lib, self.path, column, self.identity)
            if not pages:
                raise PageError("the column holds no page")
            ends = np.cumsum([page[3] for page in pages])
            workers = max(1, min(num_proc, -(-int(ends[-1]) // window)))  # a window is the least a worker holds
            # Text bytes through each page, which its tokens follow: a page's raw size, or for a page of
            # dictionary indices its rows at the mean size of the dictionary's values. A row counts one more.
            sizes = ends + np.cumsum(
                [p[2] if p[-1] < 0 else p[3] * words[p[-1]][2] / max(1, words[p[-1]][3]) for p in pages]
            )
            # A worker's rows end with its share of those bytes, even inside a page, at the nearest whole window.
            shares = np.interp(sizes[-1] * np.arange(1, workers) / workers, [0, *sizes], [0, *ends])
            shares = shares.astype(np.int64)
            cuts = np.unique([0, *np.minimum((shares + window // 2) // window * window, ends[-1]), ends[-1]])
            first = np.searchsorted(ends, cuts[:-1], side="right")
            last = np.searchsorted(ends, cuts[1:], side="left")
            work = Dataset.from_dict(
                {
                    "pages": [pages[a : b + 1] for a, b in zip(first, last, strict=True)],
                    "skip": [int(cut - ends[a] + pages[a][3]) for cut, a in zip(cuts, first, strict=False)],
                    "rows": np.diff(cuts).tolist(),
                }
            )
            run = _encode_pages(self.path, self.identity, column, optional, tuple(words), process, finish)
            extras = {**cache_key_extras, "parquet_pages": [self.path, *self.identity, column]}
            cache_file_name = map_cache_file_name("map", run, work, desc, {}, cache_key_extras=extras)
            if artifact is not None:  # the workers write the artifact at ``artifact``, (directory, split), themselves
                return pages_into_artifact(
                    run,
                    work.to_list(),
                    beside,
                    artifact[0],
                    split=artifact[1],
                    key=cache_file_name,
                    operation=f"map operation ({desc})",
                )
            return coordinated_dataset_operation(
                functools.partial(_forked_map, run, work.to_list(), beside),
                dataset=work,
                operation_name=f"map operation ({desc})",
                num_proc=len(work),
                cache_file_name=cache_file_name,
            )
        except (PageError, DirectArtifactRefused, OSError, MemoryError, pa.ArrowException) as error:
            if beside is None and finish is None:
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


if __name__ == "__main__":  # the prebuild before a run: python -m halo.data.pipeline.parquet_pages
    sys.exit(int(build_parquet_pages_library() is None))
