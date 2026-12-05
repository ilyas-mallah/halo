"""The native page decoder of a local Parquet file of string columns, and the shared arena it fills.

``native_parquet.c`` (built like the encoder, from source with the system C compiler) decodes the file's pages on a pool
of threads into one memory mapping that the process shares with the process that forked it, as one Arrow string chunk per
page. The forked child of ``halo.data.preprocessed.input_overlap`` runs it beside the tokenizer's parse; the parent maps
the arena back as a zero copy ``pa.Table`` and :func:`take` hands it to ``load_parquet_file`` as an in memory Dataset. A
file the decoder does not read (a column that is not a flat string one, a codec other than Snappy, a null, a data page v2,
an arena too small) raises :class:`Uncovered` and the caller reads it the page group way, then with pyarrow.
"""

import ctypes
import mmap
import os
import pickle
import struct
from pathlib import Path

import numpy as np
import pyarrow as pa

from halo.data.pipeline.compiled_library import build_library, load_library
from halo.data.sources.parquet_page_groups import PageGroupReader, Uncovered
from halo.env import env_str
from halo.hardware import available_cpu_count

ENV = "HALO_NATIVE_PARQUET"  # 0 reads every local Parquet file the page group way
_SOURCE = Path(__file__).with_suffix(".c")
_FLAGS = ("-std=c11", "-O2", "-fPIC", "-shared", "-Wall", "-Wextra", "-pthread", "-Wl,-z,defs")
_HEADER = struct.Struct("<qq")  # the state (1 once the metadata is whole) and the metadata's length
_META_BYTES = 8 << 20
_ARENA_AT = _META_BYTES + 4096
_ARENA_FACTOR = 8  # virtual arena bytes per file byte; the pages are touched only where the decoder writes
_ARENA_MAX = 1 << 35


class _Page(ctypes.Structure):
    _fields_ = [
        ("body", ctypes.c_uint64),
        ("compressed", ctypes.c_uint32),
        ("uncompressed", ctypes.c_uint32),
        ("values", ctypes.c_uint32),
        ("encoding", ctypes.c_int32),
        ("codec", ctypes.c_int32),
        ("max_def", ctypes.c_int32),
        ("dictionary", ctypes.c_int32),
        ("dict_page", ctypes.c_int32),
        ("levels", ctypes.c_int32),
        ("pad", ctypes.c_int32),
    ]


class _Out(ctypes.Structure):
    _fields_ = [
        ("values_off", ctypes.c_uint64),
        ("values_len", ctypes.c_uint64),
        ("offsets_off", ctypes.c_uint64),
        ("values", ctypes.c_uint32),
        ("pad", ctypes.c_uint32),
    ]


_adopted: dict[str, pa.Table] = {}  # the tables the input overlap decoded, by the identity of their file


def enabled() -> bool:
    return env_str(ENV) != "0"


def adopt(name: str, table: pa.Table) -> None:
    _adopted[name] = table


def take(name: str) -> pa.Table | None:
    """The table decoded for the file of identity ``name``, once."""
    return _adopted.pop(name, None)


def forget() -> None:
    _adopted.clear()


class SharedArena:
    """One anonymous shared mapping, made before the fork: a header, room for the decode's metadata, and the arena the
    pages are decoded into. Untouched pages cost nothing, so its size is a bound on the decoded bytes, not a use."""

    def __init__(self, file_size: int):
        self.capacity = min(max(file_size * _ARENA_FACTOR, 1 << 26), _ARENA_MAX)
        self.map = mmap.mmap(-1, _ARENA_AT + self.capacity)
        self.view = np.frombuffer(self.map, np.uint8)
        self.address = self.view.ctypes.data

    def publish(self, meta: dict) -> None:
        raw = pickle.dumps(meta, protocol=pickle.HIGHEST_PROTOCOL)
        if len(raw) > _META_BYTES - _HEADER.size:
            raise Uncovered("the decode's metadata does not fit its room")
        self.map[_HEADER.size : _HEADER.size + len(raw)] = raw
        self.map[: _HEADER.size] = _HEADER.pack(1, len(raw))  # last: a reader sees the state only for whole metadata

    def table(self) -> pa.Table | None:
        """The decoded table over the arena, or None when the decode left none."""
        state, length = _HEADER.unpack(self.map[: _HEADER.size])
        if state != 1:
            return None
        meta = pickle.loads(self.map[_HEADER.size : _HEADER.size + length])
        schema = pa.ipc.read_schema(pa.py_buffer(meta["schema"]))
        columns = []
        for field, chunks in zip(schema, meta["columns"], strict=True):
            arrays = [
                pa.Array.from_buffers(
                    field.type,
                    values,
                    [None, self._buffer(offsets_off, (values + 1) * 4), self._buffer(values_off, size)],
                    0,
                )
                for values_off, size, offsets_off, values in chunks
            ]
            columns.append(pa.chunked_array(arrays, field.type))
        return pa.Table.from_arrays(columns, schema=schema)

    def _buffer(self, offset: int, size: int) -> pa.Buffer:
        if not size:
            return pa.py_buffer(b"")
        return pa.foreign_buffer(self.address + _ARENA_AT + offset, size, base=self.view)


def _library() -> ctypes.CDLL | None:
    path = build_library(_SOURCE, _FLAGS)
    if path is None:
        return None
    library = load_library(path)
    library.npq_decode.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(_Page),
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(_Out),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    library.npq_decode.restype = ctypes.c_int
    return library


def decode_into(arena: SharedArena, path: str, threads: int | None = None) -> None:
    """Decodes ``path`` into ``arena`` and publishes its metadata; raises :class:`Uncovered` for a file it does not read."""
    library = _library()
    if library is None:
        raise Uncovered("the decoder did not build")
    with PageGroupReader(path) as reader:
        plan, owners = reader.native_plan()
        schema, rows = reader.schema, reader.file.metadata.num_rows
    pages = (_Page * len(plan))(*(_Page(**{**page, "pad": 0}) for page in plan))
    out = (_Out * len(plan))()
    used = ctypes.c_size_t()
    status = library.npq_decode(
        os.fsencode(path),
        pages,
        len(plan),
        arena.address + _ARENA_AT,
        arena.capacity,
        out,
        threads or available_cpu_count(),
        ctypes.byref(used),
    )
    if status:
        raise Uncovered(f"the native decoder stopped with status {status}")
    chunks: list[list[tuple[int, int, int, int]]] = [[] for _ in schema]
    for page, (_, column), result in zip(plan, owners, out, strict=True):
        if not page["dictionary"]:
            chunks[column].append((result.values_off, result.values_len, result.offsets_off, result.values))
    if any(sum(chunk[3] for chunk in column) != rows for column in chunks):
        raise Uncovered("the decoded pages do not add up to the file's rows")
    arena.publish({"schema": schema.serialize().to_pybytes(), "columns": chunks})
