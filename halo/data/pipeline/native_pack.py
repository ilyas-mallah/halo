"""Best fit decreasing packing of token rows in compiled code: the rows and order of TRL's ``bfd`` and ``bfd_split``
packers, built in the process by threads."""

import ctypes
import functools
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
from datasets import Dataset
from datasets.fingerprint import Hasher

from halo.data.pipeline.compiled_library import build_library, load_library, report_unavailable
from halo.env import env_str

LIBRARY_ENV = "HALO_NATIVE_PACK_LIBRARY"  # a built library to use; 0 packs the stock way
_SOURCE = Path(__file__).with_suffix(".c")
_PREBUILT = Path(__file__).parent / "prebuilt"  # the packer committed beside the encoder, when it loads
_stock = functools.partial(report_unavailable, _SOURCE.stem)  # one STOCK line per reason
_FLAGS = (("-std=c11", "-O3", "-fPIC", "-Wall", "-Wextra"), ("-shared", "-Wl,-z,defs"))  # compile, then link
_STRATEGIES = ("bfd", "bfd_split")
_IDS = pa.list_(pa.int32())
_MAX_BYTES = 1 << 30  # a larger corpus stays in memory-mapped cache files


def build_native_pack_library(scratch: Path | None = None) -> Path | None:
    return build_library((_SOURCE,), _FLAGS, scratch, shipped=(_PREBUILT, lambda: True))


@functools.lru_cache(maxsize=1)
def _load(path: str) -> ctypes.CDLL:
    lib = load_library(Path(path))
    p, i32, i64 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64
    lib.native_pack_bfd.restype, lib.native_pack_bfd.argtypes = i64, [p, p, i64, i32, p, p, p]
    lib.native_pack_plan.restype, lib.native_pack_plan.argtypes = i64, [p, i64, i32, p, p]
    lib.native_pack_write.restype = i64
    lib.native_pack_write.argtypes = [ctypes.c_int, p, p, p, p, i64, p, i64]
    lib.native_pack_copy.restype, lib.native_pack_copy.argtypes = None, [p, p, p, p, p, i64, p]
    return lib


def _library() -> ctypes.CDLL | None:
    configured = env_str(LIBRARY_ENV)
    if configured == "0":
        return None
    path = Path(configured) if configured else build_native_pack_library()
    return None if path is None else _load(str(path))


def native_pack_library() -> Path | None:
    """The packer's library built (or found built) in this launch's temp directory, None when it is switched off or does not
    build: what a process that builds ahead of the pack calls, the pack then finds it ready."""
    return None if env_str(LIBRARY_ENV) == "0" else build_native_pack_library()


def library_for(strategy: str) -> bool:
    """Whether :func:`pack_column` packs ``strategy`` with a compiled library here, loading (building) it once."""
    return strategy in _STRATEGIES and _library() is not None


def _row_starts(column: pa.ChunkedArray) -> tuple[np.ndarray, np.ndarray]:
    """The address of each row's first id and its length."""
    starts = np.empty(len(column), dtype=np.uintp)
    lengths = np.empty(len(column), dtype=np.int64)
    done = 0
    for chunk in column.chunks:
        if not len(chunk):
            continue
        offsets = chunk.offsets.to_numpy().astype(np.int64)
        values = chunk.values
        base = values.buffers()[1].address + values.offset * 4
        starts[done : done + len(chunk)] = base + offsets[:-1].astype(np.uintp) * 4
        lengths[done : done + len(chunk)] = np.diff(offsets)
        done += len(chunk)
    return starts, lengths


def _units(starts: np.ndarray, lengths: np.ndarray, seq_length: int, split: bool):
    """The packed pieces of the rows, the empty rows left out: each row cut at ``seq_length`` (``bfd``) or in
    pieces of up to it (``bfd_split``). Their addresses and lengths, and the count of pieces before each row."""
    if split:
        pieces = -(-lengths // seq_length)
        rows = np.repeat(np.arange(len(lengths)), pieces)
        within = np.arange(len(rows)) - (np.cumsum(pieces) - pieces)[rows]
        return (
            starts[rows] + (within * seq_length * 4).astype(np.uintp),
            np.minimum(lengths[rows] - within * seq_length, seq_length).astype(np.int32),
            np.concatenate(([0], np.cumsum(pieces))),
        )
    kept = lengths > 0
    return starts[kept], np.minimum(lengths[kept], seq_length).astype(np.int32), np.concatenate(([0], np.cumsum(kept)))


def pack_column(
    column: pa.ChunkedArray, seq_length: int, strategy: str, batch_rows: int, workers: int
) -> pa.Table | None:
    """The ``input_ids`` and ``seq_lengths`` columns TRL's packer builds from ``column``, each ``batch_rows`` rows
    packed alone as in its map, or None, announced where the library or the input is the cause, for the stock path."""
    if strategy not in _STRATEGIES or (lib := _library()) is None:
        return None
    if column.type != _IDS or column.null_count or not len(column) or any(c.values.null_count for c in column.chunks):
        return _stock("the packer takes a column of int32 id lists without nulls")
    unit_starts, unit_lengths, units_before = _units(*_row_starts(column), seq_length, strategy == "bfd_split")
    bounds = units_before[[*range(0, len(column), batch_rows), len(column)]]
    tokens = np.concatenate(([0], np.cumsum(unit_lengths, dtype=np.int64)))
    if not tokens[-1]:
        return None
    if tokens[-1] >= 2**31:
        return _stock("the packed ids need 64 bit list offsets")
    ids = np.empty(tokens[-1], dtype=np.int32)
    lengths = np.empty(len(unit_lengths), dtype=np.int32)
    documents = np.empty(len(unit_lengths), dtype=np.int32)

    def pack_batch(batch: int) -> int:
        first, end = int(bounds[batch]), int(bounds[batch + 1])
        if first == end:
            return 0
        return lib.native_pack_bfd(
            unit_starts.ctypes.data + 8 * first, unit_lengths.ctypes.data + 4 * first, end - first, seq_length,
            ids.ctypes.data + 4 * int(tokens[first]), lengths.ctypes.data + 4 * first,
            documents.ctypes.data + 4 * first,
        )  # fmt: skip

    with ThreadPoolExecutor(max(1, min(workers, len(bounds) - 1))) as pool:
        bins = list(pool.map(pack_batch, range(len(bounds) - 1)))
    if min(bins) < 0:
        return _stock("the packer could not allocate its scratch")
    per_bin = np.concatenate([documents[bounds[b] : bounds[b] + n] for b, n in enumerate(bins)])
    first_document = np.concatenate(([0], np.cumsum(per_bin)))
    id_offsets = np.concatenate(([0], np.cumsum(np.add.reduceat(lengths, first_document[:-1]), dtype=np.int64)))
    return pa.table(
        {
            "input_ids": pa.ListArray.from_arrays(pa.array(id_offsets.astype(np.int32)), pa.array(ids)),
            "seq_lengths": pa.ListArray.from_arrays(pa.array(first_document.astype(np.int32)), pa.array(lengths)),
        }
    )


def pack_dataset(dataset: Dataset, seq_length: int, strategy: str, batch_rows: int, workers: int) -> Dataset | None:
    """:func:`pack_column` over ``dataset``'s only column, ``input_ids``, as a Dataset of the same fingerprint family;
    None for a dataset the packer does not take: indexed, formatted, another column or over :data:`_MAX_BYTES`."""
    if (
        dataset.column_names != ["input_ids"]
        or dataset._indices is not None
        or dataset.format["type"] is not None
        or dataset.data.nbytes >= _MAX_BYTES
    ):
        return None
    table = pack_column(dataset.data.column("input_ids"), seq_length, strategy, batch_rows, workers)
    if table is None:
        return None
    fingerprint = Hasher.hash((dataset._fingerprint, strategy, seq_length, batch_rows))
    return Dataset(table, split=dataset.split, fingerprint=fingerprint)


if (
    __name__ == "__main__"
):  # the prebuild before a run: HALO_SCRATCH=/abs/path python -m halo.data.pipeline.native_pack
    raise SystemExit(int(build_native_pack_library() is None))
