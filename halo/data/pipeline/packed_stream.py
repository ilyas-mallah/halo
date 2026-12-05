"""The packed rows of a text bake written as the Arrow stream ``DatasetDict.save_to_disk`` writes, by one process: the
plan of every window of 1,000 documents by compiled code on threads, then the ids of every packed row copied by the same
threads to their place in the file, the stream's record batches cut at the stock writer's rows (a batch of 1,000
packed rows, the last one shorter), so that the file equals the stock one byte for byte."""

import functools
import mmap
import os
import struct
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow as pa
from datasets import config as datasets_config
from datasets.arrow_writer import get_writer_batch_size_from_data_size

from halo.data.pipeline import native_pack

_IDS = pa.list_(pa.int32())
SCHEMA_TYPES = (_IDS, _IDS)  # input_ids and seq_lengths as the packers leave them
# (rows, ids, lengths) of the sample batches the header is read from: odd and even counts, so that a size and its padded size differ
_PROBES = ((7, 1009, 61), (8, 2003, 97), (13, 4001, 173), (10, 1011, 175), (16, 3005, 201))


def _pad(size: int) -> int:
    return -(-size // 8) * 8


def _quantities(rows: int, ids: int, lengths: int) -> list[int]:
    """Every number a record batch message of the two columns holds, in order: the four nodes' lengths and null counts, the
    eight buffers' offsets and lengths, the body length. Every buffer records its exact length and is padded with zeros to
    eight bytes, as the stock writer pads a batch whose arrays it has copied out of the table."""
    ids_bytes, length_bytes = ids * 4, lengths * 4
    offsets, values, second_offsets = _pad((rows + 1) * 4), _pad(ids * 4), _pad((rows + 1) * 4)
    first, second, third = offsets, offsets + values, offsets + values + second_offsets
    return [
        rows, 0, ids, 0, rows, 0, lengths, 0,
        0, 0, 0, (rows + 1) * 4, first, 0, first, ids_bytes,
        second, 0, second, (rows + 1) * 4, third, 0, third, length_bytes,
        third + _pad(lengths * 4),
    ]  # fmt: skip


def _sample(rows: int, ids: int, lengths: int) -> bytes:
    def column(count: int) -> pa.ListArray:
        return pa.ListArray.from_arrays(
            pa.array(np.linspace(0, count, rows + 1).astype(np.int32)), pa.array(np.zeros(count, dtype=np.int32))
        )

    batch = pa.RecordBatch.from_arrays([column(ids), column(lengths)], names=["input_ids", "seq_lengths"])
    message = batch.serialize().to_pybytes()
    return message[: 8 + struct.unpack_from("<i", message, 4)[0]]  # continuation, length, the metadata


@functools.lru_cache(maxsize=1)
def _template() -> tuple[bytes, list[tuple[int, int]]] | None:
    """The message header of a sample batch and, for each number that changes with the batch's sizes, the offsets in it and
    the index of its quantity; None when the header of this pyarrow has another shape than the one this reads."""
    headers = [_sample(*size) for size in _PROBES]
    if len({len(header) for header in headers}) != 1:
        return None
    columns = [_quantities(*size) for size in _PROBES]
    slots, seen = [], set()
    for index in range(len(columns[0])):
        triple = tuple(column[index] for column in columns)  # a quantity is told by its numbers in every sample
        if len(set(triple)) == 1 or triple in seen:
            continue
        seen.add(triple)
        found = [
            at
            for at in range(len(headers[0]) - 7)
            if all(
                struct.unpack_from("<q", header, at)[0] == value for header, value in zip(headers, triple, strict=True)
            )
        ]
        if not found:
            return None
        slots.extend((at, index) for at in found)
    template = bytearray(headers[0])
    for header, column in zip(headers, columns, strict=True):  # the template must come back from its own numbers
        probe = bytearray(template)
        for at, index in slots:
            struct.pack_into("<q", probe, at, column[index])
        if bytes(probe) != header:
            return None
    return bytes(headers[0]), slots


def message_header(rows: int, ids: int, lengths: int) -> bytes | None:
    """The bytes before the body of the record batch of ``rows`` packed rows of ``ids`` ids of ``lengths`` documents."""
    found = _template()
    if found is None:
        return None
    header, slots = bytearray(found[0]), found[1]
    quantities = _quantities(rows, ids, lengths)
    for at, index in slots:
        struct.pack_into("<q", header, at, quantities[index])
    return bytes(header)


def body_layout(rows: int, ids: int, lengths: int) -> tuple[int, int, int, int, int]:
    """The body of such a batch: the offsets inside it of the ids' offsets, the ids, the lengths' offsets and the lengths,
    and its size."""
    quantities = _quantities(rows, ids, lengths)
    return quantities[10], quantities[14], quantities[18], quantities[22], quantities[24]


def stock_batch_rows(rows: int, ids: int, lengths: int) -> int:
    """``Dataset.save_to_disk``'s rows to the record batch: 1,000, fewer when a row would pass its row group size."""
    nbytes = 4 * (ids + lengths + 2 * (rows + 1))
    return min(datasets_config.DEFAULT_MAX_BATCH_SIZE, get_writer_batch_size_from_data_size(rows, nbytes))


def _write_at(fd: int, data, offset: int) -> None:
    view = memoryview(data).cast("B")
    while len(view):
        written = os.pwrite(fd, view, offset)
        view, offset = view[written:], offset + written


def _map(fd: int, size: int) -> list | None:
    """The first ``size`` bytes of the file as a shared mapping, its blocks reserved first so that a full disk is an error
    here and not a fault later; None, to write the file with ``pwrite``, where the file system or the call refuses."""
    try:
        os.posix_fallocate(fd, 0, size)
        mapping = mmap.mmap(fd, size, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
    except (OSError, ValueError, AttributeError):
        return None
    view = np.frombuffer(mapping, dtype=np.uint8)
    return [mapping, view.ctypes.data, view]  # the mapping, its address and the array that holds its buffer


def write(
    column: pa.ChunkedArray, seq_length: int, strategy: str, fd: int, offset: int, window_rows: int, workers: int
) -> int | None:
    """Pack ``column`` with TRL's ``bfd`` or ``bfd_split`` rows, each ``window_rows`` documents alone, and write its record
    batches into ``fd`` from ``offset``; the offset after the last one, or None, the file's bytes after ``offset`` then
    not to be trusted, when the library, the column or the sizes are not the ones this writes."""
    lib = native_pack._library()
    if lib is None or strategy not in native_pack._STRATEGIES or _template() is None:
        return None
    if column.type != _IDS or column.null_count or not len(column) or any(c.values.null_count for c in column.chunks):
        return None
    unit_starts, unit_lengths, units_before = native_pack._units(
        *native_pack._row_starts(column), seq_length, strategy == "bfd_split"
    )
    if not len(unit_lengths) or int(unit_lengths.sum(dtype=np.int64)) >= 2**31:
        return None
    bounds = units_before[[*range(0, len(column), window_rows), len(column)]]
    windows = len(bounds) - 1

    def window(index: int) -> tuple[int, int]:
        return int(bounds[index]), int(bounds[index + 1])

    orders = [np.empty(window(w)[1] - window(w)[0], dtype=np.int32) for w in range(windows)]
    in_bins = [np.empty(window(w)[1] - window(w)[0], dtype=np.int32) for w in range(windows)]

    def plan(index: int) -> int:
        first, end = window(index)
        if first == end:
            return 0
        return lib.native_pack_plan(
            unit_lengths.ctypes.data + 4 * first,
            end - first,
            seq_length,
            orders[index].ctypes.data,
            in_bins[index].ctypes.data,
        )

    with ThreadPoolExecutor(max(1, min(workers, windows))) as pool:
        bins = list(pool.map(plan, range(windows)))
        if min(bins) < 0:
            return None
        bin_units = np.concatenate([in_bins[w][: bins[w]] for w in range(windows)])
        ordered = np.concatenate([unit_lengths[window(w)[0] + orders[w]] for w in range(windows) if bins[w]])
        unit_first = np.concatenate(([0], np.cumsum(bin_units, dtype=np.int64)))
        bin_tokens = np.add.reduceat(ordered, unit_first[:-1]).astype(np.int64)
        token_first = np.concatenate(([0], np.cumsum(bin_tokens)))
        rows, ids, lengths = len(bin_units), int(token_first[-1]), len(ordered)
        batch_rows = stock_batch_rows(rows, ids, lengths)
        batches = -(-rows // batch_rows)
        row_cut = np.minimum(np.arange(batches + 1) * batch_rows, rows)
        sizes = [
            (
                int(row_cut[b + 1] - row_cut[b]),
                int(token_first[row_cut[b + 1]] - token_first[row_cut[b]]),
                int(unit_first[row_cut[b + 1]] - unit_first[row_cut[b]]),
            )
            for b in range(batches)
        ]
        headers = [message_header(*size) for size in sizes]
        if None in headers:
            return None
        position, ids_at = offset, np.empty(batches, dtype=np.int64)
        for batch, (size, header) in enumerate(zip(sizes, headers, strict=True)):
            # the small arrays, from this thread: each batch's message header, the offsets of both columns and the lengths
            first, end = int(row_cut[batch]), int(row_cut[batch + 1])
            ids_off, ids_data, len_off, len_data, body_size = body_layout(*size)
            body = position + len(header)
            _write_at(fd, header, position)
            _write_at(fd, (token_first[first : end + 1] - token_first[first]).astype(np.int32), body + ids_off)
            _write_at(fd, (unit_first[first : end + 1] - unit_first[first]).astype(np.int32), body + len_off)
            _write_at(fd, ordered[int(unit_first[first]) : int(unit_first[end])], body + len_data)
            ids_at[batch] = body + ids_data
            position = body + body_size
        batch_of_row = np.arange(rows) // batch_rows
        bin_pos = ids_at[batch_of_row] + (token_first[:-1] - token_first[row_cut[batch_of_row]]) * 4
        bin_first = np.concatenate(([0], np.cumsum(bins, dtype=np.int64)))

        mapping = _map(fd, position)  # the file's pages, filled by the threads: no write call, no staging buffer

        def gather(index: int) -> int:
            first, end = window(index)
            if first == end:
                return 0
            low, high = int(bin_first[index]), int(bin_first[index + 1])
            if mapping is not None:
                lib.native_pack_copy(
                    mapping[1], unit_starts.ctypes.data + 8 * first, unit_lengths.ctypes.data + 4 * first,
                    orders[index].ctypes.data, bin_units[low:high].ctypes.data, high - low, bin_pos[low:high].ctypes.data,
                )  # fmt: skip
                return 0
            return lib.native_pack_write(
                fd, unit_starts.ctypes.data + 8 * first, unit_lengths.ctypes.data + 4 * first, orders[index].ctypes.data,
                bin_units[low:high].ctypes.data, high - low, bin_pos[low:high].ctypes.data,
                int(token_first[high] - token_first[low]),
            )  # fmt: skip

        try:
            if any(code != 0 for code in pool.map(gather, range(windows))):
                return None
        finally:
            if mapping is not None:
                del mapping[2]  # the array that holds the mapping's buffer, so that it can be closed
                mapping[0].close()
    return position
