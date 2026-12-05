"""The Arrow stream cache a local Parquet file loads through: the file decoded once into a directory of Arrow stream
pieces under the datasets cache, keyed by the file's path and stat identity, then mapped back as one
``Dataset``. Pieces are written in parallel, each through a memory map of its exact size."""

import hashlib
import logging
import os
import shutil
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset, concatenate_datasets

from halo.data.pipeline.coordinated_map import datasets_cache_dir
from halo.data.sources import native_parquet
from halo.data.sources.parquet_page_groups import PageGroupReader, Uncovered
from halo.hardware import available_cpu_count

logger = logging.getLogger(__name__)

# The decoded bytes one write holds in memory, a row group at least: a larger file is decoded window by window.
WINDOW_BYTES = 1 << 30


def identity_name(path: str) -> str:
    """The name of ``path``'s decoded copy: its real path and stat identity."""
    stat, real = os.stat(path), os.path.realpath(path)
    identity = (real, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    return hashlib.md5(repr(identity).encode()).hexdigest()


def load_parquet_file(path: str) -> Dataset:
    """``path``'s rows as a ``Dataset``: the table the input overlap decoded natively when it left one, else memory-mapped
    from the cache, which is written first unless a complete one is there."""
    name = identity_name(path)
    decoded = native_parquet.take(name)
    if decoded is not None:  # the input overlap's child decoded the file into a shared arena: no cache was written
        return Dataset(decoded, fingerprint=name)
    os.makedirs(datasets_cache_dir(), exist_ok=True)
    cache = os.path.join(datasets_cache_dir(), f"{name}.arrow-stream")
    reused = os.path.isdir(cache)
    if not reused:
        _publish(path, cache)
    try:
        pieces = [Dataset.from_file(os.path.join(cache, piece)) for piece in sorted(os.listdir(cache))]
    except (pa.ArrowException, ValueError) as error:
        raise OSError(f"Cannot read the Arrow stream cache at {cache}") from error
    if not pieces or (reused and sum(map(len, pieces)) != pq.read_metadata(path).num_rows):
        raise OSError(f"The Arrow stream cache at {cache} is incomplete")
    return pieces[0] if len(pieces) == 1 else concatenate_datasets(pieces)


def _publish(path: str, cache: str) -> None:
    """Writes the pieces into a directory of their own, renamed into place whole: a reader sees all of them or none,
    and a concurrent writer of the same file loses the rename and keeps the winner's pieces."""
    work = f"{cache}.{os.urandom(8).hex()}"
    os.makedirs(work)
    try:
        _write_pieces(path, work, available_cpu_count())
        try:
            os.rename(work, cache)
        except OSError:
            if not os.path.isdir(cache):
                raise
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _write_pieces(path: str, directory: str, threads: int) -> None:
    try:
        with PageGroupReader(path) as reader:
            sizes = [reader.row_group_bytes(index) for index in range(reader.file.num_row_groups)]
            _write_windows(
                directory, reader.schema, (reader.read(window, threads) for window in _windows(sizes)), threads
            )
            return
    except Uncovered as reason:
        logger.info(f"{path} is read row group by row group with pyarrow: {reason}")
        for piece in os.listdir(directory):
            os.unlink(os.path.join(directory, piece))
    file = pq.ParquetFile(path)
    sizes = [file.metadata.row_group(index).total_byte_size for index in range(file.num_row_groups)]
    _write_windows(directory, file.schema_arrow, (file.read_row_groups(window) for window in _windows(sizes)), threads)


def _windows(sizes: Sequence[int]) -> Iterator[list[int]]:
    """Consecutive row groups whose decoded bytes stay within WINDOW_BYTES, one row group at least."""
    window, held = [], 0
    for index, size in enumerate(sizes):
        if window and held + size > WINDOW_BYTES:
            yield window
            window, held = [], 0
        window.append(index)
        held += size
    if window:
        yield window


def _write_windows(directory: str, schema: pa.Schema, tables: Iterator[pa.Table], threads: int) -> None:
    """Each table's record batches, zero-copy at its chunk boundaries, as up to ``threads`` pieces of about equal size
    written in parallel; one empty piece when the file holds no row group."""
    written = 0
    with ThreadPoolExecutor(max(1, threads)) as pool:
        for table in tables:
            runs = _runs(table.to_batches(), max(1, threads))
            names = [os.path.join(directory, f"{written + index:06d}.arrow") for index in range(len(runs))]
            list(pool.map(_write_piece, names, [schema] * len(runs), runs))
            written += len(runs)
    if not written:
        _write_piece(os.path.join(directory, f"{0:06d}.arrow"), schema, [])


def _runs(batches: list[pa.RecordBatch], count: int) -> list[list[pa.RecordBatch]]:
    """``batches`` in order, cut into at most ``count`` runs of about the same bytes; one run for no batch at all."""
    total, runs, run, held = sum(batch.nbytes for batch in batches), [], [], 0
    for batch in batches:
        run.append(batch)
        held += batch.nbytes
        if held * count >= total * (len(runs) + 1):
            runs.append(run)
            run = []
    return [*runs, run] if run or not runs else runs


def _write_piece(path: str, schema: pa.Schema, batches: list[pa.RecordBatch]) -> None:
    """One Arrow stream file, sized by a dry run and written through a memory map of exactly that size."""
    sizer = pa.MockOutputStream()
    with pa.ipc.new_stream(sizer, schema) as writer:
        for batch in batches:
            writer.write_batch(batch)
    with pa.create_memory_map(path, sizer.size()) as sink:
        with pa.ipc.new_stream(sink, schema) as writer:
            for batch in batches:
                writer.write_batch(batch)
        if sink.tell() != sizer.size():
            raise OSError(f"{path} took {sink.tell()} bytes where its dry run counted {sizer.size()}")
