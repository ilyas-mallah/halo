"""Packs a tokenized split and writes its artifact in one pass: each pack window writes its Arrow record batch at its
place in the stream, in place of the map's cache files, their join and ``save_to_disk``. Any refusal leaves the caller
to the stock pack and save, the output removed first."""

import contextlib
import ctypes
import json
import logging
import mmap
import multiprocessing
import os
import shutil
import signal
import sys
import threading
import time
import traceback
import zlib
from collections.abc import Callable

import numpy as np
import pyarrow as pa
from datasets import Dataset, DatasetInfo, Features
from datasets.arrow_writer import ArrowWriter
from datasets.fingerprint import Hasher
from datasets.table import MemoryMappedTable
from datasets.utils.py_utils import asdict

from halo.data.pipeline.coordinated_map import _TRL_PACKERS, PACK_BATCH_ROWS, _pack_window
from halo.env import env_flag
from halo.runtime.ranks import get_global_rank

logger = logging.getLogger(__name__)

SWITCH = "HALO_DIRECT_ARTIFACT"
DATA_FILE = "data-00000-of-00001.arrow"
_STATE_KEYS = ("_fingerprint", "_format_columns", "_format_kwargs", "_format_type", "_output_all_columns")
# What ``pa.RecordBatchStreamWriter.close`` ends a stream with: the continuation marker and a zero metadata length.
_END_OF_STREAM = b"\xff\xff\xff\xff\x00\x00\x00\x00"
_PROBE_ROWS = 8
_SLOT_WORDS = 4  # the next window to claim, the abort flag, the workers done, the checksum of the schema


class DirectArtifactRefused(Exception):
    """The one pass cannot write this split; the stock pack and save can."""


def enabled() -> bool:
    return env_flag(SWITCH, True)


def _write_all(fd: int, buffer, offset: int) -> None:
    view = memoryview(buffer).cast("B")
    while len(view):
        written = os.pwrite(fd, view, offset)
        view, offset = view[written:], offset + written


def _stream_head(features: Features) -> bytes:
    """The schema message of the stream ``save_to_disk`` writes for ``features``: its writer, closed over no row, less
    the end of stream marker."""
    sink = pa.BufferOutputStream()
    ArrowWriter(features=features, stream=sink).finalize(close_stream=False)
    head = sink.getvalue().to_pybytes()
    if not head.endswith(_END_OF_STREAM):
        raise DirectArtifactRefused("the schema stream does not end in the end of stream marker")
    return head[: -len(_END_OF_STREAM)]


class _Shared:
    """Words every process reads and writes through one anonymous shared mapping: the window counter, the abort flag,
    the count of workers done and for each window the end of its messages in the file, plus one so that zero means not yet. Each is one aligned
    eight byte store, which no reader sees half written."""

    def __init__(self, windows: int) -> None:
        self._map = mmap.mmap(-1, 8 * (_SLOT_WORDS + windows + 1))
        words = np.frombuffer(self._map, dtype=np.int64)
        self.control = words[:_SLOT_WORDS]
        self.ends = words[_SLOT_WORDS:]  # [0] ends the head, [w + 1] ends window w

    def close(self) -> None:
        self.control = self.ends = None
        self._map.close()


def _serialize(table: pa.Table, schema: pa.Schema) -> list[pa.Buffer]:
    """The IPC messages of ``table``'s rows, one batch when its columns hold one chunk, each batch padded to eight
    bytes as the stream writer pads it."""
    if not table.schema.equals(schema):
        raise DirectArtifactRefused(f"a window packed to {table.schema}, not {schema}")
    return [batch.serialize() for batch in table.combine_chunks().to_batches() if batch.num_rows]


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _await_end(shared: _Shared, window: int, root: int) -> int:
    """The file offset the window before ``window`` ends at, once it is known."""
    spins = 0
    while True:
        end = int(shared.ends[window])
        if end:
            return end - 1
        if shared.control[1] or (spins % 1024 == 1023 and not _alive(root)):
            raise DirectArtifactRefused("another worker or the root stopped")
        spins += 1
        time.sleep(0 if spins < 50 else 0.0001)


def _worker(
    shared: _Shared,
    claim: "multiprocessing.synchronize.Lock",
    windows: int,
    pack_window: Callable[[int], pa.Table],
    schema: pa.Schema,
    fd: int,
    root: int,
) -> None:
    while True:
        with claim:
            window = int(shared.control[0])
            shared.control[0] = window + 1
        if window >= windows or shared.control[1]:
            return
        messages = _serialize(pack_window(window), schema)
        size = sum(message.size for message in messages)
        start = _await_end(shared, window, root)
        shared.ends[window + 1] = start + size + 1
        for message in messages:
            _write_all(fd, message, start)
            start += message.size


class _Pool:
    """The workers as a tree of forks. Forking from a process that holds a bake's memory copies its page tables, about
    30 ms each on a 1.7 GB heap, so sixteen forks in a row would put the last worker 0.5 s into the stage. Each worker
    forks its share of the others before it works: a process of ``share`` workers forks one of half its share and keeps
    the rest, and so on down, so that the last starts after about log2 of the count in forks. ``work(index)`` is run
    once in each worker, the indices 0 to ``workers - 1`` each given to one."""

    def __init__(self, shared: _Shared, work: Callable[[int], None]) -> None:
        self.shared, self.work = shared, work
        self.children: list[int] = []
        self.claim = multiprocessing.get_context("fork").Lock()
        self.root = os.getpid()

    def start(self, workers: int) -> None:
        """The root's children, whose shares add to ``workers``: half of it, half of the rest, down to one."""
        sys.stdout.flush()
        sys.stderr.flush()
        first, rest = 0, workers
        while rest:
            share = (rest + 1) // 2
            self.children.append(self._fork(share, first))
            first, rest = first + share, rest - share

    def _fork(self, share: int, first: int) -> int:
        pid = os.fork()
        if pid == 0:
            self._run(share, first)
        return pid

    def _run(self, share: int, first: int) -> None:
        """In a forked child, never returns: forks its share, works, then waits for the processes it forked."""
        status, children = 0, []
        try:
            with contextlib.suppress(Exception):  # the kernel stops the tree whatever happens to its root
                ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
            signal.signal(signal.SIGINT, signal.SIG_DFL)
            while share > 1:
                half = share // 2
                children.append(self._fork(half, first + share - half))
                share -= half
            self.work(first)
            with self.claim:
                self.shared.control[2] += 1
        except DirectArtifactRefused:
            status = 2
        except BaseException:
            traceback.print_exc()
            status = 1
        if status:
            self.shared.control[1] = 1
        status |= self.wait(children)
        with contextlib.suppress(Exception):
            sys.stderr.flush()
        os._exit(status)

    def await_done(self, workers: int) -> bool:
        """True once ``workers`` have counted themselves done, False when one failed or a child was killed."""
        shared = self.shared
        while not shared.control[1]:
            if shared.control[2] >= workers:
                return True
            for pid in list(self.children):
                done, code = os.waitpid(pid, os.WNOHANG)
                if done:
                    self.children.remove(pid)
                    if code:  # killed from outside, so it stopped nothing itself
                        shared.control[1] = 1
            time.sleep(0.0005)
        return False

    def wait(self, children: list[int]) -> int:
        """Waits for ``children``, each by its own pid (the process that builds the encoder ahead is not ours to reap);
        non zero when one failed, and a dead worker stops the ones waiting on its window."""
        failed = 0
        while children:
            for pid in list(children):
                done, code = os.waitpid(pid, os.WNOHANG)
                if done:
                    children.remove(pid)
                    if code:
                        failed = 1
                        self.shared.control[1] = 1
            if children:
                time.sleep(0.001)
        return failed


def _reap(children: list[int]) -> None:
    """Waits for processes still tearing down their copy of the bake's memory, a tenth of a second for the tree."""
    for pid in children:
        with contextlib.suppress(ChildProcessError):
            os.waitpid(pid, 0)


def _run_workers(workers: int, windows: int, pack_window, schema: pa.Schema, fd: int, shared: _Shared) -> None:
    """Returns when every worker has written its last window, not when the last has exited: a process that held two
    gigabytes takes tens of milliseconds to unmap them, which a thread reaps behind the caller."""
    pool = _Pool(shared, lambda _: _worker(shared, pool.claim, windows, pack_window, schema, fd, pool.root))
    _run_pool(pool, workers)


def _run_pool(pool: _Pool, workers: int) -> None:
    complete = False
    try:
        pool.start(workers)
        complete = pool.await_done(workers)
    except BaseException:
        pool.shared.control[1] = 1
        raise
    finally:
        if complete:
            threading.Thread(target=_reap, args=(list(pool.children),), daemon=True).start()
        else:
            for pid in pool.children:
                with contextlib.suppress(ChildProcessError, ProcessLookupError):
                    os.kill(pid, signal.SIGKILL)
                    os.waitpid(pid, 0)
    if not complete:
        raise DirectArtifactRefused("a pack worker failed")


def _save_sidecars(split_dir: str, dataset: Dataset) -> None:
    """``state.json`` and ``dataset_info.json`` as ``Dataset.save_to_disk`` writes them for one shard."""
    state = {key: dataset.__dict__[key] for key in _STATE_KEYS}
    state["_split"] = str(dataset.split) if dataset.split is not None else dataset.split
    state["_data_files"] = [{"filename": DATA_FILE}]
    with open(os.path.join(split_dir, "state.json"), "w", encoding="utf-8") as handle:
        json.dump(state, handle, indent=2, sort_keys=True)
    info = asdict(dataset._info)
    with open(os.path.join(split_dir, "dataset_info.json"), "w", encoding="utf-8") as handle:
        json.dump({key: info[key] for key in sorted(info)}, handle, indent=2)


def pack_into_artifact(
    dataset: Dataset, output_dir: str, *, seq_length: int, strategy: str, split: str, num_proc: int
) -> Dataset:
    """Pack ``dataset`` and write ``output_dir`` as ``DatasetDict({split: packed}).save_to_disk(output_dir)`` would, the
    stock pack's rows. Returns the written split, loaded from the file. Raises :class:`DirectArtifactRefused`, the
    output removed, when the stock pack must do it.

    One process per CPU packs windows in order of claim. A window's place is the end of the window before it, known
    once that window has serialized, so each waits for one serialization and never for a write. TRL packs each
    1000-row window alone, as :func:`halo.data.pipeline.coordinated_map.coordinated_pack` does, so the rows, their
    order and the schema equal the stock pack's. Only the record batch boundary differs: one per window, where
    ``save_to_disk`` cuts 1000 packed rows. A reader sees the same table."""
    if strategy not in _TRL_PACKERS:
        raise ValueError(f"Invalid packing strategy {strategy!r}: TRL packs with one of {sorted(_TRL_PACKERS)}.")
    if not len(dataset):
        raise ValueError(f"Cannot pack the {split} split: it has no rows.")
    documents = dataset.remove_columns("attention_mask") if "attention_mask" in dataset.column_names else dataset
    rows = documents.with_format("arrow")
    windows = -(-len(documents) // PACK_BATCH_ROWS)
    workers = max(1, min(num_proc, windows))

    def pack_window(window: int) -> pa.Table:
        start = window * PACK_BATCH_ROWS
        return _pack_window(rows[start : start + PACK_BATCH_ROWS], seq_length, strategy)

    probe = _pack_window(rows[:_PROBE_ROWS], seq_length, strategy)
    features = Features.from_arrow_schema(probe.schema)
    if not features.arrow_schema.equals(probe.schema):
        raise DirectArtifactRefused(f"the packed schema {probe.schema} does not round trip through the features")
    schema = features.arrow_schema
    head = _stream_head(features)

    operation = f"packing the {split} split"
    label = f"[{operation}] Main (rank {get_global_rank()})"
    logger.info(f"{label}...")
    split_dir = os.path.join(output_dir, split)
    data_path = os.path.join(split_dir, DATA_FILE)
    fd = -1
    shared = None
    try:
        os.makedirs(split_dir)
        fd = os.open(data_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        _write_all(fd, head, 0)
        shared = _Shared(windows)
        shared.ends[0] = len(head) + 1
        # Idle Arrow arena pages would make each fork copy memory it never touches.
        pa.default_memory_pool().release_unused()
        _run_workers(workers, windows, pack_window, schema, fd, shared)
        end = int(shared.ends[windows]) - 1
        _write_all(fd, _END_OF_STREAM, end)
        os.close(fd)
        fd = -1
        table = MemoryMappedTable.from_file(data_path)
        if not table.num_rows:
            raise DirectArtifactRefused("the pack left no row")
    except BaseException:
        if fd >= 0:
            os.close(fd)
        shutil.rmtree(split_dir, ignore_errors=True)
        raise
    finally:
        if shared is not None:
            shared.close()
    info = documents._info.copy()
    info.features = features
    fingerprint = Hasher.hash((documents._fingerprint, strategy, seq_length, split, "direct-artifact-1"))
    packed = Dataset(table, info=info, split=documents.split, fingerprint=fingerprint)
    # The input's format, its format columns joined by the ones the packer added, as ``coordinated_pack`` restores it.
    source_format = documents.format
    added = [name for name in packed.column_names if name not in documents.column_names]
    packed = packed.with_format(
        source_format["type"],
        columns=source_format["columns"] + added,
        output_all_columns=source_format["output_all_columns"],
        **source_format["format_kwargs"],
    )
    _save_sidecars(split_dir, packed)
    with open(os.path.join(output_dir, "dataset_dict.json"), "w", encoding="utf-8") as handle:
        json.dump({"splits": [split]}, handle)
    logger.info(f"{label} completed")
    return packed


def holds(output_dir: str, split: str) -> bool:
    """Whether :func:`pages_into_artifact` or :func:`pack_into_artifact` left ``split`` complete in ``output_dir``."""
    return os.path.isfile(os.path.join(output_dir, split, "state.json")) and os.path.isfile(
        os.path.join(output_dir, "dataset_dict.json")
    )


def pages_into_artifact(
    run: Callable[[dict], pa.Table],
    works: list[dict],
    beside: Callable[[], bool] | None,
    output_dir: str,
    *,
    split: str,
    key: str,
    operation: str,
) -> Dataset:
    """The page map's rows, written as ``DatasetDict({split: rows}).save_to_disk(output_dir)`` would: each of the
    ``works`` runs ``run`` in a forked worker, as the page map's shard writers do, and writes its table at the end of
    the one before it in the artifact's Arrow stream. No shard file, no join and no ``save_to_disk`` copy are left.
    The workers are forked by a child that holds the tree's root, so that ``beside`` runs here while they work; False
    from it, or a failed worker, removes the output and raises :class:`DirectArtifactRefused`."""
    count = len(works)
    split_dir = os.path.join(output_dir, split)
    data_path = os.path.join(split_dir, DATA_FILE)
    label = f"[{operation}] Main (rank {get_global_rank()})"
    logger.info(f"{label}...")
    os.makedirs(split_dir)
    fd = os.open(data_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    shared = _Shared(count)
    pid = -1
    try:

        def work(index: int) -> None:
            table = run({name: [value] for name, value in works[index].items()})
            features = Features.from_arrow_schema(table.schema)
            if not features.arrow_schema.equals(table.schema):
                raise DirectArtifactRefused(
                    f"the rows' schema {table.schema} does not round trip through the features"
                )
            checksum = zlib.crc32(table.schema.remove_metadata().serialize().to_pybytes()) + 1
            messages = _serialize(table, table.schema)
            size = sum(message.size for message in messages)
            if index == 0:
                head = _stream_head(features)
                _write_all(fd, head, 0)
                shared.control[3] = checksum
                start = len(head)
            else:
                start = _await_end(shared, index, pool.root)
                if shared.control[3] != checksum:
                    raise DirectArtifactRefused("the workers' tables have different schemas")
            shared.ends[index + 1] = start + size + 1
            for message in messages:
                _write_all(fd, message, start)
                start += message.size

        pool = _Pool(shared, work)
        sys.stdout.flush()
        sys.stderr.flush()
        if not (pid := os.fork()):
            status = 1
            try:
                pool.root = os.getpid()
                with contextlib.suppress(Exception):
                    ctypes.CDLL(None).prctl(1, signal.SIGKILL)
                pool.start(count)
                status = 0 if pool.await_done(count) else 1
            except BaseException:
                traceback.print_exc()
            finally:  # the workers are done, or stopped by the kernel with their root
                os._exit(status)
        try:
            kept = beside is None or beside()
        except BaseException:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            pid = -1
            raise
        if not kept:
            os.kill(pid, signal.SIGKILL)
        failed = os.waitpid(pid, 0)[1]
        pid = -1
        if failed or not kept:
            raise DirectArtifactRefused(
                "a page worker failed" if kept else "the check that ran beside the map refused it"
            )
        _write_all(fd, _END_OF_STREAM, int(shared.ends[count]) - 1)
        os.close(fd)
        fd = -1
        table = MemoryMappedTable.from_file(data_path)
        if not table.num_rows:
            raise DirectArtifactRefused("the pages gave no row")
    except BaseException:
        if fd >= 0:
            os.close(fd)
        shutil.rmtree(split_dir, ignore_errors=True)
        raise
    finally:
        shared.close()
    features = Features.from_arrow_schema(table.schema)
    packed = Dataset(
        table, info=DatasetInfo(features=features), fingerprint=Hasher.hash((key, split, "direct-pages-1"))
    ).with_format(columns=table.column_names)
    _save_sidecars(split_dir, packed)
    with open(os.path.join(output_dir, "dataset_dict.json"), "w", encoding="utf-8") as handle:
        json.dump({"splits": [split]}, handle)
    logger.info(f"{label} completed")
    return packed
