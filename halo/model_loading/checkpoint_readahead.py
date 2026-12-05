"""Reading a checkpoint's weight files into the page cache on a thread while the run does its other startup work, so the
load that follows finds the bytes in memory. It only reads: no byte the load installs, and no tensor, changes."""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Sequence

from huggingface_hub import try_to_load_from_cache

from halo.checkpoint.format import SAFETENSORS_INDEX_FILE, SAFETENSORS_WEIGHTS_FILE
from halo.checkpoint.reading import resolve_checkpoint_weights
from halo.env import env_flag
from halo.runtime.ranks import get_local_rank, get_local_world_size

logger = logging.getLogger(__name__)

READAHEAD_ENV = "HALO_LOAD_READAHEAD"
_CHUNK = 8 << 20
# Of MemAvailable, what the weight files may take, so the sweep never evicts the pages it just read.
_MEM_SHARE = 0.8
# Plain reads: one posix_fadvise(WILLNEED) call reads one device readahead window (128 KiB) however long its range.
_JOIN_SECONDS = 30.0


class CheckpointReadahead:
    """A running sweep over this rank's share of the weight files; :meth:`stop` ends it and waits for the thread."""

    def __init__(self, paths: Sequence[str], part: int, parts: int) -> None:
        self._paths, self._part, self._parts = list(paths), part, parts
        self._stopped = threading.Event()
        self.bytes_read = 0
        self.failure: Exception | None = None
        self._thread = threading.Thread(target=self._run, name="halo-checkpoint-readahead", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        """End the sweep (it exits within one chunk read) and report what it read. A sweep that failed says so here."""
        self._stopped.set()
        self._thread.join(_JOIN_SECONDS)
        if self._thread.is_alive():
            logger.warning("Checkpoint readahead did not stop within %.0fs; it only reads.", _JOIN_SECONDS)
        elif self.failure is not None:
            logger.warning(
                "Checkpoint readahead ended early (%s: %s); the load read the rest itself.",
                type(self.failure).__name__,
                self.failure,
            )
        else:
            logger.info("Checkpoint readahead read %.2f GiB before the load.", self.bytes_read / 2**30)

    def _run(self) -> None:
        buffer = bytearray(_CHUNK)
        try:
            for path in self._paths:
                fd = os.open(path, os.O_RDONLY)
                try:
                    span = -(-os.fstat(fd).st_size // self._parts // _CHUNK) * _CHUNK
                    offset, end = self._part * span, (self._part + 1) * span
                    while offset < end and not self._stopped.is_set():
                        count = os.preadv(fd, [buffer], offset)
                        if count <= 0:
                            break
                        offset += count
                        self.bytes_read += count
                finally:
                    os.close(fd)
                if self._stopped.is_set():
                    return
        except Exception as exc:  # reported by stop(); the load reads whatever the sweep did not
            self.failure = exc


def _mem_available_bytes() -> int | None:
    try:
        with open("/proc/meminfo") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    return None


def cached_weight_files(model_name_or_path: str, revision: str | None) -> list[str]:
    """The weight files of a local directory, or of the Hub snapshot this host's cache already holds, in index order.
    Empty when there are none to read yet (the load fetches them), which is no error here."""
    if os.path.isdir(model_name_or_path):
        snapshot = model_name_or_path
    else:
        snapshot = None
        for name in (SAFETENSORS_INDEX_FILE, SAFETENSORS_WEIGHTS_FILE):
            cached = try_to_load_from_cache(model_name_or_path, name, revision=revision)
            if isinstance(cached, str):
                snapshot = os.path.dirname(cached)
                break
        if snapshot is None:
            return []
    layout = resolve_checkpoint_weights(snapshot)
    names = (*layout.shard_files, *((layout.legacy_bin,) if layout.legacy_bin is not None else ()))
    return [path for name in names if os.path.isfile(path := os.path.join(snapshot, name))]


def start_checkpoint_readahead(model_name_or_path: str, revision: str | None) -> CheckpointReadahead | None:
    """Start reading this rank's share of the checkpoint (1/n of every file for the node's n ranks, so the node reads
    each byte once). None when ``HALO_LOAD_READAHEAD=0``, when no weight file is on this host yet, or when the files
    would not fit in free memory; each of the last two says so in the log."""
    if not env_flag(READAHEAD_ENV, True):
        return None
    paths = cached_weight_files(model_name_or_path, revision)
    if not paths:
        logger.info(
            "Checkpoint readahead: no weight file of %s on this host yet; the load fetches them.", model_name_or_path
        )
        return None
    size, free = sum(os.path.getsize(path) for path in paths), _mem_available_bytes()
    if free is None or size > free * _MEM_SHARE:
        logger.info("Checkpoint readahead skipped: %d bytes of weights against %s bytes of free memory.", size, free)
        return None
    local_world = max(get_local_world_size(), 1)
    sweep = CheckpointReadahead(paths, get_local_rank() % local_world, local_world)
    sweep.start()
    return sweep
