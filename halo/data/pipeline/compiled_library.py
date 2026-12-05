"""The C parts of the data pipeline, each built from its source with the system C compiler (no download) into a
scratch directory outside the repo, once per source and flags. Every build prints one status line, compiled or stock."""

import contextlib
import ctypes
import functools
import hashlib
import json
import os
import shutil
import signal
import sys
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from subprocess import DEVNULL, PIPE, Popen

from halo.env import env_str

_REPO = Path(__file__).resolve().parents[3]
_BUILD_S = 120  # a cold build takes 0.3 to 2.5 s on dev
_MANIFEST = "manifest.sha256"  # the published files and their digests, one "<sha256>  <name>" line each
_groups: list[int] = []  # the compiler process groups a build in this process runs, so a stop ends them
_works: list[Path] = []  # the scratch folders a build in this process fills, removed by a stop
_before: list = []  # the SIGTERM disposition a running build replaced, given back when it ends


def _stop(signum, frame) -> None:
    """A SIGTERM while a build runs kills its compilers, in their own groups, then goes on to what the process had."""
    for group in _groups:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(group, signal.SIGKILL)
    for work in _works:
        shutil.rmtree(work, ignore_errors=True)
    signal.signal(signal.SIGTERM, _before.pop() if _before else signal.SIG_DFL)
    os.kill(os.getpid(), signal.SIGTERM)


def build_library(
    source: Path, flags: tuple, scratch: Path | None = None, extras: Callable[[Path], list[Path]] | None = None
) -> Path | None:
    """``source`` built once per source and flags into ``scratch``, else an absolute ``HALO_SCRATCH``, else the temp dir,
    load tested and published with the files ``extras`` writes. None, announced, means the stock path."""
    key, named = source.stem, source.read_bytes() + " ".join(flags).encode()
    configured = Path(env_str("HALO_SCRATCH") or "")
    chosen = scratch or (configured if configured.is_absolute() else Path(tempfile.gettempdir())) / "halo-compiled"
    root = chosen.resolve() / f"{key}-{hashlib.sha256(named).hexdigest()[:16]}"
    library, work = root / f"{key}.so", root.with_name(f"{root.name}.work-{os.getpid()}")
    try:
        if _complete(root):
            load_library(library)
            announce(key, {"mode": "compiled", "reason": "reused", "artifact": str(library)})
            return library
        if _REPO in (root, *root.parents):
            raise ValueError("the scratch directory must be outside the repo tree")
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        _works.append(work)
        cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        command = [cc or "cc", *flags, "-o", work / library.name, source]
        if threading.current_thread() is threading.main_thread():  # only the main thread takes a handler
            _before.append(signal.signal(signal.SIGTERM, _stop))  # a stop reaches the compiler this build runs
        # Its own process group, so a timeout also stops the compiler's children (cc1, as, ld).
        with Popen(command, stdout=DEVNULL, stderr=PIPE, text=True, start_new_session=True) as built:
            _groups.append(built.pid)
            try:
                written = extras(work / library.name) if extras else []  # made while the compiler runs
                errors = built.communicate(timeout=_BUILD_S)[1]
            except BaseException:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(built.pid, signal.SIGKILL)
                raise
        if built.returncode:
            raise OSError(f"{Path(cc or 'cc').name} exited {built.returncode}: {' '.join(errors.split())[-300:]}")
        load_library(work / library.name)
        _publish(work, root, [work / library.name, *written])
    except Exception as error:  # anything at all ends in the stock path
        report_unavailable(key, f"{type(error).__name__}: {error}")
        return None
    finally:
        _groups.clear()
        _works.clear()
        if _before:  # the application's own SIGTERM handler comes back once the compilers are gone
            signal.signal(signal.SIGTERM, _before.pop())
        shutil.rmtree(work, ignore_errors=True)
    announce(key, {"mode": "compiled", "reason": "built", "artifact": str(library)})
    return library


def _publish(work: Path, root: Path, files: list[Path]) -> None:
    (work / _MANIFEST).write_text(_manifest(files))
    try:
        os.replace(work, root)  # one rename; an existing folder refuses it
    except OSError:
        if _complete(root):  # a racing publisher renamed the same build first
            return
        shutil.rmtree(root, ignore_errors=True)  # a damaged folder is replaced
        os.replace(work, root)


def _manifest(files: list[Path]) -> str:
    return "".join(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n" for path in files)


def _complete(root: Path) -> bool:
    """The folder holds every file it was published with, unchanged, so other bytes under the same names rebuild."""
    try:
        listed = (root / _MANIFEST).read_text()
        return bool(listed) and listed == _manifest([root / line.split("  ", 1)[1] for line in listed.splitlines()])
    except (OSError, ValueError, IndexError):
        return False


def load_library(path: Path) -> ctypes.CDLL:
    """The library at ``path``, or the same bytes through an anonymous file when its mount is noexec. That file stays
    open: the loader knows a library by its path, so a reused fd number would return the earlier library."""
    try:
        return ctypes.CDLL(str(path))
    except OSError:
        if not hasattr(os, "memfd_create"):
            raise
    fd = os.memfd_create(path.name, os.MFD_CLOEXEC)
    try:
        os.write(fd, path.read_bytes())
        return ctypes.CDLL(f"/proc/self/fd/{fd}")
    except BaseException:
        os.close(fd)
        raise


@functools.lru_cache(maxsize=16)
def report_unavailable(key: str, reason: str) -> None:
    announce(key, {"mode": "stock fallback", "reason": reason})


def announce(key: str, record: dict) -> None:
    # One HALO_COMPILED_STATUS line per library from every process that asks for it, compiled or stock.
    line = f"HALO_COMPILED_STATUS {json.dumps({'key': key, **record}, sort_keys=True)}"
    if record["mode"] != "compiled":
        line = f"WARNING {key} fell back to the STOCK path ({record['reason']}). {line}"
    sys.stderr.write(line + "\n")
