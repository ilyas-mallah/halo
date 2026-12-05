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
import time
from collections.abc import Callable
from multiprocessing import get_context
from pathlib import Path
from subprocess import DEVNULL, PIPE, Popen, TimeoutExpired

from halo.env import env_str

_REPO = Path(__file__).resolve().parents[3]
_BUILD_S = 120  # a cold build takes 0.3 to 2.5 s on dev
_POLL_S = 0.02  # how often a build looks for a helper that failed
_MANIFEST = "manifest.sha256"  # the published files and their digests, one "<sha256>  <name>" line each


def _run_extras(send, extras: Callable[[Path], list[Path]], library: Path) -> None:
    """The helper process: ``extras``' files, or the error that stopped it, sent back whole."""
    try:
        send.send((True, extras(library)))
    except BaseException as error:  # the build that started this helper reports it
        send.send((False, f"{type(error).__name__}: {error}"))
    finally:
        send.close()


def _received(receive) -> list[Path]:
    """What the helper sent: its files, or an OSError naming what stopped it."""
    made, written = receive.recv()
    if not made:
        raise OSError(written)
    return written


def build_library(
    source: Path,
    flags: tuple,
    scratch: Path | None = None,
    extras: Callable[[Path], list[Path]] | None = None,
    on_built: Callable[[Path], None] | None = None,
) -> Path | None:
    """``source`` built once per source and flags into ``scratch``, else an absolute ``HALO_SCRATCH``, else the temp dir,
    load tested and published with the files ``extras`` writes. None, announced, means the stock path.

    ``extras`` runs in a process of its own while the compiler runs. ``on_built`` is called with the library as soon
    as the compiler is done, while ``extras`` still runs, and only for a library built in this call: what it does with
    the library stays off the path to publication. An error in ``on_built`` is left to its caller."""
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
        cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        command = [cc or "cc", *flags, "-o", work / library.name, source]
        # Its own process group, so a timeout also stops the compiler's children (cc1, as, ld).
        helper = receive = made = None
        with Popen(command, stdout=DEVNULL, stderr=PIPE, text=True, start_new_session=True) as built:
            try:
                written = []
                if extras:  # made beside the compiler, and beside what ``on_built`` does with its library
                    try:
                        receive, send = (context := get_context("fork")).Pipe(duplex=False)
                        arguments = (send, extras, work / library.name)
                        helper = context.Process(target=_run_extras, args=arguments, daemon=True)
                        helper.start()
                        send.close()
                    except Exception:  # a process that may start no other makes them itself, before the compiler ends
                        helper = receive = None
                        written = extras(work / library.name)
                deadline = time.monotonic() + _BUILD_S
                while True:  # a helper that fails ends the compiler at once
                    try:
                        errors = built.communicate(timeout=_POLL_S)[1]
                        break
                    except TimeoutExpired:
                        if time.monotonic() > deadline:
                            raise
                        if receive is not None and made is None and receive.poll():
                            made = _received(receive)
            except BaseException:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(built.pid, signal.SIGKILL)
                if helper is not None:
                    helper.terminate()
                raise
        if built.returncode:
            if helper is not None:
                helper.terminate()
            raise OSError(f"{Path(cc or 'cc').name} exited {built.returncode}: {' '.join(errors.split())[-300:]}")
        load_library(work / library.name)
        if on_built is not None:
            on_built(work / library.name)
        if helper is not None:
            if made is None:
                if not receive.poll(max(0.0, deadline - time.monotonic())):
                    helper.terminate()
                    raise TimeoutError(f"the files built beside {library.name} took over {_BUILD_S} seconds")
                made = _received(receive)
            helper.join()
            written = made
        _publish(work, root, [work / library.name, *written])
    except Exception as error:  # anything at all ends in the stock path
        report_unavailable(key, f"{type(error).__name__}: {error}")
        return None
    finally:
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
