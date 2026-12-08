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
import time
from collections.abc import Callable, Sequence
from multiprocessing import get_context
from pathlib import Path
from subprocess import DEVNULL, PIPE, Popen, TimeoutExpired

from halo.env import env_str

_REPO = Path(__file__).resolve().parents[3]
_BUILD_S = 120  # a cold build takes 0.3 to 2.5 s on a CPU host
_POLL_S = 0.02  # how often a build looks for a helper that failed
_IDLE_S = 0.002  # how often it looks at the compilers when it has no helper to watch
_MANIFEST = "manifest.sha256"  # the published files and their digests, one "<sha256>  <name>" line each
_groups: list[int] = []  # the compiler process groups a build in this process runs, so a stop ends them
_works: list[Path] = []  # the scratch folders a build in this process fills, removed by a stop
_before: list = []  # the SIGTERM disposition a running build replaced, given back when it ends


def _stop(signum, frame) -> None:
    """A SIGTERM while a build runs kills its compilers, in their own groups, then goes on to what the process had."""
    for group in _groups:  # a compiler or linker is its own group; the helper is one process
        with contextlib.suppress(ProcessLookupError):
            os.killpg(group, signal.SIGKILL)
        with contextlib.suppress(ProcessLookupError):
            os.kill(group, signal.SIGKILL)
    for work in _works:
        shutil.rmtree(work, ignore_errors=True)
    signal.signal(signal.SIGTERM, _before.pop() if _before else signal.SIG_DFL)
    os.kill(os.getpid(), signal.SIGTERM)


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


def library_name(sources: Sequence[Path], flags: tuple, depends: Sequence[Path] = ()) -> str:
    """The folder a build of these sources and flags is published under, and the name of its committed copy."""
    texts = b"".join(path.read_bytes() for path in (*sources, *depends))
    digest = hashlib.sha256(texts + " ".join((*flags[0], "|", *flags[1])).encode()).hexdigest()
    return f"{sources[0].stem}-{digest[:16]}"


def build_library(
    sources: Sequence[Path],
    flags: tuple,
    scratch: Path | None = None,
    extras: Callable[[Path], list[Path]] | None = None,
    early: tuple[Path, Callable[[Path], None]] | None = None,
    depends: Sequence[Path] = (),
    shipped: tuple[Path, Callable[[], bool]] | None = None,
) -> Path | None:
    """``sources`` built once per source and flags (``(compile flags, link flags)``) into ``scratch``, else an
    absolute ``HALO_SCRATCH``, else the temp dir, load tested and published with the files ``extras`` writes. None,
    announced, means the stock path. The library is named after the first source.

    Every unit compiles in a process of its own and ``extras`` runs in a forked helper, all at once. ``early`` is one
    of the ``sources`` and a function: the moment that unit's object is done it is linked alone and the function gets
    that small library, in the build's own process beside the compilers still running (only for a library built in
    this call; an error in it is left to its caller). ``depends`` are the headers the units include. ``shipped`` is a
    folder and a check: a library committed there under the name this build would publish (same sources and flags) is
    loaded instead of built when the check, which says whether its companion files are in place, passes. One that does
    not load (another architecture or C library) is said so on stderr and the build runs here as without it."""
    compile_flags, link_flags = flags
    key = sources[0].stem
    name = library_name(sources, flags, depends)
    configured = Path(env_str("HALO_SCRATCH") or "")
    chosen = scratch or (configured if configured.is_absolute() else Path(tempfile.gettempdir())) / "halo-compiled"
    root = chosen.resolve() / name
    library, work = root / f"{key}.so", root.with_name(f"{root.name}.work-{os.getpid()}")
    running: dict[Path, Popen] = {}
    helper = receive = None
    try:
        if _complete(root):
            load_library(library)
            announce(key, {"mode": "compiled", "reason": "reused", "artifact": str(library)})
            return library
        if shipped is not None and (found := _shipped(key, shipped, root.name, early)) is not None:
            return found
        if _REPO in (root, *root.parents):
            raise ValueError("the scratch directory must be outside the repo tree")
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        _works.append(work)
        cc = Path(os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang") or "cc")
        objects = {path: work / f"{path.stem}.o" for path in sources}
        deadline = time.monotonic() + _BUILD_S
        if threading.current_thread() is threading.main_thread():  # only the main thread takes a handler
            _before.append(signal.signal(signal.SIGTERM, _stop))  # a stop reaches the compilers this build runs
        for path, target in objects.items():  # each in its own process group, so a stop also reaches cc1 and as
            command = [cc, *compile_flags, "-c", "-o", target, path]
            running[path] = process = Popen(command, stdout=DEVNULL, stderr=PIPE, text=True, start_new_session=True)
            _groups.append(process.pid)
        written, made = [], None
        if extras:  # made beside the compilers
            try:
                receive, send = (context := get_context("fork")).Pipe(duplex=False)
                arguments = (send, extras, work / library.name)
                helper = context.Process(target=_run_extras, args=arguments)  # not a daemon: it forks shards
                helper.start()
                _groups.append(helper.pid)
                send.close()
            except Exception:  # a process that may start no other makes them itself, while the compilers run
                helper = receive = None
                written = extras(work / library.name)
        waiting, errors = dict(running), {}
        while waiting:  # a helper that fails ends the compilers at once
            for path, process in list(waiting.items()):
                if process.poll() is None:
                    continue
                del waiting[path]
                errors[path] = process.stderr.read()
                if process.returncode:
                    raise OSError(f"{cc.name} exited {process.returncode}: {' '.join(errors[path].split())[-300:]}")
                if early is not None and path == early[0]:
                    alone = work / f"{path.stem}-alone.so"
                    _link(cc, link_flags, alone, [objects[path]], deadline)
                    early[1](alone)
            if waiting:
                if time.monotonic() > deadline:
                    raise TimeoutExpired(cc.name, _BUILD_S)
                if receive is not None and made is None:
                    if receive.poll(_POLL_S):
                        made = _received(receive)
                else:
                    time.sleep(_IDLE_S)  # nothing else to watch: do not spin a core while the compilers run
        _link(cc, link_flags, work / library.name, list(objects.values()), deadline)
        load_library(work / library.name)
        if helper is not None:
            if made is None:
                if not receive.poll(max(0.0, deadline - time.monotonic())):
                    raise TimeoutError(f"the files built beside {library.name} took over {_BUILD_S} seconds")
                made = _received(receive)
            helper.join()
            written = made
        _publish(work, root, [work / library.name, *written])
    except Exception as error:  # anything at all ends in the stock path
        for process in running.values():
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
        if helper is not None:
            helper.terminate()
        report_unavailable(key, f"{type(error).__name__}: {error}")
        return None
    finally:
        for process in running.values():
            process.wait()
            process.stderr.close()
        _groups.clear()
        _works.clear()
        if _before:  # the application's own SIGTERM handler comes back once the compilers are gone
            signal.signal(signal.SIGTERM, _before.pop())
        shutil.rmtree(work, ignore_errors=True)
    announce(key, {"mode": "compiled", "reason": "built", "artifact": str(library)})
    return library


def _shipped(key: str, shipped: tuple[Path, Callable[[], bool]], name: str, early) -> Path | None:
    """The committed library named ``name`` when it loads and its companions are in place, else None, said loudly."""
    folder, ready = shipped
    library = folder / f"{name}.so"
    if not library.is_file():
        return None
    try:
        load_library(library)
        if not ready():
            raise OSError("its class table is not committed for this tokenizers and Unicode data version")
    except Exception as error:
        sys.stderr.write(f"WARNING {key} does not use the committed {library.name} ({error}); builds in this run\n")
        return None
    announce(key, {"mode": "compiled", "reason": "committed", "artifact": str(library)})
    if early is not None:
        with contextlib.suppress(Exception):  # an error in the hook leaves the encoder to read the tables itself
            early[1](library)
    return library


def _link(cc: Path, flags: tuple, target: Path, objects: list[Path], deadline: float) -> None:
    wait = max(1.0, deadline - time.monotonic())
    process = Popen(
        [cc, *flags, "-o", target, *objects], stdout=DEVNULL, stderr=PIPE, text=True, start_new_session=True
    )
    _groups.append(process.pid)  # a stop ends the linker too
    try:
        error = process.communicate(timeout=wait)[1]
    except TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        raise
    if process.returncode:
        raise OSError(f"{cc.name} exited {process.returncode}: {' '.join(error.split())[-300:]}")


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
