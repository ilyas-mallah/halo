"""Build a compiled extension inside the reproduce command with the image's C compiler, or fall back to the stock
path, loudly. Standard library only, nothing is downloaded or uploaded.

A build that succeeds is published into the scratch directory under its key and reused by every later call. A build
that fails is recorded and announced, and the next call tries again: a C build takes seconds, so there is nothing to
protect by keeping a failure.
"""

from __future__ import annotations

import ctypes
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

STATUS_KEY = "HALO_COMPILED_STATUS"  # fixed key of the log line and the name of the record
STATUS_FILE = "status.json"
COMPILED, STOCK = "compiled", "stock fallback"
BUDGET_S = 120  # a cold build takes 0.3 to 2.5 s on dev


class Fallback(Exception):
    """Any step raises this to end the compiled route. The message names what failed."""


class Budget:
    def __init__(self, seconds: float, clock: Callable[[], float] = time.monotonic):
        self.seconds, self.clock = seconds, clock
        self.end = clock() + seconds

    def left(self) -> float:
        left = self.end - self.clock()
        if left <= 0:
            raise Fallback(f"the {self.seconds:.0f} s build budget ran out")
        return left


@dataclass
class Result:
    mode: str
    reason: str
    artifact: Path | None
    seconds: float
    reused: bool = False

    @property
    def compiled(self) -> bool:
        return self.mode == COMPILED


def run(cmd: list, budget: Budget) -> str:
    """Run one build command inside the remaining budget."""
    try:
        p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=budget.left())
    except subprocess.TimeoutExpired:
        raise Fallback(f"{Path(str(cmd[0])).name} ran into the {budget.seconds:.0f} s budget") from None
    except OSError as e:
        raise Fallback(f"cannot run {cmd[0]}: {e}") from e
    if p.returncode:
        tail = " ".join(p.stderr.split())[-300:]
        raise Fallback(f"{Path(str(cmd[0])).name} exited {p.returncode}: {tail}")
    return p.stdout


def compile_c(sources: Iterable[Path], out: Path, budget: Budget, flags=("-O3", "-shared", "-fPIC")) -> Path:
    """One shared library from the entry's own sources with the image's compiler."""
    cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        raise Fallback("no C compiler in the image")
    run([cc, *flags, "-o", out, *sources], budget)
    return out


def load_library(path: Path) -> ctypes.CDLL:
    """The shared library at ``path``, or the same bytes through an anonymous file when its mount is noexec."""
    try:
        return ctypes.CDLL(str(path))
    except OSError:
        if not hasattr(os, "memfd_create"):
            raise
    # The fd stays open on success: the loader knows a library by its path, so a reused fd number would alias it.
    fd = os.memfd_create(Path(path).name, os.MFD_CLOEXEC)
    try:
        os.write(fd, Path(path).read_bytes())
        return ctypes.CDLL(f"/proc/self/fd/{fd}")
    except BaseException:
        os.close(fd)
        raise


def _reusable(root: Path) -> dict | None:
    try:
        old = json.loads((root / STATUS_FILE).read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(old, dict):
        return None
    ok = old.get("mode") == COMPILED and old.get("artifact") and Path(old["artifact"]).is_file()
    return old if ok else None


def _record(root: Path, res: Result, key: str, stream) -> None:
    rec = {
        "mode": res.mode,
        "reason": res.reason,
        "key": key,
        "seconds": round(res.seconds, 1),
        "artifact": str(res.artifact) if res.artifact else None,
        "reused": res.reused,
    }
    try:  # an unwritable scratch still announces the record, and the run goes on
        root.mkdir(parents=True, exist_ok=True)
        (root / STATUS_FILE).write_text(json.dumps(rec, indent=1) + "\n")
    except OSError:
        pass
    line = f"{STATUS_KEY} {json.dumps(rec, sort_keys=True)}"
    if res.mode != COMPILED:
        line = (
            f"WARNING {key} fell back to the STOCK path ({res.reason}). "
            f"No compiled code ran, so this run is not a compiled run. {line}"
        )
    print(line, file=stream, flush=True)


def ensure(
    scratch,
    key: str,
    build: Callable[[Path, Budget], Path],
    *,
    repo=None,
    budget_s: float = BUDGET_S,
    clock: Callable[[], float] = time.monotonic,
    stream=None,
) -> Result:
    """The compiled artifact, or a stock fallback with the reason. Never raises for a failed build.

    build(work, budget) returns the artifact path inside work.
    """
    stream = stream or sys.stderr
    root = Path(scratch).resolve() / key
    if repo is not None and Path(repo).resolve() in (root, *root.parents):
        raise ValueError("the scratch directory must be outside the repo tree")
    old = _reusable(root)
    if old:
        res = Result(COMPILED, old.get("reason", "built"), Path(old["artifact"]), 0.0, True)
        _record(root, res, key, stream)
        return res
    start, budget = clock(), Budget(budget_s, clock)
    work = root.parent / f"{key}.work-{os.getpid()}"
    try:
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        art = Path(build(work, budget)).resolve()
        if not art.is_file():
            raise Fallback("the build produced no artifact")
        if art.suffix == ".so":
            try:
                load_library(art)
            except OSError as e:
                raise Fallback(f"the artifact does not load: {e}") from e
        old = _reusable(root)  # another process may have published the same key meanwhile
        if old:
            shutil.rmtree(work, ignore_errors=True)
            res = Result(COMPILED, old.get("reason", "built"), Path(old["artifact"]), clock() - start, True)
        else:
            shutil.rmtree(root, ignore_errors=True)
            os.replace(work, root)
            res = Result(COMPILED, "built", root / art.relative_to(work.resolve()), clock() - start)
    except Exception as e:  # anything at all ends in the stock path
        shutil.rmtree(work, ignore_errors=True)
        reason = str(e) if isinstance(e, Fallback) else f"{type(e).__name__}: {e}"
        res = Result(STOCK, reason, None, clock() - start)
    _record(root, res, key, stream)
    return res


def default_scratch() -> Path:
    """``HALO_SCRATCH`` when it is an absolute path (a relative one would land in the launch's working tree), else
    the temp dir."""
    chosen = Path(os.environ.get("HALO_SCRATCH") or tempfile.gettempdir())
    return (chosen if chosen.is_absolute() else Path(tempfile.gettempdir())) / "halo-compiled"
