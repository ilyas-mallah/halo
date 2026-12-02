"""Fetch and build a compiled extension inside the reproduce command, or fall back to the stock path, loudly.

Standard library only. An entry copies this file into its branch and calls ensure(). Nothing is ever uploaded: the
only network call is a GET of a pinned URL whose bytes must match a pinned sha256.

Budget arithmetic (Halo admin A11, A13: the whole job, build included, fits 30 minutes, downloads allowed):

    clock                              1800 s
    kit runs, base arm and head arm    8 launches x 38 s (stock launch, reports/2026-12-02-halo-hf-compiled-encode.md) = 304 s
    margin, cold public inputs, setup  300 s
    left for fetch and build           1196 s, of which BUDGET_S = 600 s is allowed, once (see below)

    Rust route downloads (measured 2026-12-02)      bytes        at 2 MB/s  at 5 MB/s  at 10 MB/s  at 100 MB/s
      rustc + cargo + rust-std 1.100.1 (xz)       127,241,752     63.6 s     25.4 s     12.7 s       1.3 s
      tokenizers 7f1623b9 source (tar.gz)           1,614,480      0.8 s      0.3 s      0.2 s       0.0 s
      165 crates of the python binding (cargo)     21,123,691     10.6 s      4.2 s      2.1 s       0.2 s
      total                                       149,979,923     75.0 s     30.0 s     15.0 s       1.5 s
    Rust build, cold binding build on dev: 56 s (34 s warm registry); unpack of the toolchain 7 s.
    Allowing 4x the dev build on a smaller judged machine gives about 75 + 7 + 225 = 307 s at the floor, so 600 s has about 2x slack.
    C route downloads: none. It compiles source in the repo with the image's compiler in seconds.

FLOOR_BPS is 2 MB/s (the whole 150 MB in 75 s). A download slower than that after PROBE_S, or any step past BUDGET_S,
ends in the stock path.
The first fallback is recorded, so a second call in the same scratch directory costs nothing instead of another
BUDGET_S. A successful build is reused by every later call (one caller at a time).
"""

from __future__ import annotations

import gzip
import hashlib
import http.client
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

STATUS_KEY = "HALO_COMPILED_STATUS"  # fixed key of the log line and the name of the record
STATUS_FILE = "status.json"
COMPILED, STOCK = "compiled", "stock fallback"

CLOCK_S = 1800
BASE_RUN_S = 8 * 38
MARGIN_S = 300
BUDGET_S = 600
FLOOR_BPS = 2_000_000
PROBE_S = 3.0  # the speed floor is judged once a download has run this long
STALL_S = 20.0  # one read with no byte for this long is a timeout
RETRIES = 3
CHUNK = 1 << 20


class Fallback(Exception):
    """Any step raises this to end the compiled route. The message names what failed."""


@dataclass(frozen=True)
class Download:
    url: str
    sha256: str
    name: str
    unpacked: bool = False  # sha256 is over the gunzipped bytes, so a recompressed tarball still verifies


class Budget:
    def __init__(self, seconds: float, clock: Callable[[], float] = time.monotonic):
        self.seconds, self.clock = seconds, clock
        self.end = clock() + seconds

    def left(self) -> float:
        left = self.end - self.clock()
        if left <= 0:
            raise Fallback(f"the {self.seconds:.0f} s fetch and build budget ran out")
        return left


@dataclass
class Result:
    mode: str
    reason: str
    artifact: Optional[Path]
    seconds: float
    reused: bool = False

    @property
    def compiled(self) -> bool:
        return self.mode == COMPILED


def digest(path: Path, unpacked: bool = False) -> str:
    h = hashlib.sha256()
    try:
        with (gzip.open if unpacked else open)(path, "rb") as f:
            for block in iter(lambda: f.read(CHUNK), b""):
                h.update(block)
    except (OSError, EOFError):
        return "unreadable"
    return h.hexdigest()


def _pull(item: Download, out: Path, budget: Budget, open_url, floor: float, probe_s: float) -> None:
    start, got = budget.clock(), 0
    with open_url(item.url, timeout=STALL_S) as resp, open(out, "wb") as f:
        for block in iter(lambda: resp.read(CHUNK), b""):
            f.write(block)
            got += len(block)
            budget.left()
            elapsed = budget.clock() - start
            if elapsed >= probe_s and got / elapsed < floor:
                raise Fallback(f"slow link on {item.name}: {got / elapsed / 1e6:.2f} MB/s, floor {floor / 1e6:g} MB/s")


def fetch(
    item: Download,
    dest: Path,
    budget: Budget,
    *,
    open_url=urllib.request.urlopen,
    floor: float = FLOOR_BPS,
    probe_s: float = PROBE_S,
    retries: int = RETRIES,
    sleep=time.sleep,
) -> Path:
    """Download one pinned file with a stall timeout, retries and checksum. A slow link is not retried."""
    if urllib.parse.urlparse(item.url).scheme not in ("http", "https"):
        raise Fallback(f"refusing the url scheme of {item.name}")
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / item.name
    if out.exists() and digest(out, item.unpacked) == item.sha256:
        return out
    last = "no attempt"
    for attempt in range(1, retries + 1):
        try:
            _pull(item, out, budget, open_url, floor, probe_s)
            if digest(out, item.unpacked) == item.sha256:
                return out
            last = "checksum mismatch"
        except (OSError, http.client.HTTPException) as e:  # URLError and timeouts are OSError
            last = f"{type(e).__name__}: {e}"
        out.unlink(missing_ok=True)
        if attempt < retries:
            sleep(min(2.0**attempt, budget.left()))
    raise Fallback(f"download of {item.name} failed after {retries} attempts ({last})")


def run(cmd: list, budget: Budget, *, cwd=None, env=None) -> str:
    """Run one build command inside the remaining budget."""
    try:
        p = subprocess.run(
            [str(c) for c in cmd], cwd=cwd, env=env, capture_output=True, text=True, timeout=budget.left()
        )
    except subprocess.TimeoutExpired:
        raise Fallback(f"{Path(str(cmd[0])).name} ran into the {budget.seconds:.0f} s budget") from None
    except OSError as e:
        raise Fallback(f"cannot run {cmd[0]}: {e}") from e
    if p.returncode:
        tail = " ".join(p.stderr.split())[-300:]
        raise Fallback(f"{Path(str(cmd[0])).name} exited {p.returncode}: {tail}")
    return p.stdout


def compile_c(sources: Iterable[Path], out: Path, budget: Budget, flags=("-O3", "-shared", "-fPIC")) -> Path:
    """C route: one shared library from the entry's own sources with the image's compiler."""
    cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        raise Fallback("no C compiler in the image")
    run([cc, *flags, "-o", out, *sources], budget)
    return out


# Rust route: pinned official toolchain and the pinned crate source, both with checksums measured 2026-12-02.
RUST_VERSION, RUST_TARGET = "1.100.1", "x86_64-unknown-linux-gnu"
_RUST_SHA = {
    "rustc": "e8e8f0a79da23a7526aea34f2da59e96ea8f51e4ef5e5a3831f71f41e63a495e",
    "cargo": "f0a81f7ea2e3238e85fadb3b9f5bc03111ed368697a04dd350567f6ed836d638",
    "rust-std": "27c6ff8ce7d6a968dc98c74e0c214a92a1e7b61d7c2b027189040bc649a4bdc1",
}
RUST_TOOLCHAIN = tuple(
    Download(
        f"https://static.rust-lang.org/dist/{c}-{RUST_VERSION}-{RUST_TARGET}.tar.xz",
        sha,
        f"{c}-{RUST_VERSION}-{RUST_TARGET}.tar.xz",
    )
    for c, sha in _RUST_SHA.items()
)
TOKENIZERS_SOURCE = Download(
    "https://codeload.github.com/huggingface/tokenizers/tar.gz/7f1623b90b5adfb9bc327d4c3468d2f70bbce262",
    "b4b863f473e526cbc0a7628a50edc2f3afe86366b79622a8df482ae377a1b2ea",
    "tokenizers-7f1623b9.tar.gz",
    unpacked=True,
)


def install_rust(archives: Iterable[Path], prefix: Path) -> Path:
    """Merge the component tarballs into one prefix, as the official installer does. Returns the cargo path."""
    for archive in archives:
        with tempfile.TemporaryDirectory(dir=prefix.parent) as tmp:
            with tarfile.open(archive) as tf:
                tf.extractall(tmp, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
            top = next(Path(tmp).iterdir())
            for part in (top / "components").read_text().split():
                shutil.copytree(top / part, prefix, dirs_exist_ok=True)
    return prefix / "bin" / "cargo"


def _write_status(root: Path, res: Result, key: str) -> dict:
    rec = {
        "mode": res.mode,
        "reason": res.reason,
        "key": key,
        "seconds": round(res.seconds, 1),
        "artifact": str(res.artifact) if res.artifact else None,
        "reused": res.reused,
        "budget_s": BUDGET_S,
        "floor_mb_s": FLOOR_BPS / 1e6,
    }
    try:  # an unwritable scratch still announces the record, and the run goes on in the stock path
        root.mkdir(parents=True, exist_ok=True)
        (root / STATUS_FILE).write_text(json.dumps(rec, indent=1) + "\n")
    except OSError:
        pass
    return rec


def _announce(rec: dict, stream) -> None:
    line = f"{STATUS_KEY} {json.dumps(rec, sort_keys=True)}"
    if rec["mode"] != COMPILED:
        line = (
            f"WARNING {rec['key']} fell back to the STOCK path ({rec['reason']}). "
            f"No compiled code ran, so this run is not a compiled run. {line}"
        )
    print(line, file=stream, flush=True)


def ensure(
    scratch,
    key: str,
    build: Callable[[Path, list, Budget], Path],
    downloads: Iterable[Download] = (),
    *,
    repo=None,
    budget_s: float = BUDGET_S,
    retry_failed: bool = False,
    stream=None,
    **net,
) -> Result:
    """Return the compiled artifact, or a stock fallback with the reason. Never raises for a failed build.

    build(work, files, budget) gets the verified downloads in order and returns the artifact path inside work.
    `net` passes fetch options (open_url, floor, probe_s, retries, sleep, clock) for tests.
    """
    stream = stream or sys.stderr
    root = Path(scratch).resolve() / key
    if repo is not None and Path(repo).resolve() in (root, *root.parents):
        raise ValueError("the scratch directory must be outside the repo tree")
    try:
        old = json.loads((root / STATUS_FILE).read_text())
    except (OSError, ValueError):
        old = None
    if old and (
        (old["mode"] == COMPILED and old["artifact"] and Path(old["artifact"]).is_file())
        or (old["mode"] == STOCK and not retry_failed)
    ):
        res = Result(old["mode"], old["reason"], Path(old["artifact"]) if old["artifact"] else None, 0.0, True)
        _announce(_write_status(root, res, key), stream)
        return res
    clock = net.pop("clock", time.monotonic)
    start, budget = clock(), Budget(budget_s, clock)
    work = root.parent / f"{key}.work-{os.getpid()}"
    try:
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        files = [fetch(d, work / "dl", budget, **net) for d in downloads]
        art = Path(build(work, files, budget)).resolve()
        if not art.is_file():
            raise Fallback("the build produced no artifact")
        shutil.rmtree(root, ignore_errors=True)
        os.replace(work, root)
        res = Result(COMPILED, "built", root / art.relative_to(work.resolve()), clock() - start)
    except Exception as e:  # anything at all ends in the stock path
        shutil.rmtree(work, ignore_errors=True)
        reason = str(e) if isinstance(e, Fallback) else f"{type(e).__name__}: {e}"
        res = Result(STOCK, reason, None, clock() - start)
    _announce(_write_status(root, res, key), stream)
    return res


def default_scratch() -> Path:
    return Path(os.environ.get("HALO_SCRATCH") or tempfile.gettempdir()) / "halo-compiled"
