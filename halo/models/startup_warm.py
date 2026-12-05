"""Cold-launch work run beside the weight read instead of in front of step 1: a daemon thread runs kernel warm units
while the checkpoint streams in, and a reporter names each Triton kernel that still compiles at its first use. Nothing
here is collective and nothing here changes a step. A unit that fails, or a join that times out, logs a warning and the
kernel compiles where it always did."""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from collections.abc import Callable, Sequence

import torch

from halo.env import env_flag, env_positive_int
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

TRITON_WARM_ENV = "HALO_STARTUP_TRITON_WARM"
DEEPEP_IMPORT_ENV = "HALO_STARTUP_DEEPEP_IMPORT"
COMPILE_REPORT_ENV = "HALO_STARTUP_COMPILE_REPORT"
WARM_JOIN_TIMEOUT_ENV = "HALO_STARTUP_WARM_TIMEOUT_SECONDS"

DEFAULT_WARM_JOIN_TIMEOUT_S = 300
# A compile shorter than this is a disk cache load, not a compile.
_COMPILE_FLOOR_S = 0.5

# A warm unit: its label for the log, and a rank-local callable that takes no collective.
WarmUnit = tuple[str, Callable[[], None]]


def triton_warm_enabled() -> bool:
    """Off until a GPU pair shows the warmed specializations are the ones step 1 launches."""
    return env_flag(TRITON_WARM_ENV, False)


def deep_ep_import_enabled() -> bool:
    """Off by default: ``HALO_STARTUP_DEEPEP_IMPORT=1`` starts the import thread at an EP load."""
    return env_flag(DEEPEP_IMPORT_ENV, False)


def compile_report_enabled() -> bool:
    """Off by default: ``HALO_STARTUP_COMPILE_REPORT=1`` installs the Triton compile hooks."""
    return env_flag(COMPILE_REPORT_ENV, False)


class BackgroundWarm:
    """Runs ``units`` in order on one daemon thread. On a CUDA device the thread selects it, runs with autograd on and
    inference mode off (a warm unit compiles a backward by running it), and syncs its stream before it ends."""

    def __init__(self, name: str, units: Sequence[WarmUnit], device: torch.device | None = None):
        self.name = name
        self.units = list(units)
        self.device = device
        self.failed: list[str] = []
        self.elapsed_s = 0.0
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"halo-startup-{name}", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def join(self, timeout_s: float | None = None) -> bool:
        """Wait for the thread; ``False`` after a warning if it is still running at ``timeout_s`` (default
        ``HALO_STARTUP_WARM_TIMEOUT_SECONDS``), when the caller goes on and any kernel it never reached compiles
        at its first use."""
        if timeout_s is None:
            timeout_s = env_positive_int(WARM_JOIN_TIMEOUT_ENV, DEFAULT_WARM_JOIN_TIMEOUT_S)
        if self._done.wait(timeout_s):
            return True
        logger.warning(
            f"{self.name}: still running after {timeout_s} s; continuing without it. Kernels it has not reached "
            f"compile at their first use, and a step that launches one it is compiling waits on the compile."
        )
        return False

    def _run(self) -> None:
        started = time.perf_counter()
        if _reporter is not None:
            _reporter.watch_current_thread()
        try:
            with contextlib.ExitStack() as stack:
                if self.device is not None and self.device.type == "cuda":
                    torch.cuda.set_device(self.device)
                stack.enter_context(torch.inference_mode(False))
                stack.enter_context(torch.enable_grad())
                for label, unit in self.units:
                    self._run_unit(label, unit)
                if self.device is not None and self.device.type == "cuda":
                    torch.cuda.current_stream(self.device).synchronize()
        except Exception as error:
            logger.warning(
                f"{self.name}: stopped before its last unit ({type(error).__name__}: {error}); the kernels it "
                f"had not reached compile at their first use."
            )
            self.failed.append("thread")
        finally:
            if _reporter is not None:
                _reporter.forget_current_thread()
            self.elapsed_s = time.perf_counter() - started
            self._done.set()
        if is_global_main_process():
            ran = len(self.units) - len(self.failed)
            logger.info(f"{self.name}: {ran}/{len(self.units)} units done in {self.elapsed_s:.1f} s")

    def _run_unit(self, label: str, unit: Callable[[], None]) -> None:
        try:
            unit()
        except Exception as error:
            self.failed.append(label)
            logger.warning(
                f"{self.name}: {label} failed ({type(error).__name__}: {error}); it compiles at its first use instead."
            )


class _CompileReporter:
    """Triton's compile hooks, chained onto whatever was installed. A compile on a warm thread is recorded by kernel; a
    compile of a recorded kernel anywhere else means the warm unit's specialization was not the launch's."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started: dict[int, float] = {}
        self._warm_threads: set[int] = set()
        self.warmed: dict[str, float] = {}
        self.late: dict[str, float] = {}

    def watch_current_thread(self) -> None:
        with self._lock:
            self._warm_threads.add(threading.get_ident())

    def forget_current_thread(self) -> None:
        """A finished thread's id can be handed to a later one."""
        with self._lock:
            self._warm_threads.discard(threading.get_ident())

    def before(self, *, fn, **_) -> bool:
        with self._lock:
            self._started[threading.get_ident()] = time.perf_counter()
        return False  # a truthy return would skip the compile

    def after(self, *, fn, **kwargs) -> bool:
        launch = kwargs.get("repr")
        elapsed = time.perf_counter() - self._started.pop(threading.get_ident(), time.perf_counter())
        name = f"{fn.module}.{fn.name}"
        with self._lock:
            warm = threading.get_ident() in self._warm_threads
            if warm:
                self.warmed[name] = self.warmed.get(name, 0.0) + elapsed
            elif elapsed >= _COMPILE_FLOOR_S:
                self.late[name] = self.late.get(name, 0.0) + elapsed
        if not warm and elapsed >= _COMPILE_FLOOR_S and is_global_main_process():
            if name in self.warmed:
                logger.warning(
                    f"Triton warm miss: {name} compiled again at its first use ({elapsed:.1f} s) after the startup "
                    f"warm built another specialization of it. Launch: {launch}"
                )
            else:
                logger.info(f"Triton compiled {name} at its first use ({elapsed:.1f} s)")
        return False


_reporter: _CompileReporter | None = None


def install_compile_report() -> _CompileReporter | None:
    """Idempotent. Hooks Triton's compile so each first-use compile is logged with its seconds, and a kernel the warm
    already built but compiles again is a warning that carries the launch's specialization. ``None`` with no Triton
    or unless ``HALO_STARTUP_COMPILE_REPORT=1``."""
    global _reporter
    if _reporter is not None:
        return _reporter
    if not compile_report_enabled():
        return None
    try:
        import triton  # noqa: PLC0415 — optional: a CPU image may carry none
    except ImportError:
        return None
    reporter = _CompileReporter()
    runtime = triton.knobs.runtime
    previous_before, previous_after = runtime.jit_cache_hook, runtime.jit_post_compile_hook

    def chained(own, previous):
        def hook(**kwargs):
            own(**kwargs)
            return previous(**kwargs) if previous is not None else False

        return hook

    runtime.jit_cache_hook = chained(reporter.before, previous_before)
    runtime.jit_post_compile_hook = chained(reporter.after, previous_after)
    _reporter = reporter
    return reporter


def start_background_warm(name: str, units: Sequence[WarmUnit], device: torch.device | None = None) -> BackgroundWarm:
    """Starts the thread with the compile report installed, which counts the thread's compiles as the warm's."""
    install_compile_report()
    warm = BackgroundWarm(name, units, device)
    warm.start()
    return warm
