"""One ``logging.info`` line per startup phase: what a launch spends, and where, before its first step.

The judged clock starts when the container starts, so the seconds of ``import``, the dataset open, the weight load and
the optimizer build are as expensive as the seconds inside a step. Each boundary gets a name, a delta and a total.
"""

import logging
import os
import time

from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_TICKS = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 0


def _process_start() -> float:
    """The ``perf_counter`` reading at process creation, or at this import where the process record is unavailable.

    Linux writes the process's boot-relative start in ``/proc/self/stat`` field 22, in ``CLOCK_BOOTTIME`` ticks. The
    gap to the reading now is the wall time since the process's first instruction, which the counter read here has to
    lose: that includes the interpreter's own startup and every import before this one.
    """
    try:
        with open("/proc/self/stat", "rb") as handle:
            fields = handle.read().rsplit(b")", 1)[1].split()
        since_process_start = time.clock_gettime(time.CLOCK_BOOTTIME) - int(fields[19]) / _TICKS
        return time.perf_counter() - since_process_start
    except (OSError, AttributeError, IndexError, ValueError, ZeroDivisionError):
        return time.perf_counter()


_START = _process_start()
_LAST = _START
_marked: set[str] = set()


def mark_startup_phase(phase: str) -> None:
    """Log ``phase`` with its seconds since the previous phase and since the process started; once per phase.

    Once per phase keeps a resumed trainer, an evaluate-then-train, or a second loader from repeating a line. Only the
    global main process logs, since the phases run in lockstep across ranks. Two ``perf_counter`` reads, no other work.
    """
    global _LAST
    if phase in _marked:
        return
    _marked.add(phase)
    now = time.perf_counter()
    delta, since_start = now - _LAST, now - _START
    _LAST = now
    if is_global_main_process():
        logger.info("startup: %s +%.2fs (%.2fs since process start)", phase, delta, since_start)
