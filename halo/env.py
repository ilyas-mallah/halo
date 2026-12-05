"""Readers for the toolkit's env knobs (``HALO_``/``DIST_``/``VLLM_``/``SGLANG_``/``NVLINK_``); launcher, HF and OS
variables are read raw at their owner. Also the scoped pin of a variable a library reads at each call, and the one
allocator conf the caching allocator reads when it first allocates. The body is stdlib-only, but importing it runs
``halo/__init__.py``."""

import logging
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import timedelta
from typing import TypeGuard, overload

logger = logging.getLogger(__name__)

_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off"}

DEFAULT_NCCL_TIMEOUT_MINUTES = 30
# Past this fraction of the NCCL watchdog, a rollout straggler leaves the cancelled rank too little margin to unwind.
WATCHDOG_WARN_FRACTION = 0.8
# Hours, not minutes: store waits outlast one rank's download or packing, not a collective.
DEFAULT_STORE_TIMEOUT_HOURS = 4
# NFS's default ``acdirmax``: a cached negative lookup can hide a peer's new file this long.
DEFAULT_FS_PROBE_TIMEOUT_SECONDS = 60

# Per name, as some flags are read on every call.
_warned_flags: set[str] = set()


def _is_set(raw: str | None) -> TypeGuard[str]:
    """Absent and blank both read as unset: compose's ``${HALO_FOO:-}`` and a blank ``--env-file`` line export the name
    empty."""
    return raw is not None and bool(raw.strip())


def parse_flag(raw: str) -> bool | None:
    """Boolean spelling, any case: ``1/true/yes/on`` → True, ``0/false/no/off`` → False, any other value → None."""
    value = raw.strip().lower()
    if value in _TRUE_VALUES:
        return True
    if value in _FALSE_VALUES:
        return False
    return None


def env_flag(name: str, default: bool = False) -> bool:
    """Boolean env var, any case: ``1/true/yes/on`` → True, ``0/false/no/off`` → False, unset → ``default``. Any other
    value warns once per name and falls back to ``default``, so a typo cannot flip a default-on knob off."""
    raw = os.environ.get(name)
    if not _is_set(raw):
        return default
    value = parse_flag(raw)
    if value is not None:
        return value
    if name not in _warned_flags:
        _warned_flags.add(name)
        logger.warning(f"Ignoring invalid {name}={raw!r} (expected 1/true/yes/on or 0/false/no/off); using {default}.")
    return default


@overload
def env_int(name: str, default: int) -> int: ...
@overload
def env_int(name: str, default: None) -> int | None: ...
def env_int(name: str, default: int | None) -> int | None:
    """Integer env var; unset → ``default``, and a malformed value warns and falls back to it."""
    raw = os.environ.get(name)
    if _is_set(raw):
        try:
            return int(raw)
        except ValueError:
            logger.warning(f"Ignoring invalid {name}={raw!r} (expected an integer); using {default}.")
    return default


@overload
def env_float(name: str, default: float) -> float: ...
@overload
def env_float(name: str, default: None) -> float | None: ...
def env_float(name: str, default: float | None) -> float | None:
    """Float env var; unset → ``default``, and a malformed value warns and falls back to it."""
    raw = os.environ.get(name)
    if _is_set(raw):
        try:
            return float(raw)
        except ValueError:
            logger.warning(f"Ignoring invalid {name}={raw!r} (expected a number); using {default}.")
    return default


def env_positive_int(name: str, default: int) -> int:
    """Integer env var that must be >= 1 (a ``0`` timeout would expire at once); else warns and falls back."""
    value = env_int(name, default)
    if value < 1:
        logger.warning(f"Ignoring {name}={value!r} (expected a positive integer); using {default}.")
        return default
    return value


def env_non_negative_int(name: str, default: int) -> int:
    """Integer env var whose ``0`` means auto or off; a negative warns and falls back, as it would read as truthy."""
    value = env_int(name, default)
    if value < 0:
        logger.warning(f"Ignoring {name}={value!r} (expected a non-negative integer); using {default}.")
        return default
    return value


def env_positive_float(name: str, default: float) -> float:
    """Float env var that must be positive; else warns and falls back."""
    value = env_float(name, default)
    if value <= 0:
        logger.warning(f"Ignoring {name}={value!r} (expected a positive number); using {default}.")
        return default
    return value


def nccl_timeout() -> timedelta:
    return timedelta(minutes=env_positive_int("DIST_NCCL_TIMEOUT_MINUTES", DEFAULT_NCCL_TIMEOUT_MINUTES))


def weight_sync_gather_ahead() -> int:
    """EP layers whose expert gather the RL weight sync issues ahead of the one being forwarded; ``0`` is in turn."""
    return env_non_negative_int("HALO_WEIGHT_SYNC_GATHER_AHEAD", 1)


def watchdog_bounded_seconds() -> float:
    """Longest a rank may block in one rollout call, since every peer waits at the next collective."""
    return nccl_timeout().total_seconds() * WATCHDOG_WARN_FRACTION


def store_timeout() -> timedelta:
    return timedelta(hours=env_positive_int("DIST_STORE_TIMEOUT_HOURS", DEFAULT_STORE_TIMEOUT_HOURS))


def fs_probe_timeout() -> timedelta:
    """How long a shared-storage rank polls for the filesystem probe's sentinel: at least the attribute-cache bound."""
    return timedelta(seconds=env_positive_int("DIST_FS_PROBE_TIMEOUT_SECONDS", DEFAULT_FS_PROBE_TIMEOUT_SECONDS))


@overload
def env_str(name: str, default: str) -> str: ...
@overload
def env_str(name: str, default: None = None) -> str | None: ...
def env_str(name: str, default: str | None = None) -> str | None:
    """As ``os.environ.get``: an empty value is returned; write ``env_str(name) or default`` to treat it as unset."""
    raw = os.environ.get(name)
    return default if raw is None else raw


@contextmanager
def env_pinned(name: str, value: str) -> Iterator[None]:
    """``name`` set to ``value`` for the scope, then restored, or removed if it was unset."""
    previous = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous


# The caching allocator's conf and the three names PyTorch reads it from: the CUDA spelling every supported version
# reads, its newer alias, and the HIP twin. A run that exports any of them has decided its allocator for itself.
ALLOCATOR_CONF_NAME = "PYTORCH_CUDA_ALLOC_CONF"
ALLOCATOR_CONF_NAMES = (ALLOCATOR_CONF_NAME, "PYTORCH_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF")
EXPANDABLE_SEGMENTS_CONF = "expandable_segments:True"
# The guard is off unless a launch asks for it, so a paired arm toggles it without changing the tree.
ALLOCATOR_GUARD_ENV = "HALO_GEMMA_KH1"


def apply_expandable_segments() -> bool:
    """Ask the caching allocator for expandable segments when ``HALO_GEMMA_KH1`` is on and the run carries no allocator
    conf. Off by default: with the switch unset the call writes nothing.

    PyTorch reads this conf once, when it first allocates, so a caller has to run before the first CUDA allocation and a
    write after it changes nothing: the call in ``halo/__init__.py`` sits ahead of its ``import torch`` for that reason.
    Expandable segments return a freed block to the pool as a segment the allocator can grow, so a step whose shapes
    churn (a head rebuilt at every length, an exchange buffer resized with the token count) holds the bytes it uses
    instead of a rounded block per distinct size. That is the reserved over allocated gap, and reserved is the number a
    node runs out of. Returns whether it wrote the conf.

    The conf moves where a block comes from, never what is in one, so the values a step produces are unchanged. A run
    that sets any of :data:`ALLOCATOR_CONF_NAMES`, even to ``max_split_size_mb`` alone, keeps its own and the guard
    stands down.
    """
    if not env_flag(ALLOCATOR_GUARD_ENV, False):
        return False
    if any(_is_set(os.environ.get(name)) for name in ALLOCATOR_CONF_NAMES):
        return False
    os.environ[ALLOCATOR_CONF_NAME] = EXPANDABLE_SEGMENTS_CONF
    return True


# The driver reads the connection count once, when the process first initializes CUDA; the images bake in 1. A run that
# wants another value for its own head sets this switch, so the same launch string leaves a base side, which has no
# hook, at the image's value.
MAX_CONNECTIONS_SWITCH = "HALO_CUDA_MAX_CONNECTIONS"
MAX_CONNECTIONS_ENV = "CUDA_DEVICE_MAX_CONNECTIONS"
# CUDA's own range for the variable.
MAX_CONNECTIONS_RANGE = (1, 32)


def requested_max_connections() -> int | None:
    """The connection count ``HALO_CUDA_MAX_CONNECTIONS`` asks for, or ``None``: unset, blank, not an integer or outside
    1 to 32 (the last two warn once and are ignored, so a typo leaves the image's value)."""
    raw = os.environ.get(MAX_CONNECTIONS_SWITCH)
    if not _is_set(raw):
        return None
    try:
        value = int(raw)
    except ValueError:
        value = None
    low, high = MAX_CONNECTIONS_RANGE
    if value is None or not low <= value <= high:
        if MAX_CONNECTIONS_SWITCH not in _warned_flags:
            _warned_flags.add(MAX_CONNECTIONS_SWITCH)
            logger.warning(
                f"Ignoring invalid {MAX_CONNECTIONS_SWITCH}={raw!r} (expected an integer from {low} to {high}); "
                f"{MAX_CONNECTIONS_ENV} stays {os.environ.get(MAX_CONNECTIONS_ENV)!r}."
            )
        return None
    return value


def apply_max_connections() -> int | None:
    """Write ``CUDA_DEVICE_MAX_CONNECTIONS`` from ``HALO_CUDA_MAX_CONNECTIONS`` in this process, and return the value
    written. With the switch unset the call writes nothing.

    The driver latches the variable when CUDA first initializes, so the call has to run before that: ``halo/__init__.py``
    makes it ahead of its ``import torch``, and the first CUDA touch of a rank (the kernels' ``device_count`` probes,
    ``deep_ep``) comes with a later import. If torch already initialized CUDA in this process the write would change
    nothing, so it is refused with a warning and ``None`` is returned. Child processes inherit the value.

    The connection count moves how the driver queues work from several streams, never what a kernel computes.
    """
    value = requested_max_connections()
    if value is None:
        return None
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        logger.warning(
            f"{MAX_CONNECTIONS_SWITCH}={value} came after CUDA was initialized, so the driver keeps its value "
            f"({os.environ.get(MAX_CONNECTIONS_ENV)!r}); set the variable in the launch environment instead."
        )
        return None
    os.environ[MAX_CONNECTIONS_ENV] = str(value)
    return value


# Toolkit scratch only (HF caches follow HF_HOME); ``or`` stops an exported-empty value resolving against the cwd.
HALO_DATA_ROOT = env_str("HALO_DATA_ROOT") or os.path.join(os.path.expanduser("~"), ".cache", "halo")


def data_path(*parts: str) -> str:
    return os.path.join(HALO_DATA_ROOT, *parts)


def torch_trace_dir() -> str:
    """Read at call time so a patched ``HALO_DATA_ROOT`` applies."""
    return data_path("profiling", "torch")


def is_accelerate_fsdp_launch() -> bool:
    return env_flag("ACCELERATE_USE_FSDP")


def is_accelerate_launch() -> bool:
    """``accelerate launch`` sets ``ACCELERATE_MIXED_PRECISION`` for every config; torchrun never does."""
    return env_str("ACCELERATE_MIXED_PRECISION") is not None or is_accelerate_fsdp_launch()
