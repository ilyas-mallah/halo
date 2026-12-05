"""Cached Triton launches: ``install_cached_launch`` makes ``kernel[grid](...)`` on a ``triton.jit`` kernel skip the
wrapper's Python (option strings, hook chains, launcher frames) once a launch with the same specialization has run, and
call the compiled kernel's C launcher with the arguments ``JITFunction.run`` passes it. A first launch, or any state the
fast path does not model, runs the stock path."""

from __future__ import annotations

import logging
from collections.abc import Callable
from functools import partial
from typing import Any, NamedTuple

from triton import knobs
from triton.runtime import driver
from triton.runtime.jit import JITFunction

from halo.env import env_flag

logger = logging.getLogger(__name__)

# Kernels already named in a fallback warning.
_warned: set[str] = set()


class _Entry(NamedTuple):
    launch: Callable[..., None]
    function: Any
    cooperative: bool
    pdl: bool
    packed_metadata: Any
    compiled: Any


def _entry_of(compiled: Any) -> _Entry | str:
    """The C launch handle of a compiled kernel, or the reason it cannot be cached."""
    runner = compiled.run
    names = ("launch", "launch_cooperative_grid", "launch_pdl", "global_scratch_size", "profile_scratch_size")
    missing = [name for name in names if not hasattr(runner, name)]
    if missing:
        return f"its launcher {type(runner).__name__} has no {', '.join(missing)}"
    if runner.global_scratch_size or runner.profile_scratch_size:
        return "it asks for scratch memory"
    return _Entry(
        runner.launch,
        compiled.function,
        runner.launch_cooperative_grid,
        runner.launch_pdl,
        compiled.packed_metadata,
        compiled,
    )


class CachedLaunchKernel(JITFunction):
    """A ``JITFunction`` whose ``kernel[grid](...)`` takes the cached path; ``run``, ``warmup`` and the compile caches
    are the stock ones."""

    _launch_entries: dict[tuple[Any, ...], _Entry | None]
    _launch_binders: dict[Any, Callable[..., Any]]

    def __getitem__(self, grid: Any) -> Callable[..., Any]:
        return partial(self._cached_launch, grid)

    def _stock_launch(self, grid: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        return self.run(*args, grid=grid, warmup=False, **kwargs)

    def _launch_key(
        self, binder: Callable[..., Any], device: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[dict[str, Any], tuple[Any, ...]]:
        """The bound arguments in parameter order, and the key ``run`` derives its compiled kernel from."""
        params, specialization, options = binder(*args, **kwargs)
        key = (
            device,
            tuple(specialization),
            tuple(options.items()),
            self.debug,
            knobs.runtime.debug,
            knobs.compilation.instrumentation_mode,
        )
        return params, key

    def _cached_launch(self, grid: Any, *args: Any, **kwargs: Any) -> Any:
        runtime = knobs.runtime
        if self.pre_run_hooks or runtime.launch_enter_hook.calls or runtime.launch_exit_hook.calls:
            return self._stock_launch(grid, args, kwargs)
        active = driver.active
        device = active.get_current_device()
        binder = self._launch_binders.get(device)
        if binder is None:
            return self._fill_launch(grid, args, kwargs, device)
        params, key = self._launch_key(binder, device, args, kwargs)
        entry = self._launch_entries.get(key, False)
        if entry is False:
            return self._fill_launch(grid, args, kwargs, device)
        if entry is None:
            return self._stock_launch(grid, args, kwargs)
        for (name, _), (value, scope) in self.used_global_vals.items():
            if scope.get(name) != value:
                return self._stock_launch(grid, args, kwargs)
        if callable(grid):
            grid = grid(params)
        size = len(grid)
        entry.launch(
            grid[0],
            grid[1] if size > 1 else 1,
            grid[2] if size > 2 else 1,
            active.get_current_stream(device),
            entry.function,
            entry.cooperative,
            entry.pdl,
            None,
            None,
            entry.packed_metadata,
            None,
            None,
            None,
            *params.values(),
        )
        return entry.compiled

    def _fill_launch(self, grid: Any, args: tuple[Any, ...], kwargs: dict[str, Any], device: Any) -> Any:
        """Launches through the stock path and keeps its compiled kernel under the launch's key."""
        compiled = self._stock_launch(grid, args, kwargs)
        if compiled is None:
            return None
        binder = self._launch_binders.setdefault(device, self.device_caches[device][4])
        _, key = self._launch_key(binder, device, args, kwargs)
        entry = _entry_of(compiled)
        if isinstance(entry, str):
            if self._fn_name not in _warned:
                _warned.add(self._fn_name)
                logger.warning("Triton kernel %s runs the stock launch path: %s.", self._fn_name, entry)
            self._launch_entries[key] = None
        else:
            self._launch_entries[key] = entry
        return compiled


def install_cached_launch(kernel: Any) -> Any:
    """Gives a ``JITFunction`` the cached launch path, in place; any other object (the interpreter's kernel, an
    autotuner) is returned as is, as is any kernel while ``HALO_CACHED_TRITON_LAUNCH`` is off. Idempotent."""
    if type(kernel) is JITFunction and env_flag("HALO_CACHED_TRITON_LAUNCH", True):
        kernel.__class__ = CachedLaunchKernel
        kernel._launch_entries = {}
        kernel._launch_binders = {}
    return kernel
