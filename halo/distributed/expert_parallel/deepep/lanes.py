"""The micro batch lane a DeepEP call belongs to. A lane owns its own buffer, so two lanes' dispatches and combines run
beside each other; lane 0 is every call outside a two sequence forward."""

from __future__ import annotations

import contextlib
import contextvars
from collections.abc import Iterator

_lane: contextvars.ContextVar[int] = contextvars.ContextVar("halo_ep_lane", default=0)


def current_lane() -> int:
    return _lane.get()


@contextlib.contextmanager
def lane_scope(lane: int) -> Iterator[None]:
    """Calls made inside belong to ``lane``. Backward needs no scope: each autograd node keeps the backend it used."""
    token = _lane.set(lane)
    try:
        yield
    finally:
        _lane.reset(token)
