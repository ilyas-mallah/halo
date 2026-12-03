"""The chunked dispatch, expert compute and combine pipeline: the wire of chunk ``i + 1`` is issued before the expert
compute of chunk ``i``, so the all-to-all runs under the grouped expert GEMM. Off unless ``HALO_EP_WIRE_CHUNKS`` asks
for more than one chunk."""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from typing import Protocol

import torch

from halo.env import env_non_negative_int, env_positive_int

# Fewest rows a chunk may hold: below it one dispatch and combine launch plus its host-side count read costs more than
# the wire the chunk hides, so the small points keep the whole-span path.
MIN_CHUNK_ROWS = 1024
# Chunks a layer splits its dispatch into; 1 is off, which is the default.
WIRE_CHUNKS = env_positive_int("HALO_EP_WIRE_CHUNKS", 1)
# CUDA priority levels the wire's side stream sits above the default, so NCCL's dense collectives never queue ahead of a
# dispatch or combine; 0 is the default stream priority and leaves the whole-span path on the compute stream.
WIRE_PRIORITY = env_non_negative_int("HALO_EP_WIRE_PRIORITY", 0)

# One side stream per device, as the layer's shared-expert overlap keeps.
_slot_streams: dict[int, _SlotStream] = {}


class TokenExchange(Protocol):
    """The transport the pipeline needs: a dispatch, a combine, and which buffer set they write. Two sets are held so
    the wire of one chunk cannot land in the receive scratch of the chunk whose GEMM is running."""

    def select_slot(self, slot: int) -> None:
        """Point the next dispatch and combine at buffer set ``slot``."""

    def dispatch(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor, *, owner) -> tuple:
        """Dispatch a chunk to its experts' ranks: ``(recv_x, recv_topk_idx, recv_topk_weights, handle, counts)``."""

    def combine(self, x: torch.Tensor, topk_weights: torch.Tensor, handle: object, *, owner) -> torch.Tensor:
        """Combine a chunk's expert outputs back to their token positions."""


def wire_chunks(rows: int, ep_size: int) -> int:
    """Chunks a layer holding ``rows`` rows dispatches in: none at one rank, where the dispatch is the identity, and
    none where the rows do not fill two chunks of :data:`MIN_CHUNK_ROWS`."""
    if ep_size <= 1:
        return 1
    return max(1, min(WIRE_CHUNKS, rows // MIN_CHUNK_ROWS))


def chunk_bounds(rows: int, chunks: int) -> list[tuple[int, int]]:
    """The ``[start, end)`` rows of each chunk: equal sizes with the remainder on the last chunks, from the row count
    alone, so every rank of the group cuts at the same offsets."""
    step, extra = divmod(rows, chunks)
    bounds, start = [], 0
    for index in range(chunks):
        end = start + step + (1 if index >= chunks - extra else 0)
        bounds.append((start, end))
        start = end
    return bounds


class _SlotStream:
    """The side stream that carries a chunk's wire, and one completion event per buffer set, so the main stream waits
    for the dispatch it consumes and not for the one issued behind it."""

    def __init__(self, device: torch.device):
        self.stream = torch.cuda.Stream(device=device, priority=-WIRE_PRIORITY)
        self.done = [torch.cuda.Event(), torch.cuda.Event()]

    def issue(self, slot: int, call: Callable[[], tuple]) -> tuple:
        """Run ``call`` on the side stream and record its completion for ``slot``."""
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            received = call()
        self.done[slot].record(self.stream)
        return received

    def wait(self, slot: int, received: tuple) -> tuple:
        """Have the main stream wait for ``slot``'s dispatch, and keep its receive allocations alive for the GEMM."""
        current = torch.cuda.current_stream()
        current.wait_event(self.done[slot])
        for tensor in received[:3]:
            if isinstance(tensor, torch.Tensor):
                tensor.record_stream(current)
        return received


def slot_stream(device: torch.device) -> _SlotStream:
    """This device's side stream, created on first use."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _slot_streams:
        _slot_streams[index] = _SlotStream(device)
    return _slot_streams[index]


def on_wire_stream(like: torch.Tensor, call: Callable[[], object], warm: bool):
    """``call()`` on the priority wire stream when ``HALO_EP_WIRE_PRIORITY`` is set, ``like`` is on CUDA and the buffer set
    is ``warm`` (its first dispatch builds the arena on the main stream), else in place. The main stream waits for the
    result, so the order is the serial one."""
    if not WIRE_PRIORITY or not like.is_cuda or not warm:
        return call()
    stream = slot_stream(like.device)
    out = stream.issue(0, call)
    return stream.wait(0, out) if isinstance(out, tuple) else stream.wait(0, (out,))[0]


class WirePipeline:
    """One MoE layer's chunked dispatch, expert compute and combine. The next chunk's dispatch is issued before this
    chunk's GEMM so the two overlap, and the parts concatenate back in original token order."""

    def __init__(self, exchange: TokenExchange, owner, warm: set[int]):
        self._exchange = exchange
        self._owner = owner
        # Buffer sets already dispatched from, which the overlap needs before it can start; the layer keeps it, so it
        # outlives one forward.
        self._warm = warm

    def run(
        self,
        flat: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        compute: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, tuple], torch.Tensor],
        chunks: int,
        spans: Callable[[str], contextlib.AbstractContextManager],
    ) -> torch.Tensor:
        """Dispatch ``flat`` in chunks, run ``compute`` over each receive and combine each result."""
        bounds = chunk_bounds(flat.shape[0], chunks)
        stream = self._side_stream(flat)
        if stream is not None and self._warm != set(range(2)):
            # A buffer set's first dispatch builds its arena, and those allocations belong on the main stream, so a
            # layer's first forward runs its chunks in order and the overlap starts once both sets exist.
            stream = None
        issued = self._dispatch(flat, experts, weights, bounds[0], slot=0, stream=stream, spans=spans)
        parts: list[torch.Tensor] = []
        for index in range(len(bounds)):
            current, issued = issued, None
            if index + 1 < len(bounds):
                issued = self._dispatch(
                    flat, experts, weights, bounds[index + 1], slot=(index + 1) % 2, stream=stream, spans=spans
                )
            received = stream.wait(index % 2, current) if stream is not None else current
            recv_x, recv_topk_idx, recv_topk_weights, handle, counts = received
            with spans("ep.expert_compute"):
                out = compute(recv_x, recv_topk_idx, recv_topk_weights, counts)
            with spans("ep.combine"):
                self._exchange.select_slot(index % 2)
                parts.append(self._exchange.combine(out, recv_topk_weights, handle, owner=self._owner))
        self._warm.update({0, 1})
        # The whole-span path writes set 0, so a later unchunked forward must not inherit the last chunk's set.
        self._exchange.select_slot(0)
        return parts[0] if len(parts) == 1 else torch.cat(parts)

    def _dispatch(
        self,
        flat: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        bounds: tuple[int, int],
        *,
        slot: int,
        stream: _SlotStream | None,
        spans: Callable[[str], contextlib.AbstractContextManager],
    ) -> tuple:
        """Issue one chunk's dispatch on its buffer set, beside the previous chunk's expert compute."""
        start, end = bounds

        def issue() -> tuple:
            # Inside the call, so a span's events land on the stream that runs the dispatch.
            with spans("ep.dispatch"):
                self._exchange.select_slot(slot)
                return self._exchange.dispatch(
                    flat[start:end], experts[start:end], weights[start:end], owner=self._owner
                )

        return stream.issue(slot, issue) if stream is not None else issue()

    def _side_stream(self, flat: torch.Tensor) -> _SlotStream | None:
        """This device's side stream, or None off CUDA, where the chunks run in order and the parts still match."""
        return slot_stream(flat.device) if flat.is_cuda else None
