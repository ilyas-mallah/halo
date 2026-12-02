"""Parameter updates that finish on a side stream under the next forward. A step queues each reader's update behind all
the work the main stream has done, records an event after it, and the reader's forward pre-hook makes the main stream
wait on that event, so a layer waits for its own parameters and for nothing else."""

from collections.abc import Callable, Iterable, Sequence
from functools import partial

import torch
from torch import Tensor, nn


class UpdateOverlap:
    """``readers`` are ``(module, parameters)`` in the order the forward reaches them; each module is the only reader
    of its parameters outside the optimizer, the checkpoint and the callers of :meth:`join`."""

    def __init__(self, readers: Sequence[tuple[nn.Module, Sequence[nn.Parameter]]], device: torch.device):
        self.stream = torch.cuda.Stream(device)
        self.reader_of = {id(p): i for i, (_, params) in enumerate(readers) for p in params}
        self._events: dict[int, torch.cuda.Event] = {}
        self._hooks = [
            module.register_forward_pre_hook(partial(self._wait_hook, i)) for i, (module, _) in enumerate(readers)
        ]

    def launch(self, updates: Sequence[tuple[int, Callable[[], None]]], held: Iterable[Tensor]) -> None:
        """Queue ``updates`` (reader index, update) in order on the side stream, after everything the current stream
        holds now: the gradients, the clip scale, the skip flag. ``held`` are tensors the updates read that the main
        stream may free first, so the allocator keeps each block until the side stream is past it."""
        self.stream.wait_stream(torch.cuda.current_stream(self.stream.device))
        with torch.cuda.stream(self.stream):
            for reader, update in updates:
                update()
                self._events[reader] = torch.cuda.Event()
                self._events[reader].record(self.stream)
        for tensor in held:
            if tensor.is_cuda:
                tensor.record_stream(self.stream)

    def join(self) -> None:
        """The current stream waits for every update queued so far: the call for a reader this class cannot hook."""
        torch.cuda.current_stream(self.stream.device).wait_stream(self.stream)

    def close(self) -> None:
        for hook in self._hooks:
            hook.remove()

    def _wait_hook(self, reader: int, module: nn.Module, args: tuple) -> None:
        if (event := self._events.get(reader)) is not None:
            torch.cuda.current_stream(self.stream.device).wait_event(event)
