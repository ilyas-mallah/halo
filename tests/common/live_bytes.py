"""Exact live bytes of every op output, the CPU stand-in for ``torch.cuda.memory_allocated`` that the
gradient-checkpointing plan's tests read."""

import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_map

from halo.callbacks.gradient_checkpointing_plan import MemoryReader


class LiveBytes(TorchDispatchMode):
    """Exact live bytes of every op output (released by storage weakref)."""

    def __init__(self):
        super().__init__()
        self.live, self.cur, self.peak = {}, 0, 0

    def _add(self, t):
        if isinstance(t, torch.Tensor):
            storage = t.untyped_storage()
            key = storage.data_ptr()
            if key not in self.live and storage.nbytes():
                self.live[key] = storage.nbytes()
                self.cur += storage.nbytes()
                self.peak = max(self.peak, self.cur)
                weakref.finalize(storage, self._free, key)

    def _free(self, key):
        self.cur -= self.live.pop(key, 0)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        tree_map(self._add, out)
        return out

    def reset_peak(self):
        self.peak = self.cur


def memory_reader(tracker: LiveBytes) -> MemoryReader:
    # The ledger has no caching allocator, so reserved equals allocated.
    return MemoryReader(lambda: tracker.cur, lambda: tracker.peak, lambda: tracker.peak, tracker.reset_peak, lambda: 0)
