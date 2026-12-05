"""Deferred expert weight gradient behind ``HALO_GEMMA_DEFERRED_WGRAD``.

The expert grouped GEMM's backward (``halo/kernels/grouped_mm.py``) returns the input gradient and the weight gradient
in one node. Here the node returns the input gradient alone and queues the weight gradient; the DeepEP dispatch
backward (the heavy wire half) launches the queue on a side stream before its combine and makes the main stream wait
for it right after, so the two weight gradient GEMMs run under the combine. The weight gradient lands in ``param.grad``
as autograd's ``AccumulateGrad`` would write it (a fresh tensor, or an in-place ``add_`` onto an existing one), so
the result equals the fused backward bit for bit. A param with two live forward uses, a layer that cannot take the
extra memory, a non-plain-bf16 weight or a double backward all keep the fused path, and say so once.
"""

from __future__ import annotations

import logging
import os
import weakref
from collections import Counter
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function

from halo.env import env_flag
from halo.kernels.grouped_mm import grouped_mm_grads

logger = logging.getLogger(__name__)


def is_global_main_process() -> bool:
    """Rank 0 of the live process group, or the only process; the kernels layer reads no runtime module."""
    return not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0


DEFERRED_WGRAD_ENV = "HALO_GEMMA_DEFERRED_WGRAD"
# Memory the queue keeps free beyond its own retained tensors: the driver's free bytes plus the allocator's cached free
# bytes must cover the layer's extra, and this much more.
HEADROOM_RESERVE_BYTES = int(1.5 * 2**30)

# What the switch did this process: how many weight gradients ran deferred, and per reason how many stayed fused.
STATS: Counter = Counter()
_warned_reasons: set[str] = set()


def deferred_wgrad_mode() -> int:
    """0 off, 1 launch the weight gradients before the combine, 2 record the ready event before the combine and launch
    them after the combine is issued. Read per call, so a test or a launch command decides without a reload."""
    raw = os.environ.get(DEFERRED_WGRAD_ENV, "").strip()
    return 2 if raw == "2" else int(env_flag(DEFERRED_WGRAD_ENV))


def deferred_wgrad_enabled() -> bool:
    return deferred_wgrad_mode() > 0


def note_fused(reason: str) -> None:
    """Count a weight gradient that stayed in the fused backward, and say why once on rank 0."""
    STATS[f"fused:{reason}"] += 1
    if reason not in _warned_reasons:
        _warned_reasons.add(reason)
        if is_global_main_process():
            logger.warning(
                f"{DEFERRED_WGRAD_ENV}=1: an expert weight gradient stays in the fused backward ({reason})."
            )


class StreamRuntime:
    """The CUDA side of the stream protocol: one side stream per device, events between it and the main stream."""

    def __init__(self, device: torch.device):
        self.device = device
        self._side: torch.cuda.Stream | None = None

    def current(self) -> Any:
        return torch.cuda.current_stream(self.device)

    def side(self) -> Any:
        if self._side is None:
            self._side = torch.cuda.Stream(device=self.device)
        return self._side

    def record(self, stream: Any) -> Any:
        event = torch.cuda.Event()
        event.record(stream)
        return event

    def wait(self, stream: Any, event: Any) -> None:
        stream.wait_event(event)

    def on(self, stream: Any) -> AbstractContextManager:
        return torch.cuda.stream(stream)

    def headroom_bytes(self) -> int:
        """Bytes a new allocation can use: the driver's free memory and the allocator's cached free blocks."""
        free, _ = torch.cuda.mem_get_info(self.device)
        stats = torch.cuda.memory_stats(self.device)
        return free + stats["reserved_bytes.all.current"] - stats["allocated_bytes.all.current"]


class InlineRuntime:
    """No streams (CPU): the protocol's calls are no-ops and the side work runs in place, in launch order."""

    def __init__(self, device: torch.device):
        self.device = device

    def current(self) -> Any:
        return "main"

    def side(self) -> Any:
        return "side"

    def record(self, stream: Any) -> Any:
        return object()

    def wait(self, stream: Any, event: Any) -> None:
        return None

    def on(self, stream: Any) -> AbstractContextManager:
        return nullcontext()

    def headroom_bytes(self) -> int:
        return 2**62


def _default_runtime(device: torch.device) -> Any:
    return StreamRuntime(device) if device.type == "cuda" else InlineRuntime(device)


# Replaced by a test with a recording runtime.
runtime_factory = _default_runtime


@dataclass
class WgradJob:
    param: nn.Parameter
    mat_a: torch.Tensor
    grad_output: torch.Tensor
    offs: torch.Tensor
    dest: torch.Tensor | None = None

    @property
    def retained_bytes(self) -> int:
        """What the job keeps alive past its autograd node, plus the side stream's temporary gradient."""
        return sum(t.numel() * t.element_size() for t in (self.mat_a, self.grad_output, self.param))


class WgradQueue:
    """One device's pending and in flight weight gradients, and the event order between the main and the side stream:
    ``launch`` waits the side stream on the main stream's work so far, runs the weight gradients there and records a
    done event; ``join`` makes the main stream wait on that event, then drops the retained tensors."""

    def __init__(self, device: torch.device):
        self.device = device
        self.rt = runtime_factory(device)
        self.main: Any = None
        self.pending: list[WgradJob] = []
        self.inflight: list[WgradJob] = []
        self.done: Any = None
        self.ready: Any = None
        self.armed = False
        self._pending_bytes = 0

    def try_defer(self, job: WgradJob) -> bool:
        """Queue ``job`` and return True, or return False (fused backward) when it cannot be queued here."""
        if torch.is_grad_enabled():
            note_fused("double backward")
            return False
        need = job.retained_bytes
        if self._pending_bytes + need + HEADROOM_RESERVE_BYTES > self.rt.headroom_bytes():
            note_fused("not enough free memory for the retained tensors")
            return False
        if not self.armed:
            try:
                torch.autograd.Variable._execution_engine.queue_callback(self._drain)
            except RuntimeError:
                note_fused("no backward pass to join at")
                return False
            self.armed = True
        if self.main is None:
            self.main = self.rt.current()
        self.pending.append(job)
        self._pending_bytes += need
        if not STATS["deferred"] and is_global_main_process():
            logger.info(
                f"{DEFERRED_WGRAD_ENV}={deferred_wgrad_mode()}: expert weight gradients run on a side stream beside the "
                f"dispatch backward's combine (CUDA_DEVICE_MAX_CONNECTIONS={os.environ.get('CUDA_DEVICE_MAX_CONNECTIONS')})."
            )
        STATS["deferred"] += 1
        return True

    def mark(self) -> None:
        """Record the main stream's ready event now, so a launch after the combine does not wait on the combine."""
        if self.pending and self.ready is None:
            self._allocate_destinations()
            self.ready = self.rt.record(self.main)

    def _allocate_destinations(self) -> None:
        for job in self.pending:
            if job.dest is None and job.param.grad is None:
                # On the main stream's pool, as a fused backward's gradient is: a side pool would keep it reserved.
                job.dest = torch.empty_like(job.param)

    def launch(self) -> None:
        """Run every pending weight gradient on the side stream, after the main stream's ready event."""
        if not self.pending:
            return
        rt = self.rt
        self.mark()
        side = rt.side()
        rt.wait(side, self.ready)
        self.ready = None
        with rt.on(side), torch.no_grad():
            for job in self.pending:
                _, grad_b = grouped_mm_grads(job.mat_a, job.param, job.grad_output, job.offs, False, True)
                if job.dest is not None:
                    job.dest.copy_(grad_b)
                    job.param.grad = job.dest
                else:
                    job.param.grad.add_(grad_b)
        self.done = rt.record(side)
        self.inflight += self.pending
        self.pending = []
        self._pending_bytes = 0

    def join(self) -> None:
        """Make the main stream wait for the side stream's weight gradients and release what they held."""
        if not self.inflight:
            return
        self.rt.wait(self.main, self.done)
        self.inflight = []
        self.done = None

    def _drain(self) -> None:
        """End of the backward pass: whatever no dispatch backward launched runs now, and everything is joined."""
        self.armed = False
        if self.pending:
            note_fused("launched at the end of backward, not under a combine")
        self.launch()
        self.join()
        self.main = None


_queues: dict[torch.device, WgradQueue] = {}


def _queue(device: torch.device) -> WgradQueue:
    queue = _queues.get(device)
    if queue is None:
        queue = _queues[device] = WgradQueue(device)
    return queue


def before_combine(device: torch.device) -> None:
    """Called by the dispatch backward before its combine: launch the queue (mode 1) or mark its ready event (mode 2)."""
    queue = _queues.get(device)
    if queue is None:
        return
    if deferred_wgrad_mode() == 2:
        queue.mark()
    else:
        queue.launch()


def after_combine(device: torch.device) -> None:
    """Called by the dispatch backward after its combine is issued: launch a marked queue (mode 2), then make the main
    stream wait for the side stream."""
    queue = _queues.get(device)
    if queue is not None:
        queue.launch()
        queue.join()


class _Use:
    """One forward use of a weight. Two uses live at once leave autograd's sum order to autograd: both go fused."""

    def __init__(self, param: nn.Parameter):
        self.param = param
        self.deferred = True
        self.released = False

    def release(self) -> None:
        self.released = True


_live_uses: dict[int, list[weakref.ref]] = {}


def _begin_use(param: nn.Parameter) -> _Use:
    use = _Use(param)
    # A use whose graph was freed without a backward is dead through its weak reference.
    live = [ref for ref in _live_uses.get(id(param), []) if (u := ref()) is not None and not u.released]
    if live:
        use.deferred = False
        for ref in live:
            if (other := ref()) is not None:
                other.deferred = False
        note_fused("the weight has two live forward uses")
    live.append(weakref.ref(use))
    _live_uses[id(param)] = live
    return use


class _DeferredWgradGroupedMM(Function):
    """``grouped_mm`` whose backward returns the input gradient and queues the weight gradient."""

    @staticmethod
    def forward(ctx, mat_a, mat_b, offs, use):
        if offs is not None:
            offs = offs.to(torch.int32)
        ctx.save_for_backward(mat_a, offs)
        ctx.use = use
        return F.grouped_mm(mat_a, mat_b, offs=offs)

    @staticmethod
    def backward(ctx, grad_output):
        mat_a, offs = ctx.saved_tensors
        use = ctx.use
        use.release()
        param = use.param
        needs_a, needs_b = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        grad_a = grouped_mm_grads(mat_a, param, grad_output, offs, True, False)[0] if needs_a else None
        if not needs_b:
            return grad_a, None, None, None
        if use.deferred and _queue(param.device).try_defer(WgradJob(param, mat_a, grad_output, offs)):
            return grad_a, None, None, None
        return grad_a, grouped_mm_grads(mat_a, param, grad_output, offs, False, True)[1], None, None


def deferred_grouped_mm(mat_a: torch.Tensor, param: nn.Parameter, *, offs: torch.Tensor | None = None) -> torch.Tensor:
    """``grouped_mm(mat_a, param, offs=offs)`` with the weight gradient deferred; ``param`` is a leaf the caller checked
    with :func:`deferral_refusal`."""
    return _DeferredWgradGroupedMM.apply(mat_a, param, offs, _begin_use(param))


def deferral_refusal(
    param: Any, mat_a: torch.Tensor, out_dtype: torch.dtype, *, lowp: bool, paused: bool
) -> str | None:
    """Why this projection keeps the fused backward, or None when its weight gradient can be deferred."""
    if paused:
        return "kernel warm-up"
    if not torch.is_grad_enabled():
        return "no grad"
    if lowp:
        return "low precision experts"
    if type(param) is not nn.Parameter or not param.requires_grad or param.dtype != out_dtype:
        return "the weight is not a plain parameter of the compute dtype"
    if param._backward_hooks or getattr(param, "_post_accumulate_grad_hooks", None):
        return "the weight carries a gradient hook"
    if mat_a.device != param.device:
        return "operands on two devices"
    return None
