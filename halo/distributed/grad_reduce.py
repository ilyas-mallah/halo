"""Gradient all-reduce primitives for every post-backward sync path."""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import NamedTuple

import torch
import torch.distributed as dist

from halo.env import env_flag, env_positive_int
from halo.runtime.collectives import collective_device

logger = logging.getLogger(__name__)

# Flat-buffer cap for bucketed reduction: bounds the transient cat allocation while keeping collectives few.
GRAD_BUCKET_MB = env_positive_int("HALO_GRAD_BUCKET_MB", 256)
BUCKET_MAX_BYTES = GRAD_BUCKET_MB * 1024 * 1024
# Buckets in flight: after backward the only latency to hide is the sweep's own framing (cat, fp32
# upcast, scatter-back). Peak transient is this many flat buffers, 3x under ``fp32`` (bf16 flat + upcast).
BUCKET_MAX_INFLIGHT = 2


class _PendingChunk(NamedTuple):
    """One chunk's in-flight all-reduce: ``buf`` is ``flat`` or its fp32 upcast; ``scatter`` marks a
    concatenated ``flat`` that must be copied back into ``bucket``."""

    bucket: list[torch.Tensor]
    flat: torch.Tensor
    buf: torch.Tensor
    work: dist.Work
    scatter: bool


def _scale_and_write_back(buf: torch.Tensor, target: torch.Tensor, divisor: float | None) -> None:
    if divisor is not None:
        buf.div_(divisor)
    if buf is not target:
        target.copy_(buf)


def reduce_grad(
    grad: torch.Tensor,
    *,
    op: dist.ReduceOp = dist.ReduceOp.SUM,
    divisor: float | None = None,
    group: dist.ProcessGroup | None = None,
    fp32: bool = False,
) -> None:
    """All-reduce a gradient in place over ``group``, then divide by ``divisor`` if given. ``fp32`` reduces an fp32
    copy (FSDP2's ``reduce_dtype=fp32``), since a bf16 reduce loses ~10^4x precision."""
    t = grad if grad.is_contiguous() else grad.contiguous()
    buf = t.float() if fp32 and t.dtype != torch.float32 else t
    dist.all_reduce(buf, op=op, group=group)
    _scale_and_write_back(buf, t, divisor)
    if t is not grad:
        grad.copy_(t)


class _PendingGrad(NamedTuple):
    """One hook reduce in flight: ``buf`` is ``t`` or its fp32 upcast, ``t`` is ``grad`` or its contiguous copy."""

    grad: torch.Tensor
    t: torch.Tensor
    buf: torch.Tensor
    work: dist.Work
    divisor: float | None


# Reduces :func:`reduce_grad_async` launched and :func:`finish_async_grad_reduces` has not yet finished, in launch order
# and keyed by the gradient they hold. A step's backward and its sweep run on one thread.
_pending: dict[int, _PendingGrad] = {}
_async_failed = False
_announced = False


def async_hook_reduce_enabled() -> bool:
    """``HALO_ASYNC_HOOK_REDUCE=1``: the in-backward hooks launch their all-reduce asynchronously (default off)."""
    return env_flag("HALO_ASYNC_HOOK_REDUCE", False)


def announce_async_hook_reduce() -> None:
    """One warning per process, so a log shows which arm ran the lever."""
    global _announced
    if _announced:
        return
    _announced = True
    logger.warning(
        "HALO_ASYNC_HOOK_REDUCE=1: the router and replicated-parameter gradient all-reduces of the in-backward hooks run "
        "asynchronously and are waited on, then divided, at the start of the post-backward sweep, before the grad norm."
    )


def reduce_grad_async(
    grad: torch.Tensor,
    *,
    op: dist.ReduceOp = dist.ReduceOp.SUM,
    divisor: float | None = None,
    group: dist.ProcessGroup | None = None,
    fp32: bool = False,
) -> None:
    """:func:`reduce_grad` split in two: the all-reduce launches now with ``async_op=True`` (same collective, same
    buffer, same order on every rank) and the divide and write-back run in :func:`finish_async_grad_reduces`, which the
    sweep calls before anything reads the gradient. A launch that raises logs once, switches every later call to
    :func:`reduce_grad` and reduces this gradient eagerly, so the collective sequence a peer sees does not change."""
    global _async_failed
    if _async_failed:
        reduce_grad(grad, op=op, divisor=divisor, group=group, fp32=fp32)
        return
    if id(grad) in _pending:
        # A second hook fire on one gradient before the sweep: finish the first, as the eager hook would have.
        finish_async_grad_reduces()
    t = grad if grad.is_contiguous() else grad.contiguous()
    buf = t.float() if fp32 and t.dtype != torch.float32 else t
    try:
        work = dist.all_reduce(buf, op=op, group=group, async_op=True)
    except Exception:
        _async_failed = True
        logger.exception(
            "HALO_ASYNC_HOOK_REDUCE=1: the asynchronous all-reduce failed to launch; this and every later hook "
            "reduce takes the eager blocking path"
        )
        reduce_grad(grad, op=op, divisor=divisor, group=group, fp32=fp32)
        return
    _pending[id(grad)] = _PendingGrad(grad, t, buf, work, divisor)


def finish_async_grad_reduce_in_flight(grad: torch.Tensor | None) -> None:
    """Finish what is in flight when ``grad`` is among it: a gradient about to be accumulated into must not be read or
    written by an unfinished all-reduce. Nothing to do, and no call, for a gradient with none pending."""
    if grad is not None and id(grad) in _pending:
        finish_async_grad_reduces()


def finish_async_grad_reduces() -> int:
    """Wait for every reduce :func:`reduce_grad_async` launched, in launch order, then divide and write back as
    :func:`reduce_grad` does; returns how many. Stream ordered, no host sync. Safe to call with nothing in flight."""
    finished = 0
    while _pending:
        pending = _pending.pop(next(iter(_pending)))
        pending.work.wait()
        _scale_and_write_back(pending.buf, pending.t, pending.divisor)
        if pending.t is not pending.grad:
            pending.grad.copy_(pending.t)
        finished += 1
    return finished


class SumAcrossGroup(torch.autograd.Function):
    """In-place SUM all-reduce in forward, identity backward, for a partial output each rank of ``group`` holds a share
    of (a rowwise TP linear's, expert-TP's combined MoE output). Hand it a tensor nothing else reads."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, group):
        dist.all_reduce(x, group=group)
        ctx.mark_dirty(x)
        return x

    @staticmethod
    def backward(ctx, grad):
        return grad, None


class SumGradAcrossGroup(torch.autograd.Function):
    """Identity forward; SUM all-reduce of the gradient in backward, for an activation whose consumers are sharded over
    ``group`` (expert-TP's MoE input, TP's MLA rope rows). A hook on the weight would re-reduce per micro-step."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, group):
        ctx.group = group
        return x

    @staticmethod
    def backward(ctx, grad):
        grad = grad.contiguous()
        reduce_grad(grad, group=ctx.group)
        return grad, None


def agree_grad_presence(
    params: list[torch.nn.Parameter], group: dist.ProcessGroup | None = None
) -> list[torch.nn.Parameter]:
    """COLLECTIVE over ``group``: the ``params`` some rank has a gradient for, zero-filled where absent; the rest keep
    ``grad is None``. Grad presence is rank-local (a router tie-break, a text-only batch), so a sweep reducing only its
    own grads would skip a collective its peers enter. ``params`` must be the same list on every rank."""
    if not params:
        return []
    local = [p.grad is not None for p in params]
    device = collective_device()
    full = all(local)
    present = (
        torch.ones(len(params), dtype=torch.uint8, device=device)
        if full
        else torch.tensor(local, dtype=torch.uint8, device=device)
    )
    dist.all_reduce(present, op=dist.ReduceOp.MAX, group=group)
    if full:
        return list(params)
    entering = []
    for param, any_rank_has_grad in zip(params, present.tolist(), strict=True):
        if any_rank_has_grad:
            if param.grad is None:
                param.grad = torch.zeros_like(param)
            entering.append(param)
    return entering


def _launch_flat_chunk(
    bucket: list[torch.Tensor], *, op: dist.ReduceOp, group: dist.ProcessGroup | None, fp32: bool
) -> _PendingChunk:
    """Flatten one same-dtype chunk and start its all-reduce. A lone contiguous gradient (a fused expert above the
    bucket cap) reduces in its own storage, since ``torch.cat`` would cost two full copies."""
    if len(bucket) == 1 and bucket[0].is_contiguous():
        flat, scatter = bucket[0].view(-1), False
    else:
        flat, scatter = torch.cat([g.reshape(-1) for g in bucket]), True
    buf = flat.float() if fp32 and flat.dtype != torch.float32 else flat
    work = dist.all_reduce(buf, op=op, group=group, async_op=True)
    return _PendingChunk(bucket, flat, buf, work, scatter)


def _finish_flat_chunk(pending: _PendingChunk, *, divisor: float | None) -> None:
    pending.work.wait()
    _scale_and_write_back(pending.buf, pending.flat, divisor)
    if not pending.scatter:
        return
    offset = 0
    for g in pending.bucket:
        n = g.numel()
        g.copy_(pending.flat[offset : offset + n].view_as(g))
        offset += n


def reduce_grads_bucketed(
    grads: list[torch.Tensor],
    *,
    op: dist.ReduceOp = dist.ReduceOp.SUM,
    divisor: float | None = None,
    group: dist.ProcessGroup | None = None,
    fp32: bool = False,
) -> None:
    """Reduce many gradients in few collectives per dtype, numerically identical to :func:`reduce_grad` per tensor.
    Every rank of ``group`` must pass matching shapes in the same order so chunk boundaries line up."""
    if not grads:
        return
    by_dtype: dict[torch.dtype, list[torch.Tensor]] = defaultdict(list)
    for grad in grads:
        by_dtype[grad.dtype].append(grad)
    chunks: list[list[torch.Tensor]] = []
    for dtype in sorted(by_dtype, key=str):
        itemsize = torch.empty(0, dtype=dtype).element_size()
        max_numel = max(1, BUCKET_MAX_BYTES // itemsize)
        chunk: list[torch.Tensor] = []
        chunk_numel = 0
        for grad in by_dtype[dtype]:
            # A param above the cap forms its own chunk, never split, so offsets align.
            if chunk and chunk_numel + grad.numel() > max_numel:
                chunks.append(chunk)
                chunk, chunk_numel = [], 0
            chunk.append(grad)
            chunk_numel += grad.numel()
        if chunk:
            chunks.append(chunk)

    with torch.profiler.record_function("grad_sync.reduce_bucketed"):
        inflight: list[_PendingChunk] = []
        for chunk in chunks:
            inflight.append(_launch_flat_chunk(chunk, op=op, group=group, fp32=fp32))
            if len(inflight) >= BUCKET_MAX_INFLIGHT:
                _finish_flat_chunk(inflight.pop(0), divisor=divisor)
        for pending in inflight:
            _finish_flat_chunk(pending, divisor=divisor)
