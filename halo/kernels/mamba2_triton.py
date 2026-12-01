"""Chunked Mamba-2 SSD with grouped keys and a differentiable state carry."""

from collections.abc import Callable
from typing import Any, cast

import torch
import torch.nn.functional as F
import triton as tr
import triton.language as tl
from torch.autograd.function import once_differentiable

_CHUNK = 64
_STATE_TILE = 32
_jit = cast(Callable[..., Any], tr.jit)


@_jit
def _chunk_bounds(Layout, chunk, length, chunks_per_row, chunks, documents, T: tl.constexpr, PACKED: tl.constexpr):
    if PACKED:
        start = tl.load(Layout + documents + 1 + chunk)
        stop = tl.load(Layout + documents + 1 + chunks + chunk)
    else:
        row = chunk // chunks_per_row
        start = row * length + (chunk % chunks_per_row) * T
        stop = tl.minimum(start + T, (row + 1) * length)
    return start, stop


@_jit
def _dot(left, right, dtype: tl.constexpr):
    if dtype == tl.bfloat16:
        return tl.dot(left.to(tl.bfloat16), right.to(tl.bfloat16))
    return tl.dot(left.to(tl.float32), right.to(tl.float32), input_precision="tf32x3")


@_jit(do_not_specialize=["length", "chunks_per_row", "chunks", "documents"])
def _prepare(
    Log,
    Prefix,
    K,
    Q,
    Gram,
    Layout,
    length,
    chunks_per_row,
    chunks,
    documents,
    H: tl.constexpr,
    G: tl.constexpr,
    N: tl.constexpr,
    T: tl.constexpr,
    BN: tl.constexpr,
    R: tl.constexpr,
    PACKED: tl.constexpr,
):
    chunk, group = tl.program_id(0), tl.program_id(1)
    start, stop = _chunk_bounds(Layout, chunk, length, chunks_per_row, chunks, documents, T, PACKED)
    time = tl.arange(0, T)
    token = start + time
    member = tl.arange(0, R)
    head = group * (H // G) + member
    decay = tl.load(Log + token[:, None] * H + head[None, :], (token[:, None] < stop) & (member[None, :] < H // G), 0)
    tl.store(
        Prefix + (chunk * H + head[None, :]) * T + time[:, None], tl.cumsum(decay, axis=0), member[None, :] < H // G
    )
    q = _sequence_tile(Q, token, stop, group, N, G, BN)
    k = _sequence_tile(K, token, stop, group, N, G, BN)
    tl.store(Gram + (chunk * G + group) * T * T + time[:, None] * T + time[None, :], _dot(q, k.T, Q.dtype.element_ty))


@_jit(do_not_specialize=["length", "chunks_per_row", "chunks", "documents"])
def _summaries(
    V,
    Key,
    Prefix,
    Carry,
    Layout,
    length,
    chunks_per_row,
    chunks,
    documents,
    H: tl.constexpr,
    G: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    T: tl.constexpr,
    B: tl.constexpr,
    PACKED: tl.constexpr,
    REVERSE: tl.constexpr,
):
    chunk, head, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    pn: tl.constexpr = tl.cdiv(N, B)
    p = tile // pn * B + tl.arange(0, B)
    n = tile % pn * B + tl.arange(0, B)
    time = tl.arange(0, T)
    start, stop = _chunk_bounds(Layout, chunk, length, chunks_per_row, chunks, documents, T, PACKED)
    token = start + time
    prefix = Prefix + (chunk * H + head) * T
    decay = tl.load(prefix + time)
    if not REVERSE:
        decay = tl.load(prefix + T - 1) - decay
    value = tl.load(V + (token[None, :] * H + head) * P + p[:, None], (token[None, :] < stop) & (p[:, None] < P), 0)
    group = head // (H // G)
    key = tl.load(Key + (token[:, None] * G + group) * N + n[None, :], (token[:, None] < stop) & (n[None, :] < N), 0)
    summary = _dot(value * tl.exp(decay)[None, :], key, Key.dtype.element_ty)
    state = Carry + (chunk * H + head).to(tl.int64) * P * N + p[:, None] * N + n[None, :]
    tl.store(state, summary, (p[:, None] < P) & (n[None, :] < N))


@_jit(do_not_specialize=["chunks_per_row"])
def _carry(
    Prefix,
    Layout,
    Carry,
    Start,
    End,
    ForwardStart,
    Edge,
    chunks_per_row,
    H: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    T: tl.constexpr,
    B: tl.constexpr,
    PACKED: tl.constexpr,
    REVERSE: tl.constexpr,
    HAS_START: tl.constexpr,
    HAS_END: tl.constexpr,
):
    doc, head, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    pn: tl.constexpr = tl.cdiv(N, B)
    p = tile // pn * B + tl.arange(0, B)
    n = tile % pn * B + tl.arange(0, B)
    cell = p[:, None] * N + n[None, :]
    mask = (p[:, None] < P) & (n[None, :] < N)
    doc_offset = (doc * H + head).to(tl.int64) * P * N + cell
    if PACKED:
        first = tl.load(Layout + doc)
        last = tl.load(Layout + doc + 1)
    else:
        first = doc * chunks_per_row
        last = first + chunks_per_row
    state = tl.full((B, B), 0, tl.float32)
    if HAS_START:
        state = tl.load(Start + doc_offset, mask, 0).to(tl.float32)
    for step in range(last - first):
        chunk = last - step - 1 if REVERSE else first + step
        index = chunk * H + head
        offset = index.to(tl.int64) * P * N + cell
        summary = tl.load(Carry + offset, mask, 0)
        tl.store(Carry + offset, state, mask)
        decay = tl.exp(tl.load(Prefix + index * T + T - 1))
        if REVERSE:
            before = tl.load(ForwardStart + offset, mask, 0)
            inner = tl.sum(tl.sum(state * before, axis=1), axis=0)
            tl.store(Edge + index * (tl.cdiv(P, B) * pn) + tile, inner * decay)
        state = state * decay + summary
    if HAS_END:
        tl.store(End + doc_offset, state, mask)


@_jit
def _sequence_tile(Input, token, stop, lane, width, n_lanes, lanes: tl.constexpr):
    column = tl.arange(0, lanes)
    return tl.load(
        Input + (token[:, None].to(tl.int64) * n_lanes + lane) * width + column[None, :],
        (token[:, None] < stop) & (column[None, :] < width),
        0,
    )


@_jit
def _state_tile(States, index, P: tl.constexpr, N: tl.constexpr, BP: tl.constexpr, BN: tl.constexpr):
    p, n = tl.arange(0, BP), tl.arange(0, BN)
    return tl.load(
        States + index.to(tl.int64) * P * N + p[:, None] * N + n[None, :], (p[:, None] < P) & (n[None, :] < N), 0
    )


@_jit(do_not_specialize=["length", "chunks_per_row", "chunks", "documents"])
def _output(
    V,
    Q,
    Gram,
    Prefix,
    Before,
    Y,
    Layout,
    length,
    chunks_per_row,
    chunks,
    documents,
    H: tl.constexpr,
    G: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    T: tl.constexpr,
    BP: tl.constexpr,
    BN: tl.constexpr,
    PACKED: tl.constexpr,
):
    chunk, head = tl.program_id(0), tl.program_id(1)
    index = chunk * H + head
    start, stop = _chunk_bounds(Layout, chunk, length, chunks_per_row, chunks, documents, T, PACKED)
    time = tl.arange(0, T)
    token = start + time
    group = head // (H // G)
    q = _sequence_tile(Q, token, stop, group, N, G, BN)
    v = _sequence_tile(V, token, stop, head, P, H, BP)
    prefix = tl.load(Prefix + index * T + time)
    gram = tl.load(Gram + (chunk * G + group) * T * T + time[:, None] * T + time[None, :])
    decay = tl.exp(tl.where(time[:, None] >= time[None, :], prefix[:, None] - prefix[None, :], -float("inf")))
    local = _dot(gram * decay, v, Q.dtype.element_ty)
    state = _state_tile(Before, index, P, N, BP, BN)
    output = local + tl.exp(prefix)[:, None] * _dot(q, state.T, Q.dtype.element_ty)
    p = tl.arange(0, BP)
    tl.store(Y + (token[:, None] * H + head) * P + p[None, :], output, (token[:, None] < stop) & (p[None, :] < P))


@_jit(do_not_specialize=["length", "chunks_per_row", "chunks", "documents"])
def _gradients(
    V,
    K,
    Q,
    Gram,
    Prefix,
    Before,
    After,
    Edge,
    DY,
    DV,
    DK,
    DQ,
    DLog,
    Layout,
    length,
    chunks_per_row,
    chunks,
    documents,
    H: tl.constexpr,
    G: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    T: tl.constexpr,
    BP: tl.constexpr,
    BN: tl.constexpr,
    NS: tl.constexpr,
    BE: tl.constexpr,
    PACKED: tl.constexpr,
    QUERY: tl.constexpr,
):
    chunk, head = tl.program_id(0), tl.program_id(1)
    index = chunk * H + head
    start, stop = _chunk_bounds(Layout, chunk, length, chunks_per_row, chunks, documents, T, PACKED)
    time = tl.arange(0, T)
    token = start + time
    group = head // (H // G)
    v = _sequence_tile(V, token, stop, head, P, H, BP)
    dy = _sequence_tile(DY, token, stop, head, P, H, BP)
    prefix = tl.load(Prefix + index * T + time)
    decay = tl.exp(tl.where(time[:, None] >= time[None, :], prefix[:, None] - prefix[None, :], -float("inf")))
    n = tl.arange(0, BN)
    key_offset = (token[:, None] * H + head) * N + n[None, :]
    key_mask = (token[:, None] < stop) & (n[None, :] < N)
    ds = _dot(dy, v.T, Q.dtype.element_ty) * decay
    if QUERY:
        q = _sequence_tile(Q, token, stop, group, N, G, BN)
        k = _sequence_tile(K, token, stop, group, N, G, BN)
        before = _state_tile(Before, index, P, N, BP, BN)
        incoming = tl.exp(prefix)[:, None] * _dot(dy, before, Q.dtype.element_ty)
        dq = _dot(ds, k, Q.dtype.element_ty) + incoming
        tl.store(DQ + key_offset, dq, key_mask)
        tl.store(DLog + token * H + head, tl.sum(q.to(tl.float32) * incoming, axis=1), token < stop)
    else:
        q = _sequence_tile(Q, token, stop, group, N, G, BN)
        k = _sequence_tile(K, token, stop, group, N, G, BN)
        after = _state_tile(After, index, P, N, BP, BN)
        tail = tl.exp(tl.load(Prefix + index * T + T - 1) - prefix)[:, None]
        dk = _dot(ds.T, q, Q.dtype.element_ty) + tail * _dot(v, after, Q.dtype.element_ty)
        tl.store(DK + key_offset, dk, key_mask)
        gram = tl.load(Gram + (chunk * G + group) * T * T + time[:, None] * T + time[None, :])
        outgoing = tail * _dot(k, after.T, Q.dtype.element_ty)
        dv = _dot((gram * decay).T, dy, Q.dtype.element_ty) + outgoing
        p = tl.arange(0, BP)
        tl.store(DV + (token[:, None] * H + head) * P + p[None, :], dv, (token[:, None] < stop) & (p[None, :] < P))
        # A token's own write carries no decay, so the diagonal contributes zero.
        mix = tl.where(time[:, None] > time[None, :], gram * ds, 0)
        incoming = tl.load(DLog + token * H + head, token < stop, 0)
        token_inner = tl.sum(mix, axis=1) - tl.sum(mix, axis=0) + incoming
        outgoing_inner = tl.sum(v * outgoing, axis=1)
        # A state's write decays only at the later steps on its path out of the chunk.
        outgoing_prefix = tl.cumsum(outgoing_inner) - outgoing_inner
        edge = tl.arange(0, BE)
        boundary = tl.sum(tl.load(Edge + index * NS + edge, edge < NS, 0), axis=0)
        dlog = tl.cumsum(token_inner, reverse=True) + outgoing_prefix + boundary
        tl.store(DLog + token * H + head, dlog, token < stop)


def _layout(batch, length, cu_seqlens, cu_seqlens_cpu, device):
    chunks_per_row = tr.cdiv(length, _CHUNK)
    if cu_seqlens is None:
        return None, batch * chunks_per_row, batch, chunks_per_row
    offsets = (cu_seqlens if cu_seqlens_cpu is None else cu_seqlens_cpu).tolist()
    if not offsets or offsets[0] != 0 or offsets[-1] != batch * length:
        raise ValueError("cu_seqlens must span the flattened input rows")
    starts, stops, documents = [], [], [0]
    for start, stop in zip(offsets, offsets[1:], strict=False):
        if start >= stop:
            raise ValueError("cu_seqlens must define nonempty sequences")
        starts.extend(range(start, stop, _CHUNK))
        stops.extend(min(token + _CHUNK, stop) for token in range(start, stop, _CHUNK))
        documents.append(len(starts))
    packed = torch.tensor(documents + starts + stops, dtype=torch.int32, device=device)
    return packed, len(starts), len(documents) - 1, chunks_per_row


class _SSD(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v, k, q, log, initial, layout, chunks, docs, chunks_per_row, output_final):
        _, length, heads, width = v.shape
        groups, state = k.shape[-2:]
        bp, bn = max(16, tr.next_power_of_2(width)), max(16, tr.next_power_of_2(state))
        tiles = tr.cdiv(width, _STATE_TILE) * tr.cdiv(state, _STATE_TILE)
        dims = (heads, groups, width, state, _CHUNK)
        packed = layout is not None
        bounds = (layout, length, chunks_per_row, chunks, docs)
        grid = (chunks, heads)
        prefix = v.new_empty((chunks, heads, _CHUNK))
        gram = v.new_empty((chunks, groups, _CHUNK, _CHUNK))
        before = v.new_empty((chunks, heads, width, state))
        final = v.new_empty((docs, heads, width, state))
        y = torch.empty_like(v)
        _prepare[(chunks, groups)](
            log,
            prefix,
            k,
            q,
            gram,
            *bounds,
            heads,
            groups,
            state,
            _CHUNK,
            bn,
            tr.next_power_of_2(heads // groups),
            packed,
        )
        _summaries[(*grid, tiles)](v, k, prefix, before, *bounds, *dims, _STATE_TILE, packed, False)
        _carry[(docs, heads, tiles)](
            prefix,
            layout,
            before,
            initial,
            final,
            None,
            None,
            chunks_per_row,
            heads,
            width,
            state,
            _CHUNK,
            _STATE_TILE,
            packed,
            False,
            initial is not None,
            True,
        )
        _output[grid](v, q, gram, prefix, before, y, *bounds, *dims, bp, bn, packed, num_warps=8)
        ctx.save_for_backward(v, k, q, gram, prefix, before, layout)
        ctx.shape = chunks, docs, chunks_per_row
        ctx.set_materialize_grads(False)
        return y, final if output_final else None

    @staticmethod
    @once_differentiable
    def backward(ctx, dy, dfinal):
        v, k, q, gram, prefix, before, layout = ctx.saved_tensors
        batch, length, heads, width = v.shape
        groups, state = k.shape[-2:]
        chunks, docs, chunks_per_row = ctx.shape
        bp, bn = max(16, tr.next_power_of_2(width)), max(16, tr.next_power_of_2(state))
        tiles = tr.cdiv(width, _STATE_TILE) * tr.cdiv(state, _STATE_TILE)
        dims = (heads, groups, width, state, _CHUNK)
        packed = layout is not None
        bounds = (layout, length, chunks_per_row, chunks, docs)
        grid = (chunks, heads)
        dy = torch.zeros_like(v) if dy is None else dy.contiguous()
        dfinal = None if dfinal is None else dfinal.contiguous()
        dinitial = v.new_empty((docs, heads, width, state)) if ctx.needs_input_grad[4] else None
        after = torch.empty_like(before)
        edge = v.new_empty((chunks, heads, tiles))
        dv = torch.empty_like(v)
        dk = v.new_empty((batch, length, heads, state), dtype=k.dtype)
        dq = torch.empty_like(dk, dtype=q.dtype)
        dlog = v.new_empty((batch, length, heads))
        _summaries[(*grid, tiles)](dy, q, prefix, after, *bounds, *dims, _STATE_TILE, packed, True)
        _carry[(docs, heads, tiles)](
            prefix,
            layout,
            after,
            dfinal,
            dinitial,
            before,
            edge,
            chunks_per_row,
            heads,
            width,
            state,
            _CHUNK,
            _STATE_TILE,
            packed,
            True,
            dfinal is not None,
            dinitial is not None,
        )
        for query in (True, False):
            _gradients[grid](
                v,
                k,
                q,
                gram,
                prefix,
                before,
                after,
                edge,
                dy,
                dv,
                dk,
                dq,
                dlog,
                *bounds,
                *dims,
                bp,
                bn,
                tiles,
                tr.next_power_of_2(tiles),
                packed,
                query,
                num_warps=8,
            )
        group_shape = (batch, length, groups, heads // groups, state)
        dk = dk.reshape(group_shape).sum(dim=3, dtype=torch.float32).to(k.dtype)
        dq = dq.reshape(group_shape).sum(dim=3, dtype=torch.float32).to(q.dtype)
        return dv, dk, dq, dlog, dinitial, None, None, None, None, None


def mamba2_scan(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    dt_bias: torch.Tensor,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
    initial_states: torch.Tensor | None = None,
    return_final_states: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    cu_seqlens_cpu: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Scan x [batch, length, heads, width] and grouped B and C [batch, length, groups, state].

    Each row or span in cu_seqlens starts independently. Optional states are [sequences, heads, width, state].
    The output and final state are fp32.
    """
    batch, length, heads, width = hidden_states.shape
    if not hidden_states.is_cuda:
        raise ValueError("The Triton Mamba-2 scan requires CUDA inputs")
    if not length or not batch:
        raise ValueError("The Triton Mamba-2 scan requires nonempty rows")
    if B.ndim != 4 or B.shape[:2] != (batch, length) or B.shape != C.shape or not B.shape[2] or heads % B.shape[2]:
        raise ValueError("B and C must share the input's rows and length, with a group count that divides the heads")
    if dt.shape != (batch, length, heads) or any(tensor.shape != (heads,) for tensor in (A, D, dt_bias)):
        raise ValueError("dt needs a value per token and head, and A, D and dt_bias need one value per head")
    dt = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dt = F.softplus(dt)
    dt = dt.clamp(min=dt_limit[0], max=dt_limit[1]).float()
    x = hidden_states.float()
    v = (x * dt[..., None]).contiguous()
    log = (A.float() * dt).contiguous()
    layout = _layout(batch, length, cu_seqlens, cu_seqlens_cpu, hidden_states.device)
    if initial_states is not None and initial_states.shape != (layout[2], heads, width, B.shape[-1]):
        raise ValueError("initial_states must provide one state per sequence and head")
    initial = None if initial_states is None else initial_states.float().contiguous()
    y, final = _SSD.apply(v, B.contiguous(), C.contiguous(), log, initial, *layout, return_final_states)
    return y + D[..., None] * x, final


def warm_mamba2_scan(
    device: torch.device, dtype: torch.dtype, heads: int, width: int, groups: int, state: int
) -> None:
    """Compile dense and packed training launches and the dense cache-state variant."""
    length = _CHUNK * 2
    with torch.cuda.device(device):
        value = torch.zeros(1, length, heads, width, device=device, dtype=torch.float32, requires_grad=True)
        key = torch.zeros(1, length, groups, state, device=device, dtype=dtype, requires_grad=True)
        decay = torch.zeros(1, length, heads, device=device, dtype=torch.float32, requires_grad=True)
        edges = torch.tensor([0, _CHUNK - 1, length])
        for offsets in (None, edges):
            layout = _layout(1, length, offsets, offsets, device)
            output, _ = _SSD.apply(value, key, key, decay, None, *layout, False)
            torch.autograd.grad(output.sum(), (value, key, decay))
        layout = _layout(1, length, None, None, device)
        initial = value.new_zeros((1, heads, width, state), requires_grad=True)
        output, final = _SSD.apply(value, key, key, decay, initial, *layout, True)
        torch.autograd.grad(output.sum() + final.sum(), (value, key, decay, initial))
