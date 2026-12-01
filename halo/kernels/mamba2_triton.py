"""Chunked Mamba-2 SSD with grouped keys and a differentiable state carry."""

import torch
import torch.nn.functional as F
import triton as tr
import triton.language as tl
from torch.autograd.function import once_differentiable

_CHUNK = 64
_STATE_TILE = 32


@tr.jit
def _chunk_bounds(Layout, chunk, length, chunks_per_row, chunks, documents, T: tl.constexpr, PACKED: tl.constexpr):
    if PACKED:
        start = tl.load(Layout + documents + 1 + chunk)
        stop = tl.load(Layout + documents + 1 + chunks + chunk)
    else:
        row = chunk // chunks_per_row
        start = row * length + (chunk % chunks_per_row) * T
        stop = tl.minimum(start + T, (row + 1) * length)
    return start, stop


@tr.jit
def _dot(left, right):
    if left.dtype == right.dtype and (left.dtype == tl.bfloat16 or left.dtype == tl.float16):
        return tl.dot(left, right)
    return tl.dot(left.to(tl.float32), right.to(tl.float32), input_precision="tf32x3")


@tr.jit(do_not_specialize=["length", "chunks_per_row", "chunks", "documents"])
def _prefix(
    Log,
    Prefix,
    Layout,
    length,
    chunks_per_row,
    chunks,
    documents,
    H: tl.constexpr,
    T: tl.constexpr,
    PACKED: tl.constexpr,
):
    chunk, head = tl.program_id(0), tl.program_id(1)
    start, stop = _chunk_bounds(Layout, chunk, length, chunks_per_row, chunks, documents, T, PACKED)
    time = tl.arange(0, T)
    decay = tl.load(Log + (start + time) * H + head, start + time < stop, 0)
    tl.store(Prefix + (chunk * H + head) * T + time, tl.cumsum(decay))


@tr.jit(do_not_specialize=["length", "chunks_per_row", "chunks", "documents"])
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
    summary = _dot(value * tl.exp(decay)[None, :], key)
    state = Carry + (chunk * H + head) * P * N + p[:, None] * N + n[None, :]
    tl.store(state, summary, (p[:, None] < P) & (n[None, :] < N))


@tr.jit(do_not_specialize=["chunks_per_row"])
def _carry(
    Prefix,
    Layout,
    Carry,
    Start,
    End,
    ForwardStart,
    ForwardEnd,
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
    doc_offset = (doc * H + head) * P * N + cell
    if PACKED:
        first = tl.load(Layout + doc)
        last = tl.load(Layout + doc + 1)
    else:
        first = doc * chunks_per_row
        last = first + chunks_per_row
    state = tl.full((B, B), 0, tl.float32)
    if HAS_START:
        state = tl.load(Start + doc_offset, mask, 0).to(tl.float32)
    if REVERSE:
        after = tl.load(ForwardEnd + doc_offset, mask, 0)
    for step in range(last - first):
        chunk = last - step - 1 if REVERSE else first + step
        index = chunk * H + head
        offset = index * P * N + cell
        summary = tl.load(Carry + offset, mask, 0)
        tl.store(Carry + offset, state, mask)
        if REVERSE:
            inner = tl.sum(tl.sum(state * after, axis=1), axis=0)
            tl.store(Edge + index * (tl.cdiv(P, B) * pn) + tile, inner)
            after = tl.load(ForwardStart + offset, mask, 0)
        decay = tl.exp(tl.load(Prefix + index * T + T - 1))
        state = state * decay + summary
    if HAS_END:
        tl.store(End + doc_offset, state, mask)


@tr.jit
def _sequence_tile(Input, token, stop, lane, width, n_lanes, lanes: tl.constexpr):
    column = tl.arange(0, lanes)
    return tl.load(
        Input + (token[:, None] * n_lanes + lane) * width + column[None, :],
        (token[:, None] < stop) & (column[None, :] < width),
        0,
    )


@tr.jit
def _state_tile(States, index, P: tl.constexpr, N: tl.constexpr, BP: tl.constexpr, BN: tl.constexpr):
    p, n = tl.arange(0, BP), tl.arange(0, BN)
    return tl.load(States + index * P * N + p[:, None] * N + n[None, :], (p[:, None] < P) & (n[None, :] < N), 0)


@tr.jit(do_not_specialize=["length", "chunks_per_row", "chunks", "documents"])
def _output(
    V,
    K,
    Q,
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
    k = _sequence_tile(K, token, stop, group, N, G, BN)
    v = _sequence_tile(V, token, stop, head, P, H, BP)
    prefix = tl.load(Prefix + index * T + time)
    decay = tl.exp(tl.where(time[:, None] >= time[None, :], prefix[:, None] - prefix[None, :], -float("inf")))
    local = _dot(_dot(q, k.T) * decay, v)
    state = _state_tile(Before, index, P, N, BP, BN)
    output = local + tl.exp(prefix)[:, None] * _dot(q, state.T)
    p = tl.arange(0, BP)
    tl.store(Y + (token[:, None] * H + head) * P + p[None, :], output, (token[:, None] < stop) & (p[None, :] < P))


@tr.jit(do_not_specialize=["length", "chunks_per_row", "chunks", "documents"])
def _gradients(
    V,
    K,
    Q,
    Prefix,
    Before,
    After,
    Edge,
    Y,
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
    ds = _dot(dy, v.T) * decay
    if QUERY:
        k = _sequence_tile(K, token, stop, group, N, G, BN)
        before = _state_tile(Before, index, P, N, BP, BN)
        dq = _dot(ds, k) + tl.exp(prefix)[:, None] * _dot(dy, before)
        tl.store(DQ + key_offset, dq, key_mask)
    else:
        q = _sequence_tile(Q, token, stop, group, N, G, BN)
        k = _sequence_tile(K, token, stop, group, N, G, BN)
        after = _state_tile(After, index, P, N, BP, BN)
        tail = tl.exp(tl.load(Prefix + index * T + T - 1) - prefix)[:, None]
        dk = _dot(ds.T, q) + tail * _dot(v, after)
        tl.store(DK + key_offset, dk, key_mask)
        dv = _dot(_dot(k, q.T) * decay.T, dy) + tail * _dot(k, after.T)
        p = tl.arange(0, BP)
        tl.store(DV + (token[:, None] * H + head) * P + p[None, :], dv, (token[:, None] < stop) & (p[None, :] < P))
        y = _sequence_tile(Y, token, stop, head, P, H, BP)
        # Adjoints telescope to the outgoing state's inner product plus the local token suffix.
        token_inner = tl.sum(y * dy - v * dv, axis=1)
        edge = tl.arange(0, BE)
        boundary = tl.sum(tl.load(Edge + index * NS + edge, edge < NS, 0), axis=0)
        dlog = tl.cumsum(token_inner, reverse=True) + boundary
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
        before = v.new_empty((chunks, heads, width, state))
        final = v.new_empty((docs, heads, width, state))
        y = torch.empty_like(v)
        _prefix[grid](log, prefix, *bounds, heads, _CHUNK, packed, num_warps=1)
        _summaries[(*grid, tiles)](v, k, prefix, before, *bounds, *dims, _STATE_TILE, packed, False)
        _carry[(docs, heads, tiles)](
            prefix,
            layout,
            before,
            initial,
            final,
            None,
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
        _output[grid](v, k, q, prefix, before, y, *bounds, *dims, bp, bn, packed, num_warps=8)
        ctx.save_for_backward(v, k, q, prefix, before, final, y, layout)
        ctx.shape = chunks, docs, chunks_per_row
        ctx.set_materialize_grads(False)
        return y, final if output_final else None

    @staticmethod
    @once_differentiable
    def backward(ctx, dy, dfinal):
        v, k, q, prefix, before, final, y, layout = ctx.saved_tensors
        batch, length, heads, width = v.shape
        groups, state = k.shape[-2:]
        chunks, docs, chunks_per_row = ctx.shape
        bp, bn = max(16, tr.next_power_of_2(width)), max(16, tr.next_power_of_2(state))
        tiles = tr.cdiv(width, _STATE_TILE) * tr.cdiv(state, _STATE_TILE)
        dims = (heads, groups, width, state, _CHUNK)
        packed = layout is not None
        bounds = (layout, length, chunks_per_row, chunks, docs)
        grid = (chunks, heads)
        dy = torch.zeros_like(y) if dy is None else dy.contiguous()
        dfinal = None if dfinal is None else dfinal.contiguous()
        dinitial = torch.empty_like(final) if ctx.needs_input_grad[4] else None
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
            final,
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
        for query in (False, True):
            _gradients[grid](
                v,
                k,
                q,
                prefix,
                before,
                after,
                edge,
                y,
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
    """Scan grouped B and C for each row or each span in cu_seqlens, with fp32 output and optional final states."""
    batch, length, heads, _ = hidden_states.shape
    if not hidden_states.is_cuda:
        raise ValueError("The Triton Mamba-2 scan requires CUDA inputs")
    if heads % B.shape[-2] or B.shape != C.shape:
        raise ValueError("B and C must share a shape and their group count must divide the number of heads")
    if length == 0:
        raise ValueError("The Triton Mamba-2 scan requires nonempty rows")
    dt = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dt = F.softplus(dt)
    dt = dt.clamp(min=dt_limit[0], max=dt_limit[1]).float()
    x = hidden_states.float()
    v = (x * dt[..., None]).contiguous()
    log = (A.float() * dt).contiguous()
    layout = _layout(batch, length, cu_seqlens, cu_seqlens_cpu, hidden_states.device)
    initial = None if initial_states is None else initial_states.float().contiguous()
    y, final = _SSD.apply(v, B.contiguous(), C.contiguous(), log, initial, *layout, return_final_states)
    return y + D[..., None] * x, final


def warm_mamba2_scan(
    device: torch.device, dtype: torch.dtype, heads: int, width: int, groups: int, state: int
) -> None:
    """Compile forward and backward for dense and packed training rows."""
    length = _CHUNK * 2
    with torch.cuda.device(device):
        value = torch.zeros(1, length, heads, width, device=device, requires_grad=True)
        key = torch.zeros(1, length, groups, state, device=device, dtype=dtype, requires_grad=True)
        decay = torch.zeros(1, length, heads, device=device, requires_grad=True)
        edges = torch.tensor([0, _CHUNK - 1, length])
        for offsets in (None, edges):
            layout = _layout(1, length, offsets, offsets, device)
            output, _ = _SSD.apply(value, key, key, decay, None, *layout, False)
            torch.autograd.grad(output.sum(), (value, key, decay))
