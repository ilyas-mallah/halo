"""Chunked Mamba-2 SSD with grouped keys and a differentiable state carry.

Operands are read in place as rows of a token-major matrix (a row stride and unit column stride), so the scan takes x,
B and C as column slices of the conv output and the raw ``dt`` as a slice of the in projection. The time-step transform
(bias, softplus, clamp), ``x * dt``, ``A * dt`` and the ``D`` skip run inside the kernels, and the backward writes the
gradients of x, B, C and the raw ``dt`` straight into the caller's buffers.
"""

from collections.abc import Callable
from typing import Any, NamedTuple, cast

import torch
import triton as tr
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra import libdevice

_CHUNK = 64
_STATE_TILE = 64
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


@_jit
def _rows(Input, token, stop, lane, row_stride, width, lanes: tl.constexpr):
    """A ``[tokens, lanes]`` tile of lane ``lane`` (``width`` columns wide) of a row-major operand."""
    column = tl.arange(0, lanes)
    return tl.load(
        Input + token[:, None].to(tl.int64) * row_stride + lane * width + column[None, :],
        (token[:, None] < stop) & (column[None, :] < width),
        0,
    )


@_jit
def _store_rows(Output, value, token, stop, lane, row_stride, width, lanes: tl.constexpr):
    column = tl.arange(0, lanes)
    tl.store(
        Output + token[:, None].to(tl.int64) * row_stride + lane * width + column[None, :],
        value.to(Output.dtype.element_ty),
        (token[:, None] < stop) & (column[None, :] < width),
    )


@_jit
def _softplus_input(raw, bias):
    """``raw + bias`` rounded to the raw dtype, as the eager add rounds it."""
    return (raw.to(tl.float32) + bias.to(raw.dtype).to(tl.float32)).to(raw.dtype).to(tl.float32)


@_jit
def _discretize(raw, bias, low, high, SOFTPLUS: tl.constexpr):
    """The time step and the gradient factor that carries d(step) back to the raw input."""
    shifted = _softplus_input(raw, bias)
    step, slope = shifted, tl.full(shifted.shape, 1.0, tl.float32)
    if SOFTPLUS:
        smooth = libdevice.log1p(tl.exp(shifted)).to(raw.dtype).to(tl.float32)
        step = tl.where(shifted > 20.0, shifted, smooth)
        slope = tl.where(shifted > 20.0, 1.0, tl.sigmoid(shifted))
    slope = tl.where((step >= low) & (step <= high), slope, 0.0)
    return tl.minimum(tl.maximum(step, low), high), slope


@_jit(do_not_specialize=["length", "chunks_per_row", "chunks", "documents"])
def _prepare(
    Raw,
    sdt,
    Bias,
    A,
    Step,
    Prefix,
    K,
    sk,
    Q,
    sq,
    Gram,
    Layout,
    length,
    chunks_per_row,
    chunks,
    documents,
    low,
    high,
    H: tl.constexpr,
    G: tl.constexpr,
    N: tl.constexpr,
    T: tl.constexpr,
    BN: tl.constexpr,
    R: tl.constexpr,
    PACKED: tl.constexpr,
    SOFTPLUS: tl.constexpr,
):
    chunk, group = tl.program_id(0), tl.program_id(1)
    start, stop = _chunk_bounds(Layout, chunk, length, chunks_per_row, chunks, documents, T, PACKED)
    time = tl.arange(0, T)
    token = start + time
    member = tl.arange(0, R)
    head = group * (H // G) + member
    live = (token[:, None] < stop) & (member[None, :] < H // G)
    raw = tl.load(Raw + token[:, None].to(tl.int64) * sdt + head[None, :], live, 0)
    bias = tl.load(Bias + head, member < H // G, 0)
    step, _ = _discretize(raw, bias[None, :], low, high, SOFTPLUS)
    step = tl.where(live, step, 0)
    tl.store(Step + token[:, None] * H + head[None, :], step, live)
    decay = step * tl.load(A + head, member < H // G, 0)[None, :]
    tl.store(Prefix + (chunk * H + head[None, :]) * T + time[:, None], tl.cumsum(decay, axis=0), member[None, :] < H // G)
    q = _rows(Q, token, stop, group, sq, N, BN)
    k = _rows(K, token, stop, group, sk, N, BN)
    tl.store(Gram + (chunk * G + group) * T * T + time[:, None] * T + time[None, :], _dot(q, k.T, Q.dtype.element_ty))


@_jit(do_not_specialize=["length", "chunks_per_row", "chunks", "documents"])
def _summaries(
    V,
    sv,
    Step,
    Key,
    skey,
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
    """Each chunk's state contribution, ``(V dt)ᵀ decay K`` forward or ``dYᵀ decay C`` in reverse."""
    chunk, head, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    pn: tl.constexpr = tl.cdiv(N, B)
    p = tile // pn * B + tl.arange(0, B)
    n = tile % pn * B + tl.arange(0, B)
    time = tl.arange(0, T)
    start, stop = _chunk_bounds(Layout, chunk, length, chunks_per_row, chunks, documents, T, PACKED)
    token = start + time
    prefix = Prefix + (chunk * H + head) * T
    weight = tl.exp(tl.load(prefix + time))
    if not REVERSE:
        weight = tl.exp(tl.load(prefix + T - 1) - tl.load(prefix + time)) * tl.load(Step + token * H + head, token < stop, 0)
    live = token[None, :] < stop
    value = tl.load(V + token[None, :].to(tl.int64) * sv + head * P + p[:, None], live & (p[:, None] < P), 0)
    group = head // (H // G)
    key = tl.load(
        Key + token[:, None].to(tl.int64) * skey + group * N + n[None, :], (token[:, None] < stop) & (n[None, :] < N), 0
    )
    summary = _dot(value.to(tl.float32) * weight[None, :], key, Key.dtype.element_ty)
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
def _state_tile(States, index, P: tl.constexpr, N: tl.constexpr, BP: tl.constexpr, BN: tl.constexpr):
    p, n = tl.arange(0, BP), tl.arange(0, BN)
    return tl.load(
        States + index.to(tl.int64) * P * N + p[:, None] * N + n[None, :], (p[:, None] < P) & (n[None, :] < N), 0
    )


@_jit(do_not_specialize=["length", "chunks_per_row", "chunks", "documents"])
def _output(
    X,
    sx,
    Step,
    Q,
    sq,
    Gram,
    Prefix,
    Before,
    Skip,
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
    HAS_SKIP: tl.constexpr,
):
    chunk, head = tl.program_id(0), tl.program_id(1)
    index = chunk * H + head
    start, stop = _chunk_bounds(Layout, chunk, length, chunks_per_row, chunks, documents, T, PACKED)
    time = tl.arange(0, T)
    token = start + time
    group = head // (H // G)
    q = _rows(Q, token, stop, group, sq, N, BN)
    x = _rows(X, token, stop, head, sx, P, BP).to(tl.float32)
    v = x * tl.load(Step + token * H + head, token < stop, 0)[:, None]
    prefix = tl.load(Prefix + index * T + time)
    gram = tl.load(Gram + (chunk * G + group) * T * T + time[:, None] * T + time[None, :])
    decay = tl.exp(tl.where(time[:, None] >= time[None, :], prefix[:, None] - prefix[None, :], -float("inf")))
    local = _dot(gram * decay, v, Q.dtype.element_ty)
    state = _state_tile(Before, index, P, N, BP, BN)
    output = local + tl.exp(prefix)[:, None] * _dot(q, state.T, Q.dtype.element_ty)
    if HAS_SKIP:
        output += tl.load(Skip + head) * x
    _store_rows(Y, output, token, stop, head, H * P, P, BP)


@_jit(
    do_not_specialize=["length", "chunks_per_row", "chunks", "documents"]
)
def _gradients(
    X,
    sx,
    Raw,
    sdt,
    Bias,
    A,
    Skip,
    Step,
    K,
    sk,
    Q,
    sq,
    Gram,
    Prefix,
    Before,
    After,
    Edge,
    DY,
    sdy,
    DX,
    sdx,
    DK,
    sdk,
    DQ,
    sdq,
    DRaw,
    sdr,
    Partial,
    Layout,
    length,
    chunks_per_row,
    chunks,
    documents,
    low,
    high,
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
    SOFTPLUS: tl.constexpr,
    HAS_SKIP: tl.constexpr,
):
    """One chunk and group: each head's x, raw ``dt`` and per-head parameter gradients, and the group's B and C
    gradients summed over its heads in registers."""
    chunk, group = tl.program_id(0), tl.program_id(1)
    start, stop = _chunk_bounds(Layout, chunk, length, chunks_per_row, chunks, documents, T, PACKED)
    time = tl.arange(0, T)
    token = start + time
    live = token < stop
    dtype: tl.constexpr = Q.dtype.element_ty
    q = _rows(Q, token, stop, group, sq, N, BN)
    k = _rows(K, token, stop, group, sk, N, BN)
    gram = tl.load(Gram + (chunk * G + group) * T * T + time[:, None] * T + time[None, :])
    causal = time[:, None] >= time[None, :]
    dq = tl.zeros((T, BN), tl.float32)
    dk = tl.zeros((T, BN), tl.float32)
    for member in range(H // G):
        head = group * (H // G) + member
        index = chunk * H + head
        x = _rows(X, token, stop, head, sx, P, BP).to(tl.float32)
        step = tl.load(Step + token * H + head, live, 0)
        v = x * step[:, None]
        dy = _rows(DY, token, stop, head, sdy, P, BP).to(tl.float32)
        prefix = tl.load(Prefix + index * T + time)
        decay = tl.exp(tl.where(causal, prefix[:, None] - prefix[None, :], -float("inf")))
        ds = _dot(dy, v.T, dtype) * decay
        incoming = tl.exp(prefix)[:, None] * _dot(dy, _state_tile(Before, index, P, N, BP, BN), dtype)
        dq += _dot(ds, k, dtype) + incoming
        after = _state_tile(After, index, P, N, BP, BN)
        tail = tl.exp(tl.load(Prefix + index * T + T - 1) - prefix)[:, None]
        dk += _dot(ds.T, q, dtype) + tail * _dot(v, after, dtype)
        outgoing = tail * _dot(k, after.T, dtype)
        dv = _dot((gram * decay).T, dy, dtype) + outgoing
        # A token's own write carries no decay, so the diagonal contributes zero.
        mix = tl.where(time[:, None] > time[None, :], gram * ds, 0)
        token_inner = tl.sum(mix, axis=1) - tl.sum(mix, axis=0) + tl.sum(q.to(tl.float32) * incoming, axis=1)
        outgoing_inner = tl.sum(v * outgoing, axis=1)
        # A state's write decays only at the later steps on its path out of the chunk.
        edge = tl.arange(0, BE)
        boundary = tl.sum(tl.load(Edge + index * NS + edge, edge < NS, 0), axis=0)
        dlog = tl.cumsum(token_inner, reverse=True) + tl.cumsum(outgoing_inner) - outgoing_inner + boundary
        decay_rate = tl.load(A + head)
        dx = dv * step[:, None]
        if HAS_SKIP:
            dx += tl.load(Skip + head) * dy
            tl.store(Partial + 2 * chunks * H + index, tl.sum(tl.sum(dy * x, axis=1), axis=0))
        _store_rows(DX, dx, token, stop, head, sdx, P, BP)
        raw = tl.load(Raw + token.to(tl.int64) * sdt + head, live, 0)
        _, slope = _discretize(raw, tl.load(Bias + head), low, high, SOFTPLUS)
        draw = tl.where(live, (tl.sum(dv * x, axis=1) + decay_rate * dlog) * slope, 0)
        tl.store(DRaw + token.to(tl.int64) * sdr + head, draw.to(DRaw.dtype.element_ty), live)
        tl.store(Partial + index, tl.sum(dlog * step, axis=0))
        tl.store(Partial + chunks * H + index, tl.sum(draw, axis=0))
    _store_rows(DK, dk, token, stop, group, sdk, N, BN)
    _store_rows(DQ, dq, token, stop, group, sdq, N, BN)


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


class Shape(NamedTuple):
    """The scan's dimensions and token layout: rows of ``length`` tokens, chunked per row or per packed document."""

    heads: int
    width: int
    groups: int
    state: int
    length: int
    layout: torch.Tensor | None
    chunks: int
    docs: int
    chunks_per_row: int
    low: float
    high: float
    softplus: bool

    @property
    def bounds(self):
        return self.layout, self.length, self.chunks_per_row, self.chunks, self.docs

    @property
    def dims(self):
        return self.heads, self.groups, self.width, self.state, _CHUNK

    @property
    def tiles(self):
        return tr.cdiv(self.width, _STATE_TILE) * tr.cdiv(self.state, _STATE_TILE)

    @property
    def blocks(self):
        return max(16, tr.next_power_of_2(self.width)), max(16, tr.next_power_of_2(self.state))


def ssd_forward(s: Shape, x, raw, bias, A, B, C, skip, initial):
    """Rows ``x`` ``[tokens, heads * width]``, ``raw`` ``[tokens, heads]``, ``B`` and ``C`` ``[tokens, groups *
    state]``, each with unit column stride. Returns the fp32 output, the final states and what the backward reads."""
    tokens, packed = x.shape[0], s.layout is not None
    step = x.new_empty((tokens, s.heads), dtype=torch.float32)
    prefix = x.new_empty((s.chunks, s.heads, _CHUNK), dtype=torch.float32)
    gram = x.new_empty((s.chunks, s.groups, _CHUNK, _CHUNK), dtype=torch.float32)
    before = x.new_empty((s.chunks, s.heads, s.width, s.state), dtype=torch.float32)
    final = x.new_empty((s.docs, s.heads, s.width, s.state), dtype=torch.float32)
    y = x.new_empty((tokens, s.heads * s.width), dtype=torch.float32)
    bp, bn = s.blocks
    members = tr.next_power_of_2(s.heads // s.groups)
    _prepare[(s.chunks, s.groups)](
        raw, raw.stride(0), bias, A, step, prefix, B, B.stride(0), C, C.stride(0), gram, *s.bounds, s.low, s.high,
        s.heads, s.groups, s.state, _CHUNK, bn, members, packed, s.softplus,
    )  # fmt: skip
    grid = (s.chunks, s.heads)
    _summaries[(*grid, s.tiles)](x, x.stride(0), step, B, B.stride(0), prefix, before, *s.bounds, *s.dims,
                                 _STATE_TILE, packed, False)  # fmt: skip
    _carry[(s.docs, s.heads, s.tiles)](
        prefix, s.layout, before, initial, final, None, None, s.chunks_per_row, s.heads, s.width, s.state, _CHUNK,
        _STATE_TILE, packed, False, initial is not None, True,
    )  # fmt: skip
    _output[grid](x, x.stride(0), step, C, C.stride(0), gram, prefix, before, skip, y, *s.bounds, *s.dims, bp, bn,
                  packed, skip is not None, num_warps=8)  # fmt: skip
    return y, final, (step, prefix, gram, before)


def ssd_backward(s: Shape, saved, x, raw, bias, A, B, C, skip, dy, dfinal, dx, dB, dC, draw, need_initial):
    """Writes the gradients of x, B, C and the raw ``dt`` into ``dx``, ``dB``, ``dC`` and ``draw`` (rows with unit
    column stride, any row stride). Returns the fp32 gradients of ``A``, the bias, ``D`` and the initial states."""
    step, prefix, gram, before = saved
    packed = s.layout is not None
    grid = (s.chunks, s.heads)
    bp, bn = s.blocks
    dinitial = x.new_empty((s.docs, s.heads, s.width, s.state), dtype=torch.float32) if need_initial else None
    after = torch.empty_like(before)
    edge = x.new_empty((s.chunks, s.heads, s.tiles), dtype=torch.float32)
    partial = x.new_zeros((3, s.chunks, s.heads), dtype=torch.float32)
    _summaries[(*grid, s.tiles)](dy, dy.stride(0), step, C, C.stride(0), prefix, after, *s.bounds, *s.dims,
                                 _STATE_TILE, packed, True)  # fmt: skip
    _carry[(s.docs, s.heads, s.tiles)](
        prefix, s.layout, after, dfinal, dinitial, before, edge, s.chunks_per_row, s.heads, s.width, s.state, _CHUNK,
        _STATE_TILE, packed, True, dfinal is not None, dinitial is not None,
    )  # fmt: skip
    _gradients[(s.chunks, s.groups)](
        x, x.stride(0), raw, raw.stride(0), bias, A, skip, step, B, B.stride(0), C, C.stride(0), gram, prefix, before,
        after, edge, dy, dy.stride(0), dx, dx.stride(0), dB, dB.stride(0), dC, dC.stride(0), draw, draw.stride(0),
        partial, *s.bounds, s.low, s.high, *s.dims, bp, bn, s.tiles, tr.next_power_of_2(s.tiles), packed, s.softplus,
        skip is not None, num_warps=8, num_stages=1,
    )  # fmt: skip
    dA, dbias, dskip = partial.sum(1)
    return dA, dbias, dskip, dinitial


def _rows_of(tensor: torch.Tensor, width: int) -> torch.Tensor:
    """``tensor`` as ``[tokens, width]`` with unit column stride, copying only when its layout needs it."""
    rows = tensor.reshape(-1, width)
    return rows if rows.stride(1) == 1 else rows.contiguous()


class _SSD(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, dt, A, B, C, D, bias, initial, shape, output_final):
        s: Shape = shape
        widths = (s.heads * s.width, s.heads, s.groups * s.state, s.groups * s.state)
        rows = [_rows_of(t, w) for t, w in zip((x, dt, B, C), widths, strict=True)]
        A, bias = A.float().contiguous(), bias.contiguous()
        skip = None if D is None else D.float().contiguous()
        y, final, saved = ssd_forward(s, *rows[:2], bias, A, *rows[2:], skip, initial)
        ctx.save_for_backward(*rows, A, bias, skip, *saved)
        ctx.shape = s
        ctx.inputs = [(None, None) if t is None else (t.shape, t.dtype) for t in (x, dt, A, B, C, D, bias)]
        ctx.set_materialize_grads(False)
        return y.view(x.shape), final if output_final else None

    @staticmethod
    @once_differentiable
    def backward(ctx, dy, dfinal):
        x, dt, B, C, A, bias, skip, *saved = ctx.saved_tensors
        dy = torch.zeros(x.shape, device=x.device, dtype=torch.float32) if dy is None else _rows_of(dy, x.shape[1])
        dfinal = None if dfinal is None else dfinal.float().contiguous()
        dx, ddt, dB, dC = (torch.empty_like(t) for t in (x, dt, B, C))
        dA, dbias, dskip, dinitial = ssd_backward(
            ctx.shape, saved, x, dt, bias, A, B, C, skip, dy, dfinal, dx, dB, dC, ddt, ctx.needs_input_grad[7]
        )
        grads = (dx, ddt, dA, dB, dC, dskip, dbias)
        shaped = [None if s is None else g.view(s).to(d) for g, (s, d) in zip(grads, ctx.inputs, strict=True)]
        return *shaped, dinitial, None, None


def scan_shape(batch, length, heads, width, groups, state, dt_limit, softplus, cu_seqlens, cu_seqlens_cpu, dt):
    """The limits are rounded to dt's dtype, as clamp rounds them."""
    layout = _layout(batch, length, cu_seqlens, cu_seqlens_cpu, dt.device)
    low, high = torch.tensor(dt_limit, dtype=dt.dtype).tolist()
    return Shape(heads, width, groups, state, length, *layout, low, high, softplus)


def mamba2_scan(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None,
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
    The output and final state are fp32. ``D=None`` leaves the skip to the caller.
    """
    batch, length, heads, width = hidden_states.shape
    if not hidden_states.is_cuda:
        raise ValueError("The Triton Mamba-2 scan requires CUDA inputs")
    if not length or not batch:
        raise ValueError("The Triton Mamba-2 scan requires nonempty rows")
    if B.ndim != 4 or B.shape[:2] != (batch, length) or B.shape != C.shape or not B.shape[2] or heads % B.shape[2]:
        raise ValueError("B and C must share the input's rows and length, with a group count that divides the heads")
    if dt.shape != (batch, length, heads) or any(t is not None and t.shape != (heads,) for t in (A, D, dt_bias)):
        raise ValueError("dt needs a value per token and head, and A, D and dt_bias need one value per head")
    s = scan_shape(batch, length, heads, width, *B.shape[2:], dt_limit, dt_softplus, cu_seqlens, cu_seqlens_cpu, dt)
    if initial_states is not None and initial_states.shape != (s.docs, heads, width, B.shape[-1]):
        raise ValueError("initial_states must provide one state per sequence and head")
    initial = None if initial_states is None else initial_states.float().contiguous()
    return _SSD.apply(hidden_states, dt, A, B, C, D, dt_bias, initial, s, return_final_states)


def warm_mamba2_scan(
    device: torch.device, dtype: torch.dtype, heads: int, width: int, groups: int, state: int
) -> None:
    """Compile dense and packed training launches and the dense cache-state variant."""
    length = _CHUNK * 2
    with torch.cuda.device(device):

        def leaf(*shape, kind=dtype):
            return torch.zeros(*shape, device=device, dtype=kind, requires_grad=True)

        x, dt, key = leaf(1, length, heads, width), leaf(1, length, heads), leaf(1, length, groups, state)
        A, D, bias = (leaf(heads, kind=torch.float32) for _ in range(3))
        edges = torch.tensor([0, _CHUNK - 1, length])
        for offsets, skip in ((None, D), (edges, D), (None, None)):
            output, _ = mamba2_scan(x, dt, A, key, key, skip, bias, True, (0.0, float("inf")), None, False, offsets,
                                    offsets)  # fmt: skip
            torch.autograd.grad(output.sum(), (x, dt, key, A, bias))
        initial = leaf(1, heads, width, state, kind=torch.float32)
        output, final = mamba2_scan(x, dt, A, key, key, D, bias, True, (0.0, float("inf")), initial, True)
        torch.autograd.grad(output.sum() + final.sum(), (x, dt, key, A, bias, D, initial))
