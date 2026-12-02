"""Mamba-2's state space scan as six Triton kernels and one autograd function, after the paper's chunked SSD form.
Tokens are cut into chunks of ``_CHUNK`` that never cross a document. A forward sweep carries the state across a
document's chunks, and each chunk's output is its causal mixing plus the carried state read through C. The backward
sweeps the same chunks in reverse. A head group shares B and C, so each group's backward kernel loops its heads and
sums their B and C gradients on chip."""

from typing import NamedTuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_CHUNK = 64
_STATE_TILE = 64


@triton.jit
def _dot(a, b):
    """A matmul in the operands' own precision: bf16 on the tensor cores, exact fp32 for fp32 inputs."""
    return tl.dot(a, b, input_precision="ieee")


@triton.jit
def _decay(dt_ptr, a_head, tokens, valid, head, stride_t):
    """A chunk's step, its running log decay and the whole chunk's. A padded token has step 0 and so decays nothing."""
    dt = tl.load(dt_ptr + tokens * stride_t + head, mask=valid, other=0.0)
    return dt, tl.cumsum(dt * a_head, axis=0), tl.sum(dt * a_head, axis=0)


@triton.jit
def _group_scores_kernel(
    c_ptr, b_ptr, scores_ptr, chunk_start, chunk_len, stride_t, stride_g, groups, BQ: tl.constexpr, N: tl.constexpr
):
    """``scores[chunk, group] = C B^T`` over the chunk's tokens."""
    chunk, group = tl.program_id(0), tl.program_id(1)
    rows = tl.arange(0, BQ)
    valid = rows < tl.load(chunk_len + chunk)
    tokens = tl.load(chunk_start + chunk).to(tl.int64) + rows
    offsets = tokens[:, None] * stride_t + group * stride_g + tl.arange(0, N)[None, :]
    c = tl.load(c_ptr + offsets, mask=valid[:, None], other=0.0)
    b = tl.load(b_ptr + offsets, mask=valid[:, None], other=0.0)
    tl.store(
        scores_ptr + (chunk * groups + group) * BQ * BQ + rows[:, None] * BQ + rows[None, :], _dot(c, tl.trans(b))
    )


@triton.jit
def _state_forward_kernel(
    x_ptr, dt_ptr, a_ptr, b_ptr, initial_ptr, states_ptr, final_ptr, chunk_start, chunk_len, doc_first, doc_chunks,
    stride_x_t, stride_x_h, stride_dt_t, stride_b_t, stride_b_g, heads, heads_per_group,
    HAS_INITIAL: tl.constexpr, BQ: tl.constexpr, P: tl.constexpr, N: tl.constexpr, BN: tl.constexpr,
):  # fmt: skip
    """The state entering each chunk of a document, ``states[chunk, head]`` ``[P, N]``, and the state after the last."""
    doc, head, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    group = head // heads_per_group
    first, count = tl.load(doc_first + doc), tl.load(doc_chunks + doc)
    a_head = tl.load(a_ptr + head)
    rows, ps, ns = tl.arange(0, BQ), tl.arange(0, P), tile * BN + tl.arange(0, BN)
    state_offsets = ps[:, None] * N + ns[None, :]
    doc_offsets = (doc * heads + head).to(tl.int64) * P * N + state_offsets
    if HAS_INITIAL:  # noqa: SIM108
        state = tl.load(initial_ptr + doc_offsets)
    else:
        state = tl.zeros((P, BN), dtype=tl.float32)
    for index in range(count):
        chunk = first + index
        tl.store(
            states_ptr + (chunk * heads + head).to(tl.int64) * P * N + state_offsets,
            state.to(states_ptr.dtype.element_ty),
        )
        tokens = tl.load(chunk_start + chunk).to(tl.int64) + rows
        valid = rows < tl.load(chunk_len + chunk)
        dt, running, total = _decay(dt_ptr, a_head, tokens, valid, head, stride_dt_t)
        x = tl.load(
            x_ptr + tokens[:, None] * stride_x_t + head * stride_x_h + ps[None, :], mask=valid[:, None], other=0.0
        )
        b = tl.load(
            b_ptr + tokens[:, None] * stride_b_t + group * stride_b_g + ns[None, :], mask=valid[:, None], other=0.0
        )
        weighted = (x.to(tl.float32) * (tl.exp(total - running) * dt)[:, None]).to(x.dtype)
        state = state * tl.exp(total) + _dot(tl.trans(weighted), b)
    tl.store(final_ptr + doc_offsets, state)


@triton.jit
def _scan_forward_kernel(
    x_ptr, c_ptr, dt_ptr, a_ptr, d_ptr, scores_ptr, states_ptr, y_ptr, chunk_start, chunk_len,
    stride_x_t, stride_x_h, stride_c_t, stride_c_g, stride_dt_t, heads, groups, heads_per_group,
    BQ: tl.constexpr, P: tl.constexpr, N: tl.constexpr,
):  # fmt: skip
    """One chunk of one head: the causal mixing of the chunk's tokens plus the entering state read through C."""
    chunk, head = tl.program_id(0), tl.program_id(1)
    group = head // heads_per_group
    rows, cols, ps = tl.arange(0, BQ), tl.arange(0, BQ)[None, :], tl.arange(0, P)
    tokens = tl.load(chunk_start + chunk).to(tl.int64) + rows
    valid = rows < tl.load(chunk_len + chunk)
    dt, running, _ = _decay(dt_ptr, tl.load(a_ptr + head), tokens, valid, head, stride_dt_t)
    scores = tl.load(scores_ptr + (chunk * groups + group) * BQ * BQ + rows[:, None] * BQ + cols)
    reach = tl.where(rows[:, None] >= cols, running[:, None] - running[None, :], -float("inf"))
    x = tl.load(x_ptr + tokens[:, None] * stride_x_t + head * stride_x_h + ps[None, :], mask=valid[:, None], other=0.0)
    y = _dot((scores * tl.exp(reach) * dt[None, :]).to(x.dtype), x)
    c = tl.load(
        c_ptr + tokens[:, None] * stride_c_t + group * stride_c_g + tl.arange(0, N)[None, :],
        mask=valid[:, None],
        other=0.0,
    )
    state = tl.load(
        states_ptr + (chunk * heads + head).to(tl.int64) * P * N + ps[:, None] * N + tl.arange(0, N)[None, :]
    )
    y += tl.exp(running)[:, None] * _dot(c, tl.trans(state.to(c.dtype))) + tl.load(d_ptr + head) * x.to(tl.float32)
    tl.store(y_ptr + tokens[:, None] * heads * P + head * P + ps[None, :], y, mask=valid[:, None])


@triton.jit
def _state_backward_kernel(
    dy_ptr, c_ptr, dt_ptr, a_ptr, dfinal_ptr, states_ptr, grads_ptr, edges_ptr, dinitial_ptr, chunk_start, chunk_len, doc_first, doc_chunks,
    stride_c_t, stride_c_g, stride_dt_t, heads, heads_per_group,
    HAS_DFINAL: tl.constexpr, HAS_DINITIAL: tl.constexpr, BQ: tl.constexpr, P: tl.constexpr, N: tl.constexpr, BN: tl.constexpr,
    TILES: tl.constexpr,
):  # fmt: skip
    """The gradient of the state leaving each chunk, ``grads[chunk, head]``, swept from a document's last chunk back."""
    doc, head, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    group = head // heads_per_group
    first, count = tl.load(doc_first + doc), tl.load(doc_chunks + doc)
    a_head = tl.load(a_ptr + head)
    rows, ps, ns = tl.arange(0, BQ), tl.arange(0, P), tile * BN + tl.arange(0, BN)
    state_offsets = ps[:, None] * N + ns[None, :]
    doc_offsets = (doc * heads + head).to(tl.int64) * P * N + state_offsets
    if HAS_DFINAL:  # noqa: SIM108
        grad = tl.load(dfinal_ptr + doc_offsets)
    else:
        grad = tl.zeros((P, BN), dtype=tl.float32)
    for index in range(count):
        chunk = first + count - 1 - index
        slot = (chunk * heads + head).to(tl.int64)
        tl.store(grads_ptr + slot * P * N + state_offsets, grad.to(grads_ptr.dtype.element_ty))
        tokens = tl.load(chunk_start + chunk).to(tl.int64) + rows
        valid = rows < tl.load(chunk_len + chunk)
        _, running, total = _decay(dt_ptr, a_head, tokens, valid, head, stride_dt_t)
        entering = tl.load(states_ptr + slot * P * N + state_offsets).to(tl.float32)
        tl.store(edges_ptr + slot * TILES + tile, tl.exp(total) * tl.sum(tl.sum(grad * entering, axis=1), axis=0))
        dy = tl.load(dy_ptr + tokens[:, None] * heads * P + head * P + ps[None, :], mask=valid[:, None], other=0.0)
        c = tl.load(
            c_ptr + tokens[:, None] * stride_c_t + group * stride_c_g + ns[None, :], mask=valid[:, None], other=0.0
        )
        read = (dy * tl.exp(running)[:, None]).to(c.dtype)
        grad = grad * tl.exp(total) + _dot(tl.trans(read), c)
    if HAS_DINITIAL:
        tl.store(dinitial_ptr + doc_offsets, grad)


@triton.jit
def _head_backward_kernel(
    x_ptr, b_ptr, c_ptr, dt_ptr, a_ptr, d_ptr, dy_ptr, scores_ptr, states_ptr, grads_ptr, edges_ptr, dx_ptr, ddt_ptr, da_ptr, dd_ptr,
    chunk_start, chunk_len, stride_x_t, stride_x_h, stride_bc_t, stride_bc_g, stride_dt_t, heads, groups, heads_per_group,
    BQ: tl.constexpr, P: tl.constexpr, N: tl.constexpr, TILES: tl.constexpr,
):  # fmt: skip
    """One chunk of one head: the gradients of x, dt and A."""
    chunk, head = tl.program_id(0), tl.program_id(1)
    group = head // heads_per_group
    rows, cols, ps, ns = tl.arange(0, BQ), tl.arange(0, BQ)[None, :], tl.arange(0, P), tl.arange(0, N)
    tokens = tl.load(chunk_start + chunk).to(tl.int64) + rows
    valid = rows < tl.load(chunk_len + chunk)
    a_head = tl.load(a_ptr + head)
    dt, running, total = _decay(dt_ptr, a_head, tokens, valid, head, stride_dt_t)
    x = tl.load(x_ptr + tokens[:, None] * stride_x_t + head * stride_x_h + ps[None, :], mask=valid[:, None], other=0.0)
    dy = tl.load(dy_ptr + tokens[:, None] * heads * P + head * P + ps[None, :], mask=valid[:, None], other=0.0)
    b = tl.load(
        b_ptr + tokens[:, None] * stride_bc_t + group * stride_bc_g + ns[None, :], mask=valid[:, None], other=0.0
    )
    c = tl.load(
        c_ptr + tokens[:, None] * stride_bc_t + group * stride_bc_g + ns[None, :], mask=valid[:, None], other=0.0
    )
    scores = tl.load(scores_ptr + (chunk * groups + group) * BQ * BQ + rows[:, None] * BQ + cols)
    state_offsets = (chunk * heads + head).to(tl.int64) * P * N + ps[:, None] * N + ns[None, :]
    state = tl.load(states_ptr + state_offsets)
    grad = tl.load(grads_ptr + state_offsets)
    x32 = x.to(tl.float32)
    dy16 = dy.to(x.dtype)

    decay = tl.exp(tl.where(rows[:, None] >= cols, running[:, None] - running[None, :], -float("inf")))
    d_mixing = scores * _dot(dy16, tl.trans(x)) * dt[None, :] * decay
    d_running = tl.sum(d_mixing, axis=1) - tl.sum(d_mixing, axis=0)
    d_values = _dot(tl.trans((scores * decay).to(x.dtype)), dy16)

    carried = tl.exp(running)
    d_running += carried * tl.sum(dy * _dot(c, tl.trans(state.to(c.dtype))), axis=1)
    into = tl.exp(total - running)
    d_into = _dot(b, tl.trans(grad.to(b.dtype))) * into[:, None]
    d_state = tl.sum(d_into * x32, axis=1) * dt
    d_running -= d_state
    edge = tl.sum(d_state, axis=0) + tl.sum(
        tl.load(edges_ptr + (chunk * heads + head) * TILES + tl.arange(0, TILES)), axis=0
    )
    d_running += tl.where(rows == BQ - 1, edge, 0.0)

    d_values += d_into
    d_log = tl.cumsum(d_running, axis=0, reverse=True)
    tl.store(
        dx_ptr + tokens[:, None] * heads * P + head * P + ps[None, :],
        (d_values * dt[:, None] + tl.load(d_ptr + head) * dy).to(x.dtype),
        mask=valid[:, None],
    )
    tl.store(ddt_ptr + tokens * heads + head, tl.sum(d_values * x32, axis=1) + d_log * a_head, mask=valid)
    tl.store(da_ptr + tokens * heads + head, d_log * dt, mask=valid)
    tl.store(dd_ptr + tokens * heads + head, tl.sum(dy * x32, axis=1), mask=valid)


@triton.jit
def _group_backward_kernel(
    x_ptr, b_ptr, c_ptr, dt_ptr, a_ptr, dy_ptr, scores_ptr, states_ptr, grads_ptr, db_ptr, dc_ptr,
    chunk_start, chunk_len, stride_x_t, stride_x_h, stride_bc_t, stride_bc_g, stride_dt_t, heads, groups,
    HEADS_PER_GROUP: tl.constexpr, BQ: tl.constexpr, P: tl.constexpr, N: tl.constexpr,
):  # fmt: skip
    """One chunk of one head group: the gradients of B and C, summed over the group's heads."""
    chunk, group = tl.program_id(0), tl.program_id(1)
    rows, cols, ps, ns = tl.arange(0, BQ), tl.arange(0, BQ)[None, :], tl.arange(0, P), tl.arange(0, N)
    tokens = tl.load(chunk_start + chunk).to(tl.int64) + rows
    valid = rows < tl.load(chunk_len + chunk)
    bc_offsets = tokens[:, None] * stride_bc_t + group * stride_bc_g + ns[None, :]
    b = tl.load(b_ptr + bc_offsets, mask=valid[:, None], other=0.0)
    c = tl.load(c_ptr + bc_offsets, mask=valid[:, None], other=0.0)
    d_scores = tl.zeros((BQ, BQ), dtype=tl.float32)
    d_b = tl.zeros((BQ, N), dtype=tl.float32)
    d_c = tl.zeros((BQ, N), dtype=tl.float32)
    for member in range(HEADS_PER_GROUP):
        head = group * HEADS_PER_GROUP + member
        dt, running, total = _decay(dt_ptr, tl.load(a_ptr + head), tokens, valid, head, stride_dt_t)
        x = tl.load(
            x_ptr + tokens[:, None] * stride_x_t + head * stride_x_h + ps[None, :], mask=valid[:, None], other=0.0
        )
        dy = tl.load(dy_ptr + tokens[:, None] * heads * P + head * P + ps[None, :], mask=valid[:, None], other=0.0)
        state_offsets = (chunk * heads + head).to(tl.int64) * P * N + ps[:, None] * N + ns[None, :]
        state = tl.load(states_ptr + state_offsets).to(c.dtype)
        grad = tl.load(grads_ptr + state_offsets).to(b.dtype)

        decay = tl.exp(tl.where(rows[:, None] >= cols, running[:, None] - running[None, :], -float("inf")))
        d_scores += _dot(dy.to(x.dtype), tl.trans(x)) * dt[None, :] * decay
        d_c += _dot((dy * tl.exp(running)[:, None]).to(c.dtype), state)
        d_b += _dot((x.to(tl.float32) * (tl.exp(total - running) * dt)[:, None]).to(b.dtype), grad)
    d_scores = d_scores.to(b.dtype)
    d_c += _dot(d_scores, b)
    d_b += _dot(tl.trans(d_scores), c)
    out_offsets = tokens[:, None] * groups * N + group * N + ns[None, :]
    tl.store(db_ptr + out_offsets, d_b.to(b.dtype), mask=valid[:, None])
    tl.store(dc_ptr + out_offsets, d_c.to(c.dtype), mask=valid[:, None])


class _Layout(NamedTuple):
    """Chunks in token order, each at most ``_CHUNK`` tokens of one document, and where each document's chunks are."""

    chunk_start: torch.Tensor
    chunk_len: torch.Tensor
    doc_first: torch.Tensor
    doc_chunks: torch.Tensor

    @property
    def documents(self) -> int:
        return self.doc_first.numel()

    @property
    def chunks(self) -> int:
        return self.chunk_start.numel()


def _build_layout(cu_seqlens: torch.Tensor, device: torch.device) -> _Layout:
    lengths = cu_seqlens[1:] - cu_seqlens[:-1]
    per_doc = -(-lengths // _CHUNK)
    first = torch.cumsum(per_doc, 0) - per_doc
    doc = torch.repeat_interleave(torch.arange(lengths.numel()), per_doc)
    start = cu_seqlens[:-1][doc] + (torch.arange(doc.numel()) - first[doc]) * _CHUNK
    chunk_len = torch.minimum(cu_seqlens[1:][doc] - start, torch.tensor(_CHUNK))
    return _Layout(*(tensor.to(device=device, dtype=torch.int32) for tensor in (start, chunk_len, first, per_doc)))


_ROW_LAYOUTS: dict[tuple[int, int, torch.device], _Layout] = {}


def _capturing() -> bool:
    return torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing()


def _row_layout(rows: int, length: int, device: torch.device) -> _Layout:
    key = (rows, length, device)
    if key not in _ROW_LAYOUTS:
        if _capturing():
            raise RuntimeError(
                f"the chunk table of {rows}x{length} is not built yet; call the scan once outside capture first"
            )
        if len(_ROW_LAYOUTS) >= 16:
            _ROW_LAYOUTS.pop(next(iter(_ROW_LAYOUTS)))
        _ROW_LAYOUTS[key] = _build_layout(torch.arange(rows + 1) * length, device)
    return _ROW_LAYOUTS[key]


def scan_layout(batch: int, length: int, cu_seqlens, cu_seqlens_cpu, device: torch.device) -> _Layout:
    """The chunk table of a call, for a caller that builds it outside the captured region. It is host work: the
    row table is cached per shape, so one eager call warms it and CUDA graph capture then replays the same
    tensors, while packed offsets vary per batch and raise under capture instead of replaying a stale table."""
    if cu_seqlens is None:
        return _row_layout(batch, length, device)
    if _capturing():
        raise RuntimeError("a packed scan cannot be captured: its chunk table is host work per call")
    host = cu_seqlens_cpu if cu_seqlens_cpu is not None else cu_seqlens.cpu()
    if int(host[-1]) != batch * length:
        raise ValueError(f"cu_seqlens ends at {int(host[-1])} of the {batch * length} tokens of these rows")
    return _build_layout(host, device)


class _Scan(torch.autograd.Function):
    """``y[t] = C_t . h_t`` with ``h_t = exp(A dt_t) h_(t-1) + dt_t x_t B_t^T`` per head, the state ``h`` ``[P, N]``."""

    @staticmethod
    def forward(ctx, x, dt, a, d, b, c, initial, layout):
        tokens, heads, head_dim = x.shape
        groups, state_size = b.shape[1:]
        chunks, documents = layout.chunks, layout.documents
        tile = min(state_size, _STATE_TILE)
        scores = torch.empty(chunks, groups, _CHUNK, _CHUNK, device=x.device)
        states = torch.empty(chunks, heads, head_dim, state_size, device=x.device, dtype=x.dtype)
        final = torch.empty(documents, heads, head_dim, state_size, device=x.device)
        y = torch.empty(tokens, heads, head_dim, device=x.device)
        _group_scores_kernel[(chunks, groups)](
            c,
            b,
            scores,
            layout.chunk_start,
            layout.chunk_len,
            c.stride(0),
            c.stride(1),
            groups,
            BQ=_CHUNK,
            N=state_size,
            num_warps=4,
            num_stages=2,
        )
        _state_forward_kernel[(documents, heads, state_size // tile)](
            x, dt, a, b, initial, states, final, layout.chunk_start, layout.chunk_len, layout.doc_first, layout.doc_chunks,
            x.stride(0), x.stride(1), dt.stride(0), b.stride(0), b.stride(1), heads, heads // groups,
            HAS_INITIAL=initial is not None, BQ=_CHUNK, P=head_dim, N=state_size, BN=tile,
            num_warps=4, num_stages=2,
        )  # fmt: skip
        _scan_forward_kernel[(chunks, heads)](
            x, c, dt, a, d, scores, states, y, layout.chunk_start, layout.chunk_len,
            x.stride(0), x.stride(1), c.stride(0), c.stride(1), dt.stride(0), heads, groups, heads // groups,
            BQ=_CHUNK, P=head_dim, N=state_size,
            num_warps=4, num_stages=2,
        )  # fmt: skip
        ctx.save_for_backward(x, dt, a, d, b, c, scores, states)
        ctx.layout, ctx.has_initial = layout, initial is not None
        ctx.set_materialize_grads(False)
        return y, final

    @staticmethod
    def backward(ctx, dy, dfinal):
        x, dt, a, d, b, c, scores, states = ctx.saved_tensors
        layout = ctx.layout
        tokens, heads, head_dim = x.shape
        groups, state_size = b.shape[1:]
        chunks, documents = layout.chunks, layout.documents
        tile = min(state_size, _STATE_TILE)
        if dy is None:
            dy = torch.zeros(x.shape, device=x.device)
        dy = dy.contiguous()
        dfinal = None if dfinal is None else dfinal.contiguous()
        grads = torch.empty_like(states)
        edges = torch.empty(chunks, heads, state_size // tile, device=x.device)
        dinitial = torch.empty(documents, heads, head_dim, state_size, device=x.device) if ctx.has_initial else None
        _state_backward_kernel[(documents, heads, state_size // tile)](
            dy, c, dt, a, dfinal, states, grads, edges, dinitial, layout.chunk_start, layout.chunk_len, layout.doc_first, layout.doc_chunks,
            c.stride(0), c.stride(1), dt.stride(0), heads, heads // groups,
            HAS_DFINAL=dfinal is not None, HAS_DINITIAL=dinitial is not None,
            BQ=_CHUNK, P=head_dim, N=state_size, BN=tile, TILES=state_size // tile,
            num_warps=4, num_stages=2,
        )  # fmt: skip
        dx, db, dc = (torch.empty(t.shape, dtype=t.dtype, device=t.device) for t in (x, b, c))
        ddt = torch.empty_like(dt)
        da, dd = torch.empty(tokens, heads, device=x.device), torch.empty(tokens, heads, device=x.device)
        _head_backward_kernel[(chunks, heads)](
            x, b, c, dt, a, d, dy, scores, states, grads, edges, dx, ddt, da, dd, layout.chunk_start, layout.chunk_len,
            x.stride(0), x.stride(1), b.stride(0), b.stride(1), dt.stride(0), heads, groups, heads // groups,
            BQ=_CHUNK, P=head_dim, N=state_size, TILES=state_size // tile,
            num_warps=8, num_stages=3,
        )  # fmt: skip
        _group_backward_kernel[(chunks, groups)](
            x, b, c, dt, a, dy, scores, states, grads, db, dc, layout.chunk_start, layout.chunk_len,
            x.stride(0), x.stride(1), b.stride(0), b.stride(1), dt.stride(0), heads, groups,
            HEADS_PER_GROUP=heads // groups, BQ=_CHUNK, P=head_dim, N=state_size,
            num_warps=8, num_stages=2,
        )  # fmt: skip
        return dx, ddt, da.sum(0), dd.sum(0), db, dc, dinitial, None


def _unit_stride(tensor: torch.Tensor) -> torch.Tensor:
    """The kernels read any row and head stride but need the last axis dense."""
    return tensor if tensor.stride(-1) == 1 else tensor.contiguous()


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
    """``hidden_states`` ``[batch, length, heads, head_dim]``, ``dt`` ``[batch, length, heads]``, ``A`` and ``D``
    ``[heads]``, ``B`` and ``C`` ``[batch, length, groups, state]``, ``initial_states`` ``[sequences, heads, head_dim,
    state]``. Returns the fp32 output with the ``D`` skip added and, under ``return_final_states``, the state past each
    sequence's last token (else ``None``). The matmuls run in the dtype of ``hidden_states`` with fp32 decay and state
    accumulation.

    ``cu_seqlens`` (``[sequences + 1]`` offsets into the ``batch * length`` tokens in row-major order, ``cu_seqlens_cpu``
    its host copy) makes each span a sequence of its own from a zero state, however the rows cut it."""
    batch, length, heads, head_dim = hidden_states.shape
    groups, state_size = B.shape[2:]
    if heads % groups:
        raise ValueError(f"{heads} heads do not split into {groups} groups")
    if any(size < 16 or size & (size - 1) for size in (head_dim, state_size)):
        raise ValueError(f"head_dim {head_dim} and state size {state_size} must be powers of two of at least 16")
    documents = batch if cu_seqlens is None else cu_seqlens.numel() - 1
    if initial_states is not None and initial_states.shape[0] != documents:
        raise ValueError(
            f"initial_states has {initial_states.shape[0]} rows for the {documents} sequences of these rows"
        )
    dt = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dt = F.softplus(dt)
    dt = torch.clamp(dt, min=dt_limit[0], max=dt_limit[1]).float()

    layout = scan_layout(batch, length, cu_seqlens, cu_seqlens_cpu, hidden_states.device)
    x = hidden_states.reshape(-1, heads, head_dim)
    b, c = (tensor.to(hidden_states.dtype).reshape(batch * length, *tensor.shape[2:]) for tensor in (B, C))
    x, b, c = (_unit_stride(t) for t in (x, b, c))
    if b.stride(0) != c.stride(0) or b.stride(1) != c.stride(1):
        raise ValueError(
            "B and C must share their row and group strides: the score and backward kernels read both through"
            " one stride pair"
        )
    output, final = _Scan.apply(
        x, dt.reshape(-1, heads).contiguous(), A.float().contiguous(), D.float().contiguous(), b, c,
        None if initial_states is None else initial_states.float().contiguous(), layout,
    )  # fmt: skip
    return output.reshape(hidden_states.shape), final if return_final_states else None
