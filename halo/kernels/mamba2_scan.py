"""Mamba-2's state space scan as six Triton kernels and one autograd function, after the paper's chunked SSD form.

Tokens are cut into chunks of ``CHUNK`` that never cross a document: a forward sweep carries the state across a
document's chunks, each chunk's output is its causal mixing plus the carried state read through C, and the backward
sweeps the chunks in reverse; a chunk's score plane is rebuilt where it is read, unless ``recompute_scores=False``."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from halo.kernels.mamba2_einsum import checked_offsets, mamba2_einsum_scan
from halo.kernels.triton_launch import install_cached_launch

CHUNK = 64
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
def _step_and_slope(raw, bias, low, high, SOFTPLUS: tl.constexpr):
    """The time step, and the factor that carries its gradient to ``raw``. Each eager op rounds to the raw dtype, and so
    does ``clamp`` its limits, which the caller rounds."""
    shifted = (raw.to(tl.float32) + bias.to(raw.dtype).to(tl.float32)).to(raw.dtype).to(tl.float32)
    step, slope = shifted, tl.full(shifted.shape, 1.0, tl.float32)
    if SOFTPLUS:
        step = tl.where(shifted > 20.0, shifted, libdevice.log1p(tl.exp(shifted)).to(raw.dtype).to(tl.float32))
        slope = tl.where(shifted > 20.0, 1.0, tl.sigmoid(shifted))
    slope = tl.where((step >= low) & (step <= high), slope, 0.0)
    return tl.minimum(tl.maximum(step, low), high), slope


@install_cached_launch
@triton.jit
def _steps_kernel(
    raw_ptr, bias_ptr, step_ptr, tokens, stride_raw, low, high, heads, SOFTPLUS: tl.constexpr, BH: tl.constexpr,
    BT: tl.constexpr,
):  # fmt: skip
    """``step[t, h]`` in fp32 from the raw input's row ``t``."""
    rows = tl.program_id(0) * BT + tl.arange(0, BT)
    lanes = tl.arange(0, BH)
    valid = (rows[:, None] < tokens) & (lanes[None, :] < heads)
    raw = tl.load(raw_ptr + rows[:, None].to(tl.int64) * stride_raw + lanes[None, :], mask=valid, other=0.0)
    bias = tl.load(bias_ptr + lanes, mask=lanes < heads, other=0.0)
    step, _ = _step_and_slope(raw, bias[None, :], low, high, SOFTPLUS)
    tl.store(step_ptr + rows[:, None] * heads + lanes[None, :], step, mask=valid)


@install_cached_launch
@triton.jit
def _group_scores_kernel(
    c_ptr, b_ptr, scores_ptr, chunk_start, chunk_len, stride_t, stride_g, groups, BQ: tl.constexpr, N: tl.constexpr
):
    """``scores[chunk, group] = C B^T`` over the chunk's tokens, which only the saved-scores path asks for."""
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


@install_cached_launch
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
def chunk_output(
    x_ptr, dt_ptr, a_ptr, d_ptr, states_ptr, scores, c, chunk, head, tokens, valid, stride_x_t, stride_x_h,
    stride_dt_t, heads, BQ: tl.constexpr, P: tl.constexpr, N: tl.constexpr,
):  # fmt: skip
    """One head's ``[BQ, P]`` output of a chunk: the causal mixing of its tokens through the group's ``scores``, the
    entering state read through the group's ``c``, and the ``D`` skip."""
    rows, ps, ns = tl.arange(0, BQ), tl.arange(0, P), tl.arange(0, N)
    dt, running, _ = _decay(dt_ptr, tl.load(a_ptr + head), tokens, valid, head, stride_dt_t)
    reach = tl.where(rows[:, None] >= rows[None, :], running[:, None] - running[None, :], -float("inf"))
    x = tl.load(x_ptr + tokens[:, None] * stride_x_t + head * stride_x_h + ps[None, :], mask=valid[:, None], other=0.0)
    y = _dot((scores * tl.exp(reach) * dt[None, :]).to(x.dtype), x)
    state = tl.load(states_ptr + (chunk * heads + head).to(tl.int64) * P * N + ps[:, None] * N + ns[None, :])
    return (
        y + tl.exp(running)[:, None] * _dot(c, tl.trans(state.to(c.dtype))) + tl.load(d_ptr + head) * x.to(tl.float32)
    )


@triton.jit
def chunk_group(scores_ptr, c_ptr, chunk_start, chunk_len, chunk, group, groups, stride_c_t, stride_c_g,
                BQ: tl.constexpr, N: tl.constexpr):  # fmt: skip
    """A chunk's tokens, their mask, and the group's saved scores and C, which its heads share."""
    rows = tl.arange(0, BQ)
    tokens = tl.load(chunk_start + chunk).to(tl.int64) + rows
    valid = rows < tl.load(chunk_len + chunk)
    scores = tl.load(scores_ptr + (chunk * groups + group) * BQ * BQ + rows[:, None] * BQ + rows[None, :])
    c = tl.load(
        c_ptr + tokens[:, None] * stride_c_t + group * stride_c_g + tl.arange(0, N)[None, :], mask=valid[:, None],
        other=0.0,
    )  # fmt: skip
    return tokens, valid, scores, c


@triton.jit
def chunk_group_rebuilt(
    b_ptr, c_ptr, chunk_start, chunk_len, chunk, group, groups, stride_b_t, stride_b_g, stride_c_t, stride_c_g,
    BQ: tl.constexpr, N: tl.constexpr,
):  # fmt: skip
    """``chunk_group`` with the plane rebuilt from the B and C tiles, for the path that saves no plane."""
    rows = tl.arange(0, BQ)
    tokens = tl.load(chunk_start + chunk).to(tl.int64) + rows
    valid = rows < tl.load(chunk_len + chunk)
    c = tl.load(
        c_ptr + tokens[:, None] * stride_c_t + group * stride_c_g + tl.arange(0, N)[None, :], mask=valid[:, None],
        other=0.0,
    )  # fmt: skip
    b = tl.load(
        b_ptr + tokens[:, None] * stride_b_t + group * stride_b_g + tl.arange(0, N)[None, :], mask=valid[:, None],
        other=0.0,
    )  # fmt: skip
    return tokens, valid, _dot(c, tl.trans(b)), c


@install_cached_launch
@triton.jit
def _scan_forward_kernel(
    x_ptr, b_ptr, c_ptr, dt_ptr, a_ptr, d_ptr, scores_ptr, states_ptr, y_ptr, chunk_start, chunk_len,
    stride_x_t, stride_x_h, stride_b_t, stride_b_g, stride_c_t, stride_c_g, stride_dt_t, heads, groups,
    heads_per_group, RECOMPUTE: tl.constexpr, BQ: tl.constexpr, P: tl.constexpr, N: tl.constexpr,
):  # fmt: skip
    """One chunk of one head: the causal mixing of the chunk's tokens plus the entering state read through C."""
    chunk, head = tl.program_id(0), tl.program_id(1)
    group = head // heads_per_group
    if RECOMPUTE:  # the plane is not saved, so the helper rebuilds it from B and C
        tokens, valid, scores, c = chunk_group_rebuilt(
            b_ptr,
            c_ptr,
            chunk_start,
            chunk_len,
            chunk,
            group,
            groups,
            stride_b_t,
            stride_b_g,
            stride_c_t,
            stride_c_g,
            BQ,
            N,
        )
    else:
        tokens, valid, scores, c = chunk_group(
            scores_ptr, c_ptr, chunk_start, chunk_len, chunk, group, groups, stride_c_t, stride_c_g, BQ, N
        )
    y = chunk_output(x_ptr, dt_ptr, a_ptr, d_ptr, states_ptr, scores, c, chunk, head, tokens, valid, stride_x_t,
                     stride_x_h, stride_dt_t, heads, BQ, P, N)  # fmt: skip
    ps = tl.arange(0, P)
    tl.store(y_ptr + tokens[:, None] * heads * P + head * P + ps[None, :], y, mask=valid[:, None])


@install_cached_launch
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


@install_cached_launch
@triton.jit
def _head_backward_kernel(
    x_ptr, b_ptr, c_ptr, dt_ptr, a_ptr, d_ptr, dy_ptr, scores_ptr, states_ptr, grads_ptr, edges_ptr, dx_ptr, draw_ptr,
    partial_ptr, raw_ptr, bias_ptr, low, high, tokens_total, chunk_start, chunk_len, stride_x_t, stride_x_h, stride_b_t,
    stride_b_g, stride_c_t, stride_c_g, stride_dt_t, stride_dx_t, stride_raw, stride_draw, heads, groups,
    heads_per_group, SOFTPLUS: tl.constexpr, RECOMPUTE: tl.constexpr, BQ: tl.constexpr, P: tl.constexpr,
    N: tl.constexpr, TILES: tl.constexpr,
):  # fmt: skip
    """One chunk of one head: the gradients of x and the raw step, and per token terms of those of A, D and the bias."""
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
        b_ptr + tokens[:, None] * stride_b_t + group * stride_b_g + ns[None, :], mask=valid[:, None], other=0.0
    )
    c = tl.load(
        c_ptr + tokens[:, None] * stride_c_t + group * stride_c_g + ns[None, :], mask=valid[:, None], other=0.0
    )
    if RECOMPUTE:  # the plane is not saved, so build it here from the B and C tiles this kernel loads anyway
        scores = _dot(c, tl.trans(b))
    else:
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
    # sm_100: Triton 3.6 aborts on a scalar sum of a dot derived 1D tensor, a sum from a 2D parent compiles
    edge = tl.sum(d_state[:, None], axis=0) + tl.sum(
        tl.load(edges_ptr + (chunk * heads + head) * TILES + tl.arange(0, TILES)), axis=0
    )
    d_running += tl.where(rows == BQ - 1, edge, 0.0)

    d_values += d_into
    d_log = tl.cumsum(d_running, axis=0, reverse=True)
    tl.store(
        dx_ptr + tokens[:, None] * stride_dx_t + head * P + ps[None, :],
        (d_values * dt[:, None] + tl.load(d_ptr + head) * dy).to(dx_ptr.dtype.element_ty),
        mask=valid[:, None],
    )
    raw = tl.load(raw_ptr + tokens * stride_raw + head, mask=valid, other=0.0)
    _, slope = _step_and_slope(raw, tl.load(bias_ptr + head), low, high, SOFTPLUS)
    d_raw = (tl.sum(d_values * x32, axis=1) + d_log * a_head) * slope
    tl.store(draw_ptr + tokens * stride_draw + head, d_raw.to(draw_ptr.dtype.element_ty), mask=valid)
    per_token = partial_ptr + tokens * heads + head
    tl.store(per_token, d_log * dt, mask=valid)
    tl.store(per_token + tokens_total * heads, tl.sum(dy * x32, axis=1), mask=valid)
    tl.store(per_token + 2 * tokens_total * heads, d_raw, mask=valid)


@install_cached_launch
@triton.jit
def _group_backward_kernel(
    x_ptr, b_ptr, c_ptr, dt_ptr, a_ptr, dy_ptr, states_ptr, grads_ptr, db_ptr, dc_ptr,
    chunk_start, chunk_len, stride_x_t, stride_x_h, stride_b_t, stride_b_g, stride_c_t, stride_c_g, stride_dt_t,
    stride_db_t, stride_dc_t, heads, groups, HEADS_PER_GROUP: tl.constexpr, BQ: tl.constexpr, P: tl.constexpr,
    N: tl.constexpr,
):  # fmt: skip
    """One chunk of one head group: the gradients of B and C, summed over the group's heads."""
    chunk, group = tl.program_id(0), tl.program_id(1)
    rows, cols, ps, ns = tl.arange(0, BQ), tl.arange(0, BQ)[None, :], tl.arange(0, P), tl.arange(0, N)
    tokens = tl.load(chunk_start + chunk).to(tl.int64) + rows
    valid = rows < tl.load(chunk_len + chunk)
    b = tl.load(
        b_ptr + tokens[:, None] * stride_b_t + group * stride_b_g + ns[None, :], mask=valid[:, None], other=0.0
    )
    c = tl.load(
        c_ptr + tokens[:, None] * stride_c_t + group * stride_c_g + ns[None, :], mask=valid[:, None], other=0.0
    )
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
    lanes = group * N + ns[None, :]
    tl.store(db_ptr + tokens[:, None] * stride_db_t + lanes, d_b.to(db_ptr.dtype.element_ty), mask=valid[:, None])
    tl.store(dc_ptr + tokens[:, None] * stride_dc_t + lanes, d_c.to(dc_ptr.dtype.element_ty), mask=valid[:, None])


class _Layout(NamedTuple):
    """Chunks in token order, each at most ``CHUNK`` tokens of one document, and where each document's chunks are."""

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
    per_doc = -(-lengths // CHUNK)
    first = torch.cumsum(per_doc, 0) - per_doc
    doc = torch.repeat_interleave(torch.arange(lengths.numel()), per_doc)
    start = cu_seqlens[:-1][doc] + (torch.arange(doc.numel()) - first[doc]) * CHUNK
    chunk_len = torch.minimum(cu_seqlens[1:][doc] - start, torch.tensor(CHUNK))
    return _Layout(*(tensor.to(device=device, dtype=torch.int32) for tensor in (start, chunk_len, first, per_doc)))


_row_layouts: dict[tuple[int, int, torch.device], _Layout] = {}
_packed_layouts: dict[tuple[tuple[int, ...], torch.device], _Layout] = {}


def _capturing() -> bool:
    return torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing()


def _row_layout(rows: int, length: int, device: torch.device) -> _Layout:
    key = (rows, length, device)
    if key not in _row_layouts:
        if _capturing():
            raise RuntimeError(
                f"the chunk table of {rows}x{length} is not built yet; call the scan once outside capture first"
            )
        if len(_row_layouts) >= 16:
            _row_layouts.pop(next(iter(_row_layouts)))
        _row_layouts[key] = _build_layout(torch.arange(rows + 1) * length, device)
    return _row_layouts[key]


class Steps(NamedTuple):
    """How the raw input becomes the time step: plus ``bias``, softplus when set, clamped to ``low`` and ``high``."""

    bias: torch.Tensor
    low: float
    high: float
    softplus: bool

    @classmethod
    def of(cls, bias: torch.Tensor, limits: tuple[float, float], softplus: bool, dtype: torch.dtype) -> "Steps":
        """``clamp`` rounds its limits to the input's dtype, so they are rounded here as well."""
        low, high = torch.tensor(limits, dtype=dtype).tolist()
        return cls(bias.contiguous(), low, high, softplus)


def time_steps(raw: torch.Tensor, steps: Steps) -> torch.Tensor:
    """``raw`` ``[tokens, heads]`` rows (any row stride) to the fp32 time step ``[tokens, heads]``."""
    tokens, heads = raw.shape
    step = torch.empty(tokens, heads, device=raw.device, dtype=torch.float32)
    _steps_kernel[(triton.cdiv(tokens, 64),)](
        raw, steps.bias, step, tokens, raw.stride(0), steps.low, steps.high, heads, SOFTPLUS=steps.softplus,
        BH=triton.next_power_of_2(heads), BT=64,
    )  # fmt: skip
    return step


def scan_states(x, step, a, b, c, initial, layout, recompute: bool = False):
    """x ``[tokens, heads, P]``, ``step`` ``[tokens, heads]`` fp32, B and C ``[tokens, groups, N]``, unit last stride.
    Returns the final states, and the chunk scores (``None`` under ``recompute``, the plane no longer existing) and
    the entering states the output and the backward read."""
    _, heads, head_dim = x.shape
    groups, state_size = b.shape[1:]
    chunks, documents = layout.chunks, layout.documents
    tile = min(state_size, _STATE_TILE)
    scores = None if recompute else torch.empty(chunks, groups, CHUNK, CHUNK, device=x.device)
    states = torch.empty(chunks, heads, head_dim, state_size, device=x.device, dtype=x.dtype)
    final = torch.empty(documents, heads, head_dim, state_size, device=x.device)
    if not recompute:
        _group_scores_kernel[(chunks, groups)](
            c, b, scores, layout.chunk_start, layout.chunk_len, c.stride(0), c.stride(1), groups, BQ=CHUNK,
            N=state_size, num_warps=4, num_stages=2,
        )  # fmt: skip
    _state_forward_kernel[(documents, heads, state_size // tile)](
        x, step, a, b, initial, states, final, layout.chunk_start, layout.chunk_len, layout.doc_first, layout.doc_chunks,
        x.stride(0), x.stride(1), step.stride(0), b.stride(0), b.stride(1), heads, heads // groups,
        HAS_INITIAL=initial is not None, BQ=CHUNK, P=head_dim, N=state_size, BN=tile, num_warps=4, num_stages=2,
    )  # fmt: skip
    return final, scores, states


def scan_forward(x, step, a, d, b, c, initial, layout, recompute: bool = False):
    """``scan_states`` and the fp32 output ``[tokens, heads, P]``."""
    final, scores, states = scan_states(x, step, a, b, c, initial, layout, recompute)
    tokens, heads, head_dim = x.shape
    groups, state_size = b.shape[1:]
    y = torch.empty(tokens, heads, head_dim, device=x.device)
    _scan_forward_kernel[(layout.chunks, heads)](
        x, b, c, step, a, d, scores, states, y, layout.chunk_start, layout.chunk_len,
        x.stride(0), x.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1), step.stride(0), heads, groups,
        heads // groups, RECOMPUTE=scores is None, BQ=CHUNK, P=head_dim, N=state_size, num_warps=4, num_stages=2,
    )  # fmt: skip
    return y, final, scores, states


def scan_backward(saved, layout, dy, dfinal, has_initial, raw, steps, dx, db, dc, draw):
    """Writes the gradients of x, B, C and the raw step into ``dx``, ``db``, ``dc`` and ``draw`` (rows with any row
    stride and the inputs' inner layout). Returns those of A, D and the bias, fp32, and of the initial states."""
    x, step, a, d, b, c, scores, states = saved
    recompute = scores is None
    tokens, heads, head_dim = x.shape
    groups, state_size = b.shape[1:]
    chunks, documents = layout.chunks, layout.documents
    tile = min(state_size, _STATE_TILE)
    grads = torch.empty_like(states)
    edges = torch.empty(chunks, heads, state_size // tile, device=x.device)
    dinitial = torch.empty(documents, heads, head_dim, state_size, device=x.device) if has_initial else None
    _state_backward_kernel[(documents, heads, state_size // tile)](
        dy, c, step, a, dfinal, states, grads, edges, dinitial, layout.chunk_start, layout.chunk_len, layout.doc_first,
        layout.doc_chunks, c.stride(0), c.stride(1), step.stride(0), heads, heads // groups,
        HAS_DFINAL=dfinal is not None, HAS_DINITIAL=dinitial is not None,
        BQ=CHUNK, P=head_dim, N=state_size, BN=tile, TILES=state_size // tile, num_warps=4, num_stages=2,
    )  # fmt: skip
    partial = torch.empty(3, tokens, heads, device=x.device)
    # fp32 tiles at a 128 wide state fit a 99 KB shared memory only unpipelined.
    stages = 3 if x.element_size() == 2 else 1
    _head_backward_kernel[(chunks, heads)](
        x, b, c, step, a, d, dy, scores, states, grads, edges, dx, draw, partial, raw, steps.bias, steps.low, steps.high,
        tokens, layout.chunk_start, layout.chunk_len, x.stride(0), x.stride(1), b.stride(0), b.stride(1), c.stride(0),
        c.stride(1), step.stride(0), dx.stride(0), raw.stride(0), draw.stride(0), heads, groups, heads // groups,
        SOFTPLUS=steps.softplus, RECOMPUTE=recompute, BQ=CHUNK, P=head_dim, N=state_size,
        TILES=state_size // tile, num_warps=8, num_stages=stages,
    )  # fmt: skip
    _group_backward_kernel[(chunks, groups)](
        x, b, c, step, a, dy, states, grads, db, dc, layout.chunk_start, layout.chunk_len,
        x.stride(0), x.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1), step.stride(0), db.stride(0),
        dc.stride(0), heads, groups, HEADS_PER_GROUP=heads // groups, BQ=CHUNK, P=head_dim, N=state_size,
        num_warps=8, num_stages=min(stages, 2),
    )  # fmt: skip
    da, dd, dbias = partial.sum(1)
    return da, dd, dbias, dinitial


class _Scan(torch.autograd.Function):
    """``y[t] = C_t . h_t`` with ``h_t = exp(A dt_t) h_(t-1) + dt_t x_t B_t^T`` per head, the state ``h`` ``[P, N]``."""

    @staticmethod
    def forward(ctx, x, raw, a, d, b, c, bias, initial, layout, steps, recompute):
        steps = steps._replace(bias=bias)
        step = time_steps(raw, steps)
        y, final, scores, states = scan_forward(x, step, a, d, b, c, initial, layout, recompute)
        if recompute:
            ctx.save_for_backward(x, step, a, d, b, c, states, raw, bias)
        else:
            ctx.save_for_backward(x, step, a, d, b, c, scores, states, raw, bias)
        ctx.layout, ctx.steps, ctx.has_initial, ctx.recompute = layout, steps, initial is not None, recompute
        ctx.set_materialize_grads(False)
        return y, final

    @staticmethod
    def backward(ctx, dy, dfinal):
        *saved, raw, bias = ctx.saved_tensors
        if ctx.recompute:
            saved = [*saved[:6], None, *saved[6:]]
        x, b, c = saved[0], saved[4], saved[5]
        dy = torch.zeros(x.shape, device=x.device) if dy is None else dy.contiguous()
        dfinal = None if dfinal is None else dfinal.contiguous()
        dx, db, dc, draw = (torch.empty(t.shape, dtype=t.dtype, device=t.device) for t in (x, b, c, raw))
        da, dd, dbias, dinitial = scan_backward(
            saved, ctx.layout, dy, dfinal, ctx.has_initial, raw, ctx.steps._replace(bias=bias), dx, db, dc, draw
        )
        return dx, draw, da, dd, db, dc, dbias.to(bias.dtype), dinitial, None, None, None


def _unit_stride(tensor: torch.Tensor) -> torch.Tensor:
    """The kernels read any row and head stride but need the last axis dense."""
    return tensor if tensor.stride(-1) == 1 else tensor.contiguous()


def scan_layout(batch: int, length: int, cu_seqlens, cu_seqlens_cpu, device) -> _Layout:
    """The chunk table of a call, for a caller that builds it outside the captured region. It is host work: the
    row table is cached per shape and the packed table per document mix, so one eager call warms them, every
    layer of a step then reuses the same tensors with no host to device copy, and a warmed packed mix replays
    its table under CUDA graph capture; a mix first seen under capture still raises, warm it outside capture
    first. A captured packed graph replays the table of the mix it was warmed on, so a caller whose mixes vary
    between replays of one shape keeps them eager."""
    if cu_seqlens is None:
        return _row_layout(batch, length, device)
    host = cu_seqlens_cpu if cu_seqlens_cpu is not None else cu_seqlens.cpu()
    key = (tuple(checked_offsets(host.tolist(), batch * length)), device)
    if key not in _packed_layouts:
        if _capturing():
            raise RuntimeError(
                f"the chunk table of {host.numel() - 1} documents is not built yet; call the scan once"
                " outside capture first"
            )
        if len(_packed_layouts) >= 64:
            _packed_layouts.pop(next(iter(_packed_layouts)))
        _packed_layouts[key] = _build_layout(host, device)
    return _packed_layouts[key]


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
    recompute_scores: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``hidden_states`` ``[batch, length, heads, head_dim]``, ``dt`` ``[batch, length, heads]``, ``A`` and ``D``
    ``[heads]``, ``B`` and ``C`` ``[batch, length, groups, state]``, ``initial_states`` ``[sequences, heads, head_dim,
    state]``. Returns the fp32 output with the ``D`` skip added and, under ``return_final_states``, the state past each
    sequence's last token (else ``None``). The matmuls run in the dtype of ``hidden_states`` with fp32 decay and state
    accumulation. The time step is ``dt + dt_bias``, through softplus when ``dt_softplus``, clamped to ``dt_limit``,
    each step rounded to ``dt``'s dtype as the eager ops round it. ``recompute_scores`` rebuilds each chunk's
    ``C B^T`` plane in the kernels that read it, so nothing of it is saved for the backward. ``False`` keeps the
    plane in an fp32 buffer instead, which the equality harness compares against.

    ``cu_seqlens`` (``[sequences + 1]`` offsets into the ``batch * length`` tokens in row-major order, ``cu_seqlens_cpu``
    its host copy) makes each span a sequence of its own from a zero state, however the rows cut it."""
    batch, length, heads, head_dim = hidden_states.shape
    groups, state_size = B.shape[2:]
    if not hidden_states.is_cuda:  # the Triton kernels have no CPU driver, so the einsum pipeline stands in with
        # the base's contract; the geometry and rows checks below hold the Triton launch only
        return mamba2_einsum_scan(
            hidden_states,
            dt,
            A,
            B,
            C,
            D,
            dt_bias,
            dt_softplus,
            dt_limit,
            initial_states,
            return_final_states,
            cu_seqlens,
            cu_seqlens_cpu,
        )
    if heads % groups:
        raise ValueError(f"{heads} heads do not split into {groups} groups")
    if any(size < 16 or size & (size - 1) for size in (head_dim, state_size)):
        raise ValueError(f"head_dim {head_dim} and state size {state_size} must be powers of two of at least 16")
    documents = batch if cu_seqlens is None else cu_seqlens.numel() - 1
    if initial_states is not None and initial_states.shape[0] != documents:
        raise ValueError(
            f"initial_states has {initial_states.shape[0]} rows for the {documents} sequences of these rows"
        )
    layout = scan_layout(batch, length, cu_seqlens, cu_seqlens_cpu, hidden_states.device)
    x = hidden_states.reshape(-1, heads, head_dim)
    b, c = (tensor.to(hidden_states.dtype).reshape(batch * length, *tensor.shape[2:]) for tensor in (B, C))
    x, b, c = (_unit_stride(t) for t in (x, b, c))
    if b.stride(0) != c.stride(0) or b.stride(1) != c.stride(1):
        raise ValueError(
            "B and C must share their row and group strides: the score and backward kernels read both through"
            " one stride pair"
        )
    steps = Steps.of(dt_bias, dt_limit, dt_softplus, dt.dtype)
    output, final = _Scan.apply(
        x, _unit_stride(dt.reshape(-1, heads)), A.float().contiguous(), D.float().contiguous(),
        b, c, steps.bias,
        None if initial_states is None else initial_states.float().contiguous(), layout, steps, recompute_scores,
    )  # fmt: skip
    return output.reshape(hidden_states.shape), final if return_final_states else None
