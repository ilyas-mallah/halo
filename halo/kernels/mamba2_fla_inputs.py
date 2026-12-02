"""The inputs of FLA's simple gated linear attention from a Mamba-2 layer's conv output and raw time step, in one Triton
kernel pair: ``dt`` bias, softplus and clamp, the queries and keys as C and B repeated from groups to heads, the values
``x * dt`` and the log decay ``A * dt``. The backward folds the head repeat into a group sum and returns the gradients of
``x``, ``B``, ``C``, the raw ``dt``, its bias and ``A`` from the same pass. ``dt`` is rounded to its own dtype after the
bias and after the softplus, as the unfused ops round it."""

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import log1p

_TOKENS = 16
_WARPS = 4
# torch's softplus returns its input past this, where exp would overflow its single precision.
_SOFTPLUS_THRESHOLD = 20.0


@triton.jit
def _time_step(dt_ptr, bias_ptr, tokens, tmask, stride_dt, head, lo, hi, SOFTPLUS: tl.constexpr):
    """``dt`` as the scan sees it in fp32 after the unfused ops' roundings, the bias-added and softplus values it came
    from, and whether the clamp passed the gradient."""
    raw = tl.load(dt_ptr + tokens * stride_dt + head, mask=tmask, other=0.0)
    bias = tl.load(bias_ptr + head).to(raw.dtype).to(tl.float32)
    biased = (raw.to(tl.float32) + bias).to(raw.dtype).to(tl.float32)
    activated = biased
    if SOFTPLUS:
        activated = tl.where(biased > 20.0, biased, log1p(tl.exp(biased))).to(raw.dtype).to(tl.float32)
    return biased, activated, tl.minimum(tl.maximum(activated, lo), hi)


@triton.jit
def _forward_kernel(
    x_ptr,
    dt_ptr,
    bias_ptr,
    a_ptr,
    b_ptr,
    c_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    g_ptr,
    n_tokens,
    stride_x,
    stride_dt,
    stride_b,
    stride_c,
    lo,
    hi,
    SOFTPLUS: tl.constexpr,
    HEADS: tl.constexpr,
    GROUPS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    STATE: tl.constexpr,
    TOKENS: tl.constexpr,
):
    tokens = tl.program_id(0).to(tl.int64) * TOKENS + tl.arange(0, TOKENS)
    tmask = tokens < n_tokens
    group = tl.program_id(1)
    state = tl.arange(0, STATE)
    channel = tl.arange(0, HEAD_DIM)
    keys = tl.load(b_ptr + tokens[:, None] * stride_b + group * STATE + state[None, :], mask=tmask[:, None], other=0.0)
    queries = tl.load(
        c_ptr + tokens[:, None] * stride_c + group * STATE + state[None, :], mask=tmask[:, None], other=0.0
    )
    for offset in tl.static_range(HEADS // GROUPS):
        head = group * (HEADS // GROUPS) + offset
        spot = tokens[:, None] * (HEADS * STATE) + head * STATE + state[None, :]
        tl.store(k_ptr + spot, keys.to(k_ptr.dtype.element_ty), mask=tmask[:, None])
        tl.store(q_ptr + spot, queries.to(q_ptr.dtype.element_ty), mask=tmask[:, None])
        _, _, step = _time_step(dt_ptr, bias_ptr, tokens, tmask, stride_dt, head, lo, hi, SOFTPLUS)
        tl.store(g_ptr + tokens * HEADS + head, tl.load(a_ptr + head).to(tl.float32) * step, mask=tmask)
        x = tl.load(
            x_ptr + tokens[:, None] * stride_x + head * HEAD_DIM + channel[None, :], mask=tmask[:, None], other=0.0
        )
        values = (x.to(tl.float32) * step[:, None]).to(v_ptr.dtype.element_ty)
        tl.store(
            v_ptr + tokens[:, None] * (HEADS * HEAD_DIM) + head * HEAD_DIM + channel[None, :],
            values,
            mask=tmask[:, None],
        )


@triton.jit
def _backward_kernel(
    d_q_ptr,
    d_k_ptr,
    d_v_ptr,
    d_g_ptr,
    x_ptr,
    dt_ptr,
    bias_ptr,
    a_ptr,
    d_x_ptr,
    d_dt_ptr,
    d_b_ptr,
    d_c_ptr,
    d_bias_ptr,
    d_a_ptr,
    n_tokens,
    stride_x,
    stride_dt,
    stride_d_x,
    stride_d_dt,
    stride_d_b,
    stride_d_c,
    lo,
    hi,
    SOFTPLUS: tl.constexpr,
    HEADS: tl.constexpr,
    GROUPS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    STATE: tl.constexpr,
    TOKENS: tl.constexpr,
):
    block = tl.program_id(0)
    tokens = block.to(tl.int64) * TOKENS + tl.arange(0, TOKENS)
    tmask = tokens < n_tokens
    group = tl.program_id(1)
    state = tl.arange(0, STATE)
    channel = tl.arange(0, HEAD_DIM)
    d_keys = tl.zeros([TOKENS, STATE], dtype=tl.float32)
    d_queries = tl.zeros([TOKENS, STATE], dtype=tl.float32)
    for offset in tl.static_range(HEADS // GROUPS):
        head = group * (HEADS // GROUPS) + offset
        spot = tokens[:, None] * (HEADS * STATE) + head * STATE + state[None, :]
        d_keys += tl.load(d_k_ptr + spot, mask=tmask[:, None], other=0.0).to(tl.float32)
        d_queries += tl.load(d_q_ptr + spot, mask=tmask[:, None], other=0.0).to(tl.float32)
        biased, activated, step = _time_step(dt_ptr, bias_ptr, tokens, tmask, stride_dt, head, lo, hi, SOFTPLUS)
        raw_dtype = dt_ptr.dtype.element_ty
        x = tl.load(
            x_ptr + tokens[:, None] * stride_x + head * HEAD_DIM + channel[None, :], mask=tmask[:, None], other=0.0
        ).to(tl.float32)
        d_values = tl.load(
            d_v_ptr + tokens[:, None] * (HEADS * HEAD_DIM) + head * HEAD_DIM + channel[None, :],
            mask=tmask[:, None],
            other=0.0,
        ).to(tl.float32)
        d_g = tl.load(d_g_ptr + tokens * HEADS + head, mask=tmask, other=0.0)
        a = tl.load(a_ptr + head).to(tl.float32)
        tl.store(
            d_x_ptr + tokens[:, None] * stride_d_x + head * HEAD_DIM + channel[None, :],
            (d_values * step[:, None]).to(d_x_ptr.dtype.element_ty),
            mask=tmask[:, None],
        )
        d_step = (tl.sum(d_values * x, axis=1) + d_g * a).to(raw_dtype).to(tl.float32)
        passed = (activated >= lo) & (activated <= hi)
        slope = tl.where(biased > 20.0, 1.0, tl.sigmoid(biased)) if SOFTPLUS else 1.0
        d_raw = tl.where(passed, d_step * slope, 0.0).to(raw_dtype)
        tl.store(d_dt_ptr + tokens * stride_d_dt + head, d_raw, mask=tmask)
        tl.store(d_bias_ptr + block * HEADS + head, tl.sum(tl.where(tmask, d_raw.to(tl.float32), 0.0), axis=0))
        tl.store(d_a_ptr + block * HEADS + head, tl.sum(tl.where(tmask, d_g * step, 0.0), axis=0))
    tl.store(
        d_b_ptr + tokens[:, None] * stride_d_b + group * STATE + state[None, :],
        d_keys.to(d_b_ptr.dtype.element_ty),
        mask=tmask[:, None],
    )
    tl.store(
        d_c_ptr + tokens[:, None] * stride_d_c + group * STATE + state[None, :],
        d_queries.to(d_c_ptr.dtype.element_ty),
        mask=tmask[:, None],
    )


def _rows(tensor: torch.Tensor, width: int) -> torch.Tensor:
    """``tensor`` as ``[rows, width]`` with unit column stride, copying only when its layout needs it."""
    flat = tensor.reshape(-1, width)
    return flat if flat.stride(1) == 1 else flat.contiguous()


class _FlaInputs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, dt, A, dt_bias, B, C, lo, hi, softplus):
        batch, length, heads, head_dim = x.shape
        groups, state = B.shape[2], B.shape[3]
        tokens = batch * length
        x2, b2, c2, dt2 = (
            _rows(x, heads * head_dim),
            _rows(B, groups * state),
            _rows(C, groups * state),
            _rows(dt, heads),
        )
        q = torch.empty(batch, length, heads, state, device=x.device, dtype=x.dtype)
        k = torch.empty(batch, length, heads, state, device=x.device, dtype=x.dtype)
        v = torch.empty(batch, length, heads, head_dim, device=x.device, dtype=x.dtype)
        g = torch.empty(batch, length, heads, device=x.device, dtype=torch.float32)
        _forward_kernel[(triton.cdiv(tokens, _TOKENS), groups)](
            x2,
            dt2,
            dt_bias,
            A,
            b2,
            c2,
            q,
            k,
            v,
            g,
            tokens,
            x2.stride(0),
            dt2.stride(0),
            b2.stride(0),
            c2.stride(0),
            lo,
            hi,
            SOFTPLUS=softplus,
            HEADS=heads,
            GROUPS=groups,
            HEAD_DIM=head_dim,
            STATE=state,
            TOKENS=_TOKENS,
            num_warps=_WARPS,
        )
        ctx.save_for_backward(x2, dt2, A, dt_bias)
        ctx.config = (lo, hi, softplus, x.shape, dt.shape, B.shape, C.shape, b2.stride(0), c2.stride(0))
        ctx.dtypes = (x.dtype, dt.dtype, B.dtype, C.dtype)
        return q, k, v, g

    @staticmethod
    def backward(ctx, d_q, d_k, d_v, d_g):
        x2, dt2, A, dt_bias = ctx.saved_tensors
        lo, hi, softplus, x_shape, dt_shape, b_shape, c_shape, _, _ = ctx.config
        x_dtype, dt_dtype, b_dtype, c_dtype = ctx.dtypes
        batch, length, heads, head_dim = x_shape
        groups, state = b_shape[2], b_shape[3]
        tokens = batch * length
        blocks = triton.cdiv(tokens, _TOKENS)
        device = x2.device
        d_x = torch.empty(tokens, heads * head_dim, device=device, dtype=x_dtype)
        d_dt = torch.empty(tokens, heads, device=device, dtype=dt_dtype)
        d_b = torch.empty(tokens, groups * state, device=device, dtype=b_dtype)
        d_c = torch.empty(tokens, groups * state, device=device, dtype=c_dtype)
        d_bias = torch.empty(blocks, heads, device=device, dtype=torch.float32)
        d_a = torch.empty(blocks, heads, device=device, dtype=torch.float32)
        d_q, d_k, d_v, d_g = (t.contiguous() for t in (d_q, d_k, d_v, d_g))
        _backward_kernel[(blocks, groups)](
            d_q,
            d_k,
            d_v,
            d_g,
            x2,
            dt2,
            dt_bias,
            A,
            d_x,
            d_dt,
            d_b,
            d_c,
            d_bias,
            d_a,
            tokens,
            x2.stride(0),
            dt2.stride(0),
            d_x.stride(0),
            d_dt.stride(0),
            d_b.stride(0),
            d_c.stride(0),
            lo,
            hi,
            SOFTPLUS=softplus,
            HEADS=heads,
            GROUPS=groups,
            HEAD_DIM=head_dim,
            STATE=state,
            TOKENS=_TOKENS,
            num_warps=_WARPS,
        )
        return (
            d_x.reshape(x_shape),
            d_dt.reshape(dt_shape),
            d_a.sum(0).to(A.dtype),
            d_bias.sum(0).to(dt_bias.dtype),
            d_b.reshape(b_shape),
            d_c.reshape(c_shape),
            None,
            None,
            None,
        )


def fla_scan_inputs(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    dt_bias: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(q, k, v, g)`` for ``chunk_simple_gla``: ``x`` ``[batch, length, heads, head_dim]``, ``dt`` ``[batch, length,
    heads]`` raw, ``A`` and ``dt_bias`` ``[heads]``, ``B`` and ``C`` ``[batch, length, groups, state]``, each possibly a
    strided view. ``q`` and ``k`` are ``C`` and ``B`` repeated to the heads, ``v`` is ``x * dt`` in ``x``'s dtype and
    ``g`` is ``A * dt`` in fp32."""
    heads, groups = x.shape[2], B.shape[2]
    if heads % groups:
        raise ValueError(f"{heads} heads do not divide into {groups} groups")
    return _FlaInputs.apply(x, dt, A.float(), dt_bias, B, C, float(dt_limit[0]), float(dt_limit[1]), dt_softplus)
