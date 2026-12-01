"""Mamba-2's mixer between its two projections as one autograd function: the causal conv, the time step, the scan with
its ``D`` skip and the gated group RMSNorm read the in projection's row in place, and the backward writes every
gradient into one buffer of that row's layout, so no split, cat or copy stands between the kernels. It saves only the
bf16 projection and recomputes the conv and the scan's forward in its backward; ``keep`` saves those instead."""

from typing import NamedTuple

import torch

from halo.kernels.mamba2_conv import conv_backward, conv_forward
from halo.kernels.mamba2_gated_norm import norm_backward, norm_forward
from halo.kernels.mamba2_scan import Steps, scan_backward, scan_forward, time_steps


class MixerShape(NamedTuple):
    heads: int
    head_dim: int
    groups: int
    state: int
    group_size: int
    eps: float
    length: int

    @property
    def inner(self) -> int:
        return self.heads * self.head_dim

    @property
    def keys(self) -> int:
        return self.groups * self.state

    def columns(self, rows: torch.Tensor):
        """The gate, the conv input and the raw time step of a projected row (or of its gradient)."""
        conv = self.inner + 2 * self.keys
        return rows[:, : self.inner], rows[:, self.inner : self.inner + conv], rows[:, self.inner + conv :]

    def operands(self, xbc: torch.Tensor):
        """x ``[tokens, heads, head_dim]``, B and C ``[tokens, groups, state]`` of a conv output row (or gradient)."""
        x, b, c = xbc.split([self.inner, self.keys, self.keys], dim=1)
        return x.view(-1, self.heads, self.head_dim), *(t.view(-1, self.groups, self.state) for t in (b, c))


def _core(s: MixerShape, rows, conv_weight, conv_bias, A, D, steps, seq, mask, layout):
    """The forward up to the norm: the conv output, the scan's saved operands and its fp32 output. A padding ``mask``
    zeroes the conv output of its padded tokens, as upstream's mixer does."""
    _, conv_in, raw = s.columns(rows)
    xbc = conv_forward(conv_in, conv_weight, conv_bias, seq, s.length, rows.new_empty(conv_in.shape))
    if mask is not None:
        xbc.mul_(mask)
    x, b, c = s.operands(xbc)
    step = time_steps(raw, steps)
    y, _, scores, states = scan_forward(x, step, A, D, b, c, None, layout)
    return xbc, (x, step, A, D, b, c, scores, states), y.view(-1, s.inner)


class _Mixer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, projected, conv_weight, conv_bias, dt_bias, A, D, norm_weight, seq, mask, layout, shape, steps, keep):
        s: MixerShape = shape
        rows = projected.reshape(-1, projected.shape[-1])
        steps = steps._replace(bias=dt_bias)
        xbc, saved, y = _core(s, rows, conv_weight, conv_bias, A, D, steps, seq, mask, layout)
        gate = s.columns(rows)[0]
        out = norm_forward(y, None, None, gate, norm_weight, s.eps, s.group_size, s.head_dim, gate.new_empty(y.shape))
        kept = (xbc, y, *saved[1:2], *saved[6:]) if keep else ()
        ctx.save_for_backward(rows, conv_weight, conv_bias, dt_bias, A, D, norm_weight, seq, mask, *kept)
        ctx.layout, ctx.shape, ctx.steps, ctx.projected_shape = layout, s, steps, projected.shape
        return out.view(*projected.shape[:-1], s.inner)

    @staticmethod
    def backward(ctx, grad):
        rows, conv_weight, conv_bias, dt_bias, A, D, norm_weight, seq, mask, *kept = ctx.saved_tensors
        s: MixerShape = ctx.shape
        steps = ctx.steps._replace(bias=dt_bias)
        if kept:
            xbc, y, step, scores, states = kept
            x, b, c = s.operands(xbc)
            saved = (x, step, A, D, b, c, scores, states)
        else:
            xbc, saved, y = _core(s, rows, conv_weight, conv_bias, A, D, steps, seq, mask, ctx.layout)
        gate, conv_in, raw = s.columns(rows)
        d_rows = torch.empty_like(rows)
        d_gate, d_conv_in, d_raw = s.columns(d_rows)
        d_y = torch.empty_like(y)
        grad = grad.reshape(-1, s.inner)
        d_norm, _ = norm_backward(grad, y, None, None, gate, norm_weight, s.eps, s.group_size, s.head_dim, d_y, None,
                                  d_gate)  # fmt: skip
        del y, kept, grad
        d_xbc = torch.empty_like(xbc)
        dx, db, dc = s.operands(d_xbc)
        d_y = d_y.view(-1, s.heads, s.head_dim)
        dA, dD, d_bias, _ = scan_backward(saved, ctx.layout, d_y, None, False, raw, steps, dx, db, dc, d_raw)
        del saved, xbc, d_y, dx, db, dc
        if mask is not None:
            d_xbc.mul_(mask)
        d_weight, d_bias_conv = conv_backward(d_xbc, conv_in, conv_weight, conv_bias, seq, s.length, d_conv_in)
        grads = (d_weight, d_bias_conv, d_bias.to(dt_bias.dtype), dA, dD.to(D.dtype), d_norm)
        return d_rows.view(ctx.projected_shape), *grads, None, None, None, None, None, None


def mamba2_mixer(
    projected: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor,
    dt_bias: torch.Tensor,
    A: torch.Tensor,
    D: torch.Tensor,
    norm_weight: torch.Tensor,
    shape: MixerShape,
    dt_limit: tuple[float, float],
    seq_idx: torch.Tensor | None,
    layout,
    attention_mask: torch.Tensor | None = None,
    keep: bool = False,
) -> torch.Tensor:
    """``projected`` ``[batch, length, gate + conv + heads]`` (the in projection's output) to the norm's output
    ``[batch, length, heads * head_dim]`` in its dtype. ``conv_weight`` ``[conv, taps]``, ``A`` the fp32 decay rates,
    ``seq_idx`` ``[batch, length]`` document ids for the conv, ``layout`` the scan's chunk table of the same documents,
    ``attention_mask`` ``[batch, length]`` zero on padding."""
    seq = None if seq_idx is None else seq_idx.reshape(-1).contiguous()
    mask = None if attention_mask is None else attention_mask.reshape(-1, 1).to(projected.dtype)
    steps = Steps.of(dt_bias, dt_limit, True, projected.dtype)
    return _Mixer.apply(
        projected, conv_weight, conv_bias, dt_bias, A, D, norm_weight, seq, mask, layout, shape, steps, keep
    )
