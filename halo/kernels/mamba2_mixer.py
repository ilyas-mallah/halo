"""Mamba-2's mixer between its two projections as one autograd function: the causal conv, the time step, the scan with
its ``D`` skip and the gated group RMSNorm read the in projection's row in place, and the backward writes every
gradient into one buffer of that row's layout, so no split, cat or copy stands between the kernels. It saves only the
bf16 projection and recomputes the conv and the scan's chunk states in its backward; ``keep`` saves those instead. The
scan's output goes through the norm on chip (``mamba2_epilogue``), so it never goes to memory."""

from typing import NamedTuple

import torch

from halo.kernels.mamba2_conv import conv_backward, conv_forward
from halo.kernels.mamba2_epilogue import scan_norm_backward, scan_norm_forward
from halo.kernels.mamba2_scan import Steps, scan_backward, scan_states, time_steps


class MixerShape(NamedTuple):
    """The norm groups are the scan groups' heads, ``heads / groups * head_dim`` channels each."""

    heads: int
    head_dim: int
    groups: int
    state: int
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
    """The conv output and the scan's operands up to its chunk states. A padding ``mask`` zeroes the conv output of its
    padded tokens, as upstream's mixer does."""
    _, conv_in, raw = s.columns(rows)
    xbc = conv_forward(conv_in, conv_weight, conv_bias, seq, s.length, rows.new_empty(conv_in.shape))
    if mask is not None:
        xbc.mul_(mask)
    x, b, c = s.operands(xbc)
    step = time_steps(raw, steps)
    _, scores, states = scan_states(x, step, A, b, c, None, layout)
    return xbc, (x, step, A, D, b, c, scores, states)


class _Mixer(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, projected, conv_weight, conv_bias, dt_bias, A, D, norm_weight, seq, mask, layout, shape, steps, keep
    ):
        s: MixerShape = shape
        rows = projected.reshape(-1, projected.shape[-1])
        steps = steps._replace(bias=dt_bias)
        xbc, (x, step, _, _, _, c, scores, states) = _core(
            s, rows, conv_weight, conv_bias, A, D, steps, seq, mask, layout
        )
        gate = s.columns(rows)[0]
        out = scan_norm_forward(
            x, step, A, D, c, scores, states, layout, gate, norm_weight, s.eps, gate.new_empty(gate.shape)
        )
        kept = (xbc, step, scores, states) if keep else ()
        ctx.save_for_backward(rows, conv_weight, conv_bias, dt_bias, A, D, norm_weight, seq, mask, *kept)
        ctx.layout, ctx.shape, ctx.steps, ctx.projected_shape = layout, s, steps, projected.shape
        return out.view(*projected.shape[:-1], s.inner)

    @staticmethod
    def backward(ctx, grad):
        rows, conv_weight, conv_bias, dt_bias, A, D, norm_weight, seq, mask, *kept = ctx.saved_tensors
        s: MixerShape = ctx.shape
        steps = ctx.steps._replace(bias=dt_bias)
        if kept:
            xbc, step, scores, states = kept
            x, b, c = s.operands(xbc)
            saved = (x, step, A, D, b, c, scores, states)
        else:
            xbc, saved = _core(s, rows, conv_weight, conv_bias, A, D, steps, seq, mask, ctx.layout)
        del kept
        x, step, _, _, b, c, scores, states = saved
        gate, conv_in, raw = s.columns(rows)
        d_rows = torch.empty_like(rows)
        d_gate, d_conv_in, d_raw = s.columns(d_rows)
        d_y = x.new_empty(x.shape)
        grad = grad.reshape(-1, s.inner)
        d_norm = scan_norm_backward(grad, x, step, A, D, c, scores, states, ctx.layout, gate, norm_weight, s.eps, d_y,
                                    d_gate)  # fmt: skip
        del grad
        d_xbc = torch.empty_like(xbc)
        dx, db, dc = s.operands(d_xbc)
        dA, dD, d_bias, _ = scan_backward(saved, ctx.layout, d_y, None, False, raw, steps, dx, db, dc, d_raw)
        del saved, xbc, x, b, c, scores, states, d_y, dx, db, dc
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
    if shape.heads % shape.groups:
        raise ValueError(f"{shape.heads} heads do not split into {shape.groups} groups")
    seq = None if seq_idx is None else seq_idx.reshape(-1).contiguous()
    mask = None if attention_mask is None else attention_mask.reshape(-1, 1).to(projected.dtype)
    steps = Steps.of(dt_bias, dt_limit, True, projected.dtype)
    return _Mixer.apply(
        projected, conv_weight, conv_bias, dt_bias, A, D, norm_weight, seq, mask, layout, shape, steps, keep
    )
