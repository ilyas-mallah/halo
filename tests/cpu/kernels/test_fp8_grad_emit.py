"""I3's CPU parity: the fused add and RMSNorm backward emitting the total gradient's E4M3 operands in flight.

The producer's backward computes the add's total gradient in registers, stores it bf16 for the residual stream's
edge exactly as the stock pair does, and casts the same value into the branch consumer's gradient pair in the same
launch, measuring the delayed abs-max into the consumer's gradient scale. The consumer's backward takes the pair
exactly where its own cast would have measured and advanced, so every result here (out, the gradients, the pair
itself and the scale state after the step) is the stock cast chain's bit for bit, and a declined consumer leaves
the scale where the stock chain leaves it too.
"""

from __future__ import annotations

import torch

import halo.kernels.lowp.fp8_linear as fp8_linear
from halo.kernels.fused_add_rms_norm import FusedAddRMSNorm, FusedAddRMSNormGradEmit, fused_add_rms_norm_grad_emit
from halo.kernels.lowp.fp8_cast import cast
from halo.kernels.lowp.fp8_linear import FP8State, _FP8LinearFunction

_HIDDEN = 32
_ATTN = 24


class _NormRef(torch.nn.Module):
    """What the fused pair's entries read off ``norm``: the weight tensor and the epsilon."""

    def __init__(self, weight: torch.Tensor, eps: float):
        super().__init__()
        self.weight = weight
        self.variance_epsilon = eps


def _scaled_mm(a, b, scale_a, scale_b, *, out_dtype, use_fast_accum):
    """What ``torch._scaled_mm`` accepts: a row major first operand and a column major second one."""
    assert a.dtype == b.dtype == torch.float8_e4m3fn
    assert a.is_contiguous()
    assert b.stride() == (1, b.shape[0])
    assert scale_a.ndim == 0 and scale_b.ndim == 0
    assert out_dtype == torch.bfloat16 and use_fast_accum
    return ((a.float() * scale_a) @ (b.float() * scale_b)).to(out_dtype)


def _armed_consumer(amax_grad: float, amax_act: float = 1.75):
    """An o_proj shaped consumer: a converted FP8Linear whose scales are primed, the activation at the value both
    sides' forward casts divide by and the gradient at the value the producer's emit divides by."""
    linear = torch.nn.Linear(_ATTN, _HIDDEN, bias=False)
    fp8_linear.FP8Linear.convert_(linear, fp8_backward=True)
    state = FP8State(
        activation=fp8_linear._DelayedScale.like(linear.weight), gradient=fp8_linear._DelayedScale.like(linear.weight)
    )
    state.activation.amax.copy_(torch.tensor(amax_act))
    state.activation.primed = True
    state.gradient.amax.copy_(torch.tensor(amax_grad))
    state.gradient.primed = True
    linear.__dict__["_fp8_state"] = state
    return linear, state


def _run_step(a0, r0, wn, w_o, w_y, consumer, state, emit):
    """One layer shaped step: o_proj on ``a``, the fused pair on (o_proj's output, r), one projection on the norm's
    output, loss as a weighted sum. With ``emit`` the pair's backward emits o_proj's gradient operand, which
    o_proj's backward then takes instead of casting. Returns the loss, the gradients and the consumer's gradient
    scale."""
    a = a0.detach().clone().requires_grad_(True)
    w = w_o.detach().clone().requires_grad_(True)
    r = r0.detach().clone().requires_grad_(True)
    norm_weight = wn.detach().clone().requires_grad_(True)
    attn_out = _FP8LinearFunction.apply(a, w, state, True)
    if emit:
        emitted = fused_add_rms_norm_grad_emit(attn_out, r, _NormRef(norm_weight, 1e-6), consumer)
        assert emitted is not None
        s, y = emitted
    else:
        s, y = FusedAddRMSNorm.apply(attn_out, r, norm_weight, 1e-6)
    out = _FP8LinearFunction.apply(y, w_y.detach(), state, True)
    grads = torch.autograd.grad(out.sum(), (a, w, r, norm_weight))
    return grads, state.gradient


def test_grad_emit_pair_matches_the_stock_cast_bit_for_bit():
    """The pair the producer's backward offered is the stock cast of the same total gradient at the same delayed
    scale, and the scale has not advanced when the producer is done: the advance waits for the consumer."""
    torch.manual_seed(21)
    rows = 9
    x = torch.randn(rows, _HIDDEN, dtype=torch.bfloat16).requires_grad_(True)
    r = torch.randn(rows, _HIDDEN, dtype=torch.bfloat16).requires_grad_(True)
    wn = torch.randn(_HIDDEN, dtype=torch.bfloat16).requires_grad_(True)
    grad_s = torch.randn(rows, _HIDDEN, dtype=torch.bfloat16)
    grad_y = torch.randn(rows, _HIDDEN, dtype=torch.bfloat16)
    consumer, state = _armed_consumer(amax_grad=2.5)
    amax_used = state.gradient.amax.clone()

    # stock: the pair's backward, then the cast of its total gradient at the consumer's gradient scale
    s2, y2 = FusedAddRMSNorm.apply(x, r, wn, 1e-6)
    dx2, dr2 = torch.autograd.grad((s2 * grad_s).sum() + (y2 * grad_y).sum(), (x, r))
    carried = torch.zeros((), dtype=torch.float32)
    ref_row, ref_tr, ref_deq = cast(dx2, amax_used, carried=carried, extended=True)
    assert ref_tr is not None

    # emit: the same pair through the grad emit Function, the consumer armed
    out = FusedAddRMSNormGradEmit.apply(x, r, wn, 1e-6, consumer)
    dx, dr = torch.autograd.grad((out[0] * grad_s).sum() + (out[1] * grad_y).sum(), (x, r))
    pair = state.gradient.pending_grad
    assert pair is not None
    row8, tr8, deq = pair
    torch.testing.assert_close(row8.view(torch.uint8), ref_row.view(torch.uint8), rtol=0, atol=0)
    torch.testing.assert_close(tr8.view(torch.uint8), ref_tr.view(torch.uint8), rtol=0, atol=0)
    torch.testing.assert_close(deq, ref_deq, rtol=0, atol=0)
    # the producer measured into the destination and did not advance: the consumer's backward does that
    torch.testing.assert_close(state.gradient.amax, amax_used, rtol=0, atol=0)
    torch.testing.assert_close(state.gradient.next_amax, carried, rtol=0, atol=0)
    # and the total gradient itself is the stock pair's, bit for bit, on both edges
    torch.testing.assert_close(dx, dx2, rtol=0, atol=0)
    torch.testing.assert_close(dr, dr2, rtol=0, atol=0)


def test_grad_emit_end_to_end_matches_the_stock_path_bit_for_bit(monkeypatch):
    """The full two projection graph: o_proj on the attention branch, the fused pair emitting o_proj's gradient
    operand, one projection on the norm's output. Every gradient is bit equal to the stock composition, and the
    consumer's gradient scale ends the step exactly where the stock cast chain leaves it."""
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    torch.manual_seed(22)
    rows = 11
    wn = torch.randn(_HIDDEN, dtype=torch.bfloat16)
    w_o = torch.randn(_HIDDEN, _ATTN, dtype=torch.bfloat16)
    w_y = torch.randn(16, _HIDDEN, dtype=torch.bfloat16)
    a0 = torch.randn(rows, _ATTN, dtype=torch.bfloat16)
    r0 = torch.randn(rows, _HIDDEN, dtype=torch.bfloat16)

    consumer, state1 = _armed_consumer(amax_grad=2.5)
    (da1, dw_o1, dr1, dwn1), grad_scale1 = _run_step(a0, r0, wn, w_o, w_y, consumer, state1, emit=True)
    # the consumer's backward took the pair and advanced where its cast would have
    assert state1.gradient.pending_grad is None

    _consumer2, state2 = _armed_consumer(amax_grad=2.5)
    (da2, dw_o2, dr2, dwn2), grad_scale2 = _run_step(a0, r0, wn, w_o, w_y, _consumer2, state2, emit=False)

    torch.testing.assert_close(da1, da2, rtol=0, atol=0)
    torch.testing.assert_close(dw_o1, dw_o2, rtol=0, atol=0)
    torch.testing.assert_close(dr1, dr2, rtol=0, atol=0)
    torch.testing.assert_close(dwn1, dwn2, rtol=0, atol=0)
    torch.testing.assert_close(grad_scale1.amax, grad_scale2.amax, rtol=0, atol=0)
    torch.testing.assert_close(grad_scale1.next_amax, grad_scale2.next_amax, rtol=0, atol=0)


def test_grad_emit_declines_an_unarmed_consumer_and_leaves_stock():
    """No scaling state on the consumer, no converted linear, or an unprimed gradient scale: the entry returns
    None, the caller runs the stock pair, and no offer is ever made."""
    torch.manual_seed(23)
    rows = 7
    x = torch.randn(rows, _HIDDEN, dtype=torch.bfloat16)
    r = torch.randn(rows, _HIDDEN, dtype=torch.bfloat16)
    norm = _NormRef(torch.randn(_HIDDEN, dtype=torch.bfloat16), 1e-6)
    plain = torch.nn.Linear(_ATTN, _HIDDEN, bias=False)
    assert fused_add_rms_norm_grad_emit(x, r, norm, plain) is None
    unarmed, _state = _armed_consumer(amax_grad=2.5)
    unarmed.__dict__.pop("_fp8_state")
    assert fused_add_rms_norm_grad_emit(x, r, norm, unarmed) is None
    armed, state = _armed_consumer(amax_grad=2.5)
    state.gradient.primed = False
    assert fused_add_rms_norm_grad_emit(x, r, norm, armed) is None
    assert state.gradient.pending_grad is None


def test_the_consumers_forward_clears_a_stale_offer(monkeypatch):
    """A pair left over from an earlier step is never taken: the consumer's forward clears the slot, so its
    backward casts the bf16 gradient as usual."""
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    torch.manual_seed(24)
    consumer, state = _armed_consumer(amax_grad=2.5)
    state.gradient.offer_grad_pair(
        torch.full((5, _ATTN), 1.0, dtype=torch.float8_e4m3fn),
        torch.empty((_ATTN, 5), dtype=torch.float8_e4m3fn),
        torch.tensor(2.5),
    )
    x = torch.randn(5, _ATTN, dtype=torch.bfloat16).requires_grad_(True)
    out = _FP8LinearFunction.apply(x, consumer.weight, state, True)
    assert state.gradient.pending_grad is None
    (dx,) = torch.autograd.grad(out.sum(), (x,))
    assert dx.shape == x.shape


if __name__ == "__main__":
    raise SystemExit(__import__("pytest").main([__file__, "-v"]))
