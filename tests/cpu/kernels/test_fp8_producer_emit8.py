"""CPU parity for the producer side FP8 emit (lever S12, P1): the norms' and the SwiGLU's in flight E4M3 operands
against the stock cast chain, the operand linear against the stock FP8 linear, the gradients through the producer's
bf16 edge, and the producer kernels' compilation without a GPU."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
import triton
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

import halo.kernels.lowp.fp8_linear as fp8_linear
from halo.kernels.fused_add_rms_norm import (
    FusedAddRMSNorm,
    _add_rms_norm_backward_kernel,
    _add_rms_norm_forward_kernel,
    _rms_norm_forward_kernel,
    add_rms_norm_emit8,
    rms_norm_emit8,
)
from halo.kernels.fused_glu import _swiglu_emit8_backward_kernel, _swiglu_emit8_forward_kernel, swiglu_emit8
from halo.kernels.lowp import fp8_cast
from halo.kernels.lowp.fp8_cast import abs_max, cast

# The capability the casts feed: a kernel body Triton cannot compile must fail here, not on a paid launch.
_TARGET = GPUTarget("cuda", 90, 32)


def _primed_scale(x: torch.Tensor) -> fp8_linear._DelayedScale:
    scale = fp8_linear._DelayedScale.like(x)
    abs_max(x, scale.amax)
    scale.primed = True
    return scale


def _scaled_mm(a, b, scale_a, scale_b, *, out_dtype, use_fast_accum):
    """What ``torch._scaled_mm`` accepts: a row major first operand and a column major second one."""
    assert a.dtype == b.dtype == torch.float8_e4m3fn
    assert a.is_contiguous()
    assert b.stride() == (1, b.shape[0])
    assert scale_a.ndim == 0 and scale_b.ndim == 0
    assert out_dtype == torch.bfloat16 and use_fast_accum
    return ((a.float() * scale_a) @ (b.float() * scale_b)).to(out_dtype)


def _stock_linear_state(y: torch.Tensor, amax_used: torch.Tensor) -> fp8_linear.FP8State:
    """A stock linear state primed so its activation cast divides by ``amax_used``, the value the producer's
    delayed scale carried when it emitted: without this the two sides quantize at different scales."""
    state = fp8_linear.FP8State(activation=fp8_linear._DelayedScale.like(y), gradient=fp8_linear._DelayedScale.like(y))
    state.activation.amax.copy_(amax_used)
    state.activation.primed = True
    return state


def test_rms_norm_emit8_operands_match_the_stock_cast():
    torch.manual_seed(3)
    rows, cols = 9, 64
    x = torch.randn(rows, cols, dtype=torch.bfloat16)
    norm = Qwen3RMSNorm(cols, eps=1e-6).to(torch.bfloat16)
    scale = _primed_scale(x)
    amax_used = scale.amax.clone()

    y_stock = norm(x)
    carried = torch.zeros((), dtype=torch.float32)
    ref_row, ref_tr, ref_deq = cast(y_stock, amax_used, carried=carried, extended=True)
    assert ref_tr is not None

    operand = rms_norm_emit8(x, norm, scale)
    assert operand is not None
    assert operand.row.dtype == torch.float8_e4m3fn and operand.transposed.shape == (cols, rows)
    torch.testing.assert_close(operand.row.view(torch.uint8), ref_row.view(torch.uint8), rtol=0, atol=0)
    torch.testing.assert_close(operand.transposed.view(torch.uint8), ref_tr.view(torch.uint8), rtol=0, atol=0)
    torch.testing.assert_close(operand.deq, ref_deq, rtol=0, atol=0)
    # the same launch measured the abs-max the next call divides by, and the scale advanced by the same swap
    torch.testing.assert_close(scale.amax, carried.clamp_min(fp8_cast.AMAX_FLOOR), rtol=0, atol=0)


def test_add_norm_emit8_operands_match_the_stock_cast():
    torch.manual_seed(4)
    rows, cols = 7, 64
    x = torch.randn(rows, cols, dtype=torch.bfloat16)
    r = torch.randn(rows, cols, dtype=torch.bfloat16)
    norm = Qwen3RMSNorm(cols, eps=1e-6).to(torch.bfloat16)
    scale = _primed_scale(x)
    amax_used = scale.amax.clone()

    s_stock = x + r
    y_stock = norm(s_stock)
    carried = torch.zeros((), dtype=torch.float32)
    ref_row, ref_tr, ref_deq = cast(y_stock, amax_used, carried=carried, extended=True)
    assert ref_tr is not None

    emitted = add_rms_norm_emit8(x, r, norm, scale)
    assert emitted is not None
    s, operand = emitted
    torch.testing.assert_close(s, s_stock, rtol=0, atol=0)
    torch.testing.assert_close(operand.row.view(torch.uint8), ref_row.view(torch.uint8), rtol=0, atol=0)
    torch.testing.assert_close(operand.transposed.view(torch.uint8), ref_tr.view(torch.uint8), rtol=0, atol=0)
    torch.testing.assert_close(operand.deq, ref_deq, rtol=0, atol=0)


def test_rms_norm_emit8_end_to_end_matches_the_stock_path_bit_for_bit(monkeypatch):
    """The full graph, producer through consumer: the input layernorm emitting its operand, one projection on it,
    and the gradients back to the norm's input and both weights, against the stock composition (fused pair with a
    zero residual, then the stock FP8 linear casting the bf16). The gradient returns through the producer's bf16
    edge, so nothing on the path quantizes it and every result is bit equal."""
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    torch.manual_seed(5)
    rows, contraction, cols = 13, 64, 48
    x0 = torch.randn(rows, contraction, dtype=torch.bfloat16)
    norm = Qwen3RMSNorm(contraction, eps=1e-6).to(torch.bfloat16)
    w_proj = torch.randn(cols, contraction, dtype=torch.bfloat16)

    # emit side
    x1 = x0.detach().clone().requires_grad_(True)
    scale = _primed_scale(x1)
    amax_used = scale.amax.clone()
    operand = rms_norm_emit8(x1, norm, scale)
    assert operand is not None
    w1 = w_proj.detach().clone().requires_grad_(True)
    out1 = fp8_linear._FP8OperandLinearFunction.apply(
        operand.row,
        operand.grad_edge,
        operand.transposed,
        operand.deq,
        w1,
        fp8_linear.FP8State(activation=fp8_linear._DelayedScale.like(x1), gradient=fp8_linear._DelayedScale.like(x1)),
        True,
    )
    dx1, dw_norm1, dw_proj1 = torch.autograd.grad(out1.sum(), (x1, norm.weight, w1))

    # stock side: the fused pair with a zero residual, then the stock linear casting the bf16
    x2 = x0.detach().clone().requires_grad_(True)
    _s2, y2 = FusedAddRMSNorm.apply(x2, torch.zeros_like(x2), norm.weight, 1e-6)
    w2 = w_proj.detach().clone().requires_grad_(True)
    out2 = fp8_linear._FP8LinearFunction.apply(y2, w2, _stock_linear_state(y2, amax_used), True)
    dx2, dw_norm2, dw_proj2 = torch.autograd.grad(out2.sum(), (x2, norm.weight, w2))

    torch.testing.assert_close(out1, out2, rtol=0, atol=0)
    torch.testing.assert_close(dx1, dx2, rtol=0, atol=0)
    torch.testing.assert_close(dw_norm1, dw_norm2, rtol=0, atol=0)
    torch.testing.assert_close(dw_proj1, dw_proj2, rtol=0, atol=0)


def test_add_norm_emit8_end_to_end_folds_the_residual_gradient_bit_for_bit(monkeypatch):
    """The post attention pair with a real residual: the emit path's total input gradient is the stock pair's,
    where the residual branch's gradient folds into the store, and the projections' gradients are untouched."""
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    torch.manual_seed(6)
    rows, contraction, cols = 11, 64, 48
    x0 = torch.randn(rows, contraction, dtype=torch.bfloat16)
    r0 = torch.randn(rows, contraction, dtype=torch.bfloat16)
    grad_s = torch.randn(rows, contraction, dtype=torch.bfloat16)
    norm = Qwen3RMSNorm(contraction, eps=1e-6).to(torch.bfloat16)
    w_proj = torch.randn(cols, contraction, dtype=torch.bfloat16)

    # emit side
    x1 = x0.detach().clone().requires_grad_(True)
    r1 = r0.detach().clone().requires_grad_(True)
    scale = _primed_scale(x1)
    amax_used = scale.amax.clone()
    emitted = add_rms_norm_emit8(x1, r1, norm, scale)
    assert emitted is not None
    s1, operand1 = emitted
    w1 = w_proj.detach().clone().requires_grad_(True)
    out1 = fp8_linear._FP8OperandLinearFunction.apply(
        operand1.row,
        operand1.grad_edge,
        operand1.transposed,
        operand1.deq,
        w1,
        fp8_linear.FP8State(activation=fp8_linear._DelayedScale.like(x1), gradient=fp8_linear._DelayedScale.like(x1)),
        True,
    )
    dx1, dr1, dw_norm1, dw_proj1 = torch.autograd.grad(out1.sum() + (s1 * grad_s).sum(), (x1, r1, norm.weight, w1))

    # stock side
    x2 = x0.detach().clone().requires_grad_(True)
    r2 = r0.detach().clone().requires_grad_(True)
    s2, y2 = FusedAddRMSNorm.apply(x2, r2, norm.weight, 1e-6)
    w2 = w_proj.detach().clone().requires_grad_(True)
    out2 = fp8_linear._FP8LinearFunction.apply(y2, w2, _stock_linear_state(y2, amax_used), True)
    dx2, dr2, dw_norm2, dw_proj2 = torch.autograd.grad(out2.sum() + (s2 * grad_s).sum(), (x2, r2, norm.weight, w2))

    torch.testing.assert_close(out1, out2, rtol=0, atol=0)
    torch.testing.assert_close(dx1, dx2, rtol=0, atol=0)
    torch.testing.assert_close(dr1, dr2, rtol=0, atol=0)
    torch.testing.assert_close(dw_norm1, dw_norm2, rtol=0, atol=0)
    torch.testing.assert_close(dw_proj1, dw_proj2, rtol=0, atol=0)


def test_operand_linear_matches_the_stock_function_bit_for_bit(monkeypatch):
    """In isolation, without a producer: the operand function on pre-cast operands against the stock function on
    the bf16, with the operand's gradient arriving through a bf16 edge as the producer's would."""
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    torch.manual_seed(7)
    rows, contraction, cols = 16, 64, 48
    y = torch.randn(rows, contraction, dtype=torch.bfloat16)
    w = torch.randn(cols, contraction, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(rows, cols, dtype=torch.bfloat16)

    y_stock = y.detach().clone().requires_grad_(True)
    w_stock = w.detach().clone().requires_grad_(True)
    out_stock = fp8_linear._FP8LinearFunction.apply(
        y_stock,
        w_stock,
        fp8_linear.FP8State(activation=fp8_linear._DelayedScale.like(y), gradient=fp8_linear._DelayedScale.like(y)),
        True,
    )
    dx_stock, dw_stock = torch.autograd.grad(out_stock, (y_stock, w_stock), g)

    scale = _primed_scale(y)
    amax_used = scale.amax.clone()
    with torch.no_grad():
        row8, tr8, deq = cast(y, amax_used, extended=True)
    edge = torch.empty(rows, contraction, dtype=torch.bfloat16).requires_grad_(True)
    w_op = w.detach().clone().requires_grad_(True)
    state = fp8_linear.FP8State(activation=scale, gradient=fp8_linear._DelayedScale.like(y))
    out_op = fp8_linear._FP8OperandLinearFunction.apply(row8, edge, tr8, deq, w_op, state, True)
    dx_op, dw_op = torch.autograd.grad(out_op, (edge, w_op), g)

    torch.testing.assert_close(out_op, out_stock, rtol=0, atol=0)
    torch.testing.assert_close(dx_op.float(), dx_stock.float(), rtol=0, atol=0)
    torch.testing.assert_close(dw_op, dw_stock, rtol=0, atol=0)


def test_begin_emit_declines_until_primed_then_caches_one_shape():
    x = torch.randn(6, 8, dtype=torch.bfloat16)
    scale = fp8_linear._DelayedScale.like(x)
    assert scale.begin_emit(6, 8, x) is None
    abs_max(x, scale.amax)
    scale.primed = True
    buffers = scale.begin_emit(6, 8, x)
    assert buffers is not None
    row, transposed, deq, edge = buffers
    assert row.shape == (6, 8) and transposed.shape == (8, 6) and row.dtype == torch.float8_e4m3fn
    assert edge.shape == (6, 8) and edge.dtype == torch.bfloat16
    again = scale.begin_emit(6, 8, x)
    assert again is not None and again[0] is row and again[1] is transposed and again[2] is deq and again[3] is edge
    grown = scale.begin_emit(10, 8, x)
    assert grown is not None and grown[0] is not row and grown[0].shape == (10, 8)


def test_advance_after_emit_swaps_the_ping_pong_pair():
    scale = fp8_linear._DelayedScale.like(torch.empty(0))
    scale.amax = torch.tensor(4.0)
    scale.next_amax = torch.tensor(9.0)
    scale.advance_after_emit()
    torch.testing.assert_close(scale.amax, torch.tensor(9.0))
    torch.testing.assert_close(scale.next_amax, torch.tensor(4.0))


def test_emit8_scale_state_matches_the_stock_path_after_every_step():
    """The S4 contract's state rule: after each producer step the delayed scale sits exactly where the stock cast
    chain would leave it, so the delayed history and every later operand stay the stock path's."""
    torch.manual_seed(11)
    rows, cols = 6, 64
    norm = Qwen3RMSNorm(cols, eps=1e-6).to(torch.bfloat16)
    emit_scale = fp8_linear._DelayedScale.like(torch.empty(0))
    stock_scale = fp8_linear._DelayedScale.like(torch.empty(0))
    for _step in range(3):
        x = torch.randn(rows, cols, dtype=torch.bfloat16)
        if not stock_scale.primed:
            # the unprimed seeding both paths share: one eager measurement, then the first delayed cast
            abs_max(x, emit_scale.amax)
            abs_max(x, stock_scale.amax)
            emit_scale.primed = stock_scale.primed = True
        # the stock path casts the value the fused pair writes, the one S4's cast chain sees
        _s, y_stock = FusedAddRMSNorm.apply(x, torch.zeros_like(x), norm.weight, 1e-6)
        ref_row, ref_tr, ref_deq = cast(y_stock, stock_scale.amax, carried=stock_scale.next_amax, extended=True)
        assert ref_tr is not None
        stock_scale.advance_after_emit()
        assert ref_tr is not None
        operand = rms_norm_emit8(x, norm, emit_scale)
        assert operand is not None
        torch.testing.assert_close(emit_scale.amax, stock_scale.amax, rtol=0, atol=0)
        torch.testing.assert_close(emit_scale.next_amax, stock_scale.next_amax, rtol=0, atol=0)
        torch.testing.assert_close(operand.row.view(torch.uint8), ref_row.view(torch.uint8), rtol=0, atol=0)
        torch.testing.assert_close(operand.transposed.view(torch.uint8), ref_tr.view(torch.uint8), rtol=0, atol=0)
        torch.testing.assert_close(operand.deq, ref_deq, rtol=0, atol=0)


def test_operand_scale_shares_one_scale_and_declines_a_stock_consumer(monkeypatch):
    monkeypatch.setattr(fp8_linear, "fused_casts", lambda t: True)
    monkeypatch.setattr(fp8_linear, "eligible", lambda *args, **kwargs: True)
    linears = []
    for _ in range(3):
        linear = torch.nn.Linear(8, 12, bias=False)
        fp8_linear.FP8Linear.convert_(linear, fp8_backward=True)
        linears.append(linear)
    like = torch.randn(6, 8, dtype=torch.bfloat16)
    for consumer in linears:
        consumer.__dict__["_fp8_state"] = fp8_linear.FP8State(
            activation=fp8_linear._DelayedScale.like(like), gradient=fp8_linear._DelayedScale.like(like)
        )

    # nothing primed yet
    assert fp8_linear.operand_scale(linears, 6, 8, like) is None
    for consumer in linears:
        consumer.__dict__["_fp8_state"].activation.primed = True

    # one stock consumer sends the whole group back to stock
    stock_group = linears[:2] + [torch.nn.Linear(8, 12, bias=False)]
    assert fp8_linear.operand_scale(stock_group, 6, 8, like) is None

    scale = fp8_linear.operand_scale(linears, 6, 8, like)
    assert scale is not None
    assert all(consumer.__dict__["_fp8_state"].activation is scale for consumer in linears)

    linears[1].__dict__["_fp8_state"].emit_failed = True
    assert fp8_linear.operand_scale(linears, 6, 8, like) is None


def test_the_dequant_fallback_stays_within_fp8_noise():
    torch.manual_seed(8)
    y = torch.randn(5, 8, dtype=torch.bfloat16)
    w = torch.randn(12, 8, dtype=torch.bfloat16)
    scale = _primed_scale(y)
    row8, tr8, deq = cast(y, scale.amax, extended=True)
    assert tr8 is not None
    operand = fp8_linear.FP8Operand(row8, tr8, deq, torch.empty_like(y))
    actual = fp8_linear._dequantized_linear(operand, w, None)
    expected = F.linear(y, w)
    error = (actual.float() - expected.float()).norm() / expected.float().norm()
    assert error < 0.06


def test_swiglu_emit8_matches_the_liger_chain():
    """The eager fallback's activation is the stock torch chain Liger's kernel reproduces (the silu rounds to
    bf16 before the multiply), and the operands are the stock cast of that activation."""
    torch.manual_seed(9)
    rows, width = 5, 32
    gate = torch.randn(rows, width, dtype=torch.bfloat16)
    up = torch.randn(rows, width, dtype=torch.bfloat16)
    torch.testing.assert_close(
        torch.nn.functional.silu(gate.float()).to(up.dtype) * up, torch.nn.functional.silu(gate) * up, rtol=0, atol=0
    )
    activation = torch.nn.functional.silu(gate) * up
    scale = _primed_scale(activation)
    amax_used = scale.amax.clone()
    operand = swiglu_emit8(gate, up, scale)
    assert operand is not None
    carried = torch.zeros((), dtype=torch.float32)
    ref_row, ref_tr, ref_deq = cast(activation, amax_used, carried=carried, extended=True)
    assert ref_tr is not None
    torch.testing.assert_close(operand.row.view(torch.uint8), ref_row.view(torch.uint8), rtol=0, atol=0)
    torch.testing.assert_close(operand.transposed.view(torch.uint8), ref_tr.view(torch.uint8), rtol=0, atol=0)
    torch.testing.assert_close(operand.deq, ref_deq, rtol=0, atol=0)
    torch.testing.assert_close(scale.amax, carried.clamp_min(fp8_cast.AMAX_FLOOR), rtol=0, atol=0)


def test_swiglu_emit8_end_to_end_matches_the_stock_combine(monkeypatch):
    """The SwiGLU's operand through the down projection, gradients back to the gate and up inputs and the down
    weight, against the stock combine plus stock linear. The forward is bit equal; the backward is Liger's
    rounding of the same arithmetic, so it sits within bf16 noise."""
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    torch.manual_seed(10)
    rows, width, hidden = 8, 32, 24
    gate0 = torch.randn(rows, width, dtype=torch.bfloat16)
    up0 = torch.randn(rows, width, dtype=torch.bfloat16)
    w_down = torch.randn(hidden, width, dtype=torch.bfloat16)

    # emit side
    gate1 = gate0.detach().clone().requires_grad_(True)
    up1 = up0.detach().clone().requires_grad_(True)
    activation1 = torch.nn.functional.silu(gate1) * up1
    scale = _primed_scale(activation1.detach().clone())
    amax_used = scale.amax.clone()
    operand = swiglu_emit8(gate1, up1, scale)
    assert operand is not None
    w1 = w_down.detach().clone().requires_grad_(True)
    out1 = fp8_linear._FP8OperandLinearFunction.apply(
        operand.row,
        operand.grad_edge,
        operand.transposed,
        operand.deq,
        w1,
        fp8_linear.FP8State(
            activation=fp8_linear._DelayedScale.like(gate1), gradient=fp8_linear._DelayedScale.like(gate1)
        ),
        True,
    )
    dgate1, dup1, dw1 = torch.autograd.grad(out1.sum(), (gate1, up1, w1))

    # stock side: the torch chain, then the stock linear casting the bf16 activation
    gate2 = gate0.detach().clone().requires_grad_(True)
    up2 = up0.detach().clone().requires_grad_(True)
    act2 = torch.nn.functional.silu(gate2) * up2
    w2 = w_down.detach().clone().requires_grad_(True)
    out2 = fp8_linear._FP8LinearFunction.apply(act2, w2, _stock_linear_state(act2, amax_used), True)
    dgate2, dup2, dw2 = torch.autograd.grad(out2.sum(), (gate2, up2, w2))

    torch.testing.assert_close(out1, out2, rtol=0, atol=0)
    torch.testing.assert_close(dgate1, dgate2, rtol=2**-6, atol=2**-7)
    torch.testing.assert_close(dup1, dup2, rtol=2**-6, atol=2**-7)
    torch.testing.assert_close(dw1, dw2, rtol=2**-6, atol=2**-7)


def test_swiglu_emit8_declines_an_unprimed_scale():
    gate = torch.randn(3, 8, dtype=torch.bfloat16)
    up = torch.randn(3, 8, dtype=torch.bfloat16)
    scale = fp8_linear._DelayedScale.like(gate)
    assert swiglu_emit8(gate, up, scale) is None


_NORM_SIGNATURE = {
    "S_ptr": "*bf16",
    "Y_ptr": "*bf16",
    "X_ptr": "*bf16",
    "R_ptr": "*bf16",
    "W_ptr": "*bf16",
    "RSTD_ptr": "*fp32",
    "ROW8_ptr": "*fp8e4nv",
    "TR8_ptr": "*fp8e4nv",
    "AMAX_IN_ptr": "*fp32",
    "AMAX_OUT_ptr": "*fp32",
    "DEQ_ptr": "*fp32",
    "row_stride": "i32",
    "rows": "i32",
    "n_cols": "i32",
    "eps": "fp32",
    "EMIT8": "constexpr",
    "BLOCK_SIZE": "constexpr",
}
_RMS_SIGNATURE = {
    "Y_ptr": "*bf16",
    "X_ptr": "*bf16",
    "W_ptr": "*bf16",
    "RSTD_ptr": "*fp32",
    "ROW8_ptr": "*fp8e4nv",
    "TR8_ptr": "*fp8e4nv",
    "AMAX_IN_ptr": "*fp32",
    "AMAX_OUT_ptr": "*fp32",
    "DEQ_ptr": "*fp32",
    "row_stride": "i32",
    "rows": "i32",
    "n_cols": "i32",
    "eps": "fp32",
    "EMIT8": "constexpr",
    "BLOCK_SIZE": "constexpr",
}


_GRAD_SIGNATURE = {
    "DS_ptr": "*bf16",
    "DY_ptr": "*bf16",
    "DX_ptr": "*bf16",
    "S_ptr": "*bf16",
    "W_ptr": "*bf16",
    "RSTD_ptr": "*fp32",
    "DW_ptr": "*fp32",
    "ROW8_ptr": "*fp8e4nv",
    "TR8_ptr": "*fp8e4nv",
    "AMAX_IN_ptr": "*fp32",
    "AMAX_OUT_ptr": "*fp32",
    "DEQ_ptr": "*fp32",
    "row_stride": "i32",
    "n_rows": "i32",
    "n_cols": "i32",
    "offset": "fp32",
    "rows_per_program": "i32",
    "BLOCK_SIZE": "constexpr",
    "COMPUTE_DW": "constexpr",
    "STAGES": "constexpr",
    "EMIT8": "constexpr",
}


@pytest.mark.parametrize(
    ("kernel", "signature", "constexprs"),
    [
        (_add_rms_norm_forward_kernel, _NORM_SIGNATURE, {"EMIT8": True, "BLOCK_SIZE": 128}),
        (_add_rms_norm_forward_kernel, _NORM_SIGNATURE, {"EMIT8": False, "BLOCK_SIZE": 128}),
        (_rms_norm_forward_kernel, _RMS_SIGNATURE, {"EMIT8": True, "BLOCK_SIZE": 128}),
        (
            _add_rms_norm_backward_kernel,
            _GRAD_SIGNATURE,
            {"EMIT8": True, "COMPUTE_DW": True, "STAGES": 1, "BLOCK_SIZE": 128},
        ),
        (
            _add_rms_norm_backward_kernel,
            _GRAD_SIGNATURE,
            {"EMIT8": False, "COMPUTE_DW": False, "STAGES": 1, "BLOCK_SIZE": 128},
        ),
        (
            _swiglu_emit8_forward_kernel,
            {
                "gate_ptr": "*bf16",
                "up_ptr": "*bf16",
                "row8_ptr": "*fp8e4nv",
                "tr8_ptr": "*fp8e4nv",
                "amax_in_ptr": "*fp32",
                "amax_out_ptr": "*fp32",
                "deq_ptr": "*fp32",
                "n_rows": "i32",
                "width": "i32",
                "stride_gate": "i32",
                "stride_up": "i32",
                "BLOCK_SIZE": "constexpr",
            },
            {"BLOCK_SIZE": 16384},
        ),
        (
            _swiglu_emit8_backward_kernel,
            {
                "dc_ptr": "*bf16",
                "gate_ptr": "*bf16",
                "up_ptr": "*bf16",
                "dgate_ptr": "*bf16",
                "dup_ptr": "*bf16",
                "width": "i32",
                "stride_gate": "i32",
                "stride_up": "i32",
                "stride_dgate": "i32",
                "stride_dup": "i32",
                "BLOCK_SIZE": "constexpr",
            },
            {"BLOCK_SIZE": 16384},
        ),
    ],
)
def test_producer_kernels_compile_without_a_gpu(kernel, signature, constexprs):
    compiled = triton.compile(ASTSource(kernel, signature, constexprs), target=_TARGET)
    assert compiled.asm["ptx"].count(".visible .entry") == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
