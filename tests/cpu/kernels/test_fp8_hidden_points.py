"""The FP8 projections at the token counts a hidden point may take, through the real dispatch on a stand-in card (the
shape matrix's ``card``: ``torch._scaled_mm`` replaced by the repo's CPU emulation, casts through torch): every row
count from 1 to 4097 ends with finite output and gradients inside the FP8 error of the BF16 linear, with the plain
call, the outlier split and the delayed split; a projection too narrow for the scaled matmul, a batch too small for the
cost gate and a cuBLAS refusal all fall back to BF16 and say so once per cause."""

import logging

import pytest
import torch
import torch.nn.functional as F

from halo.kernels.lowp import fp8_cast, fp8_linear
from tests.common.fake_cuda import CudaLike
from tests.cpu.kernels.test_fp8_linear import _scaled_mm

ROWS = [1, 2, 3, 7, 15, 16, 17, 127, 128, 129, 1000, 1023, 2049, 4097]
FP8_ERROR = 0.1
DELAYED_FEW_ROWS_ERROR = 0.25
LOGGER = "halo.kernels.lowp.fp8_linear"
# The share the SFT row selects, and Qwen3-4B's k projection (the narrowest the stack converts).
SHARE = 0.0016
QWEN3_K_PROJECTION = (2560, 1024)


@pytest.fixture
def card(monkeypatch):
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    monkeypatch.setattr(fp8_linear, "fused_casts", lambda like: True)
    monkeypatch.setattr(fp8_linear, "_workspace_fits", lambda like, needed: True)
    monkeypatch.setattr(fp8_cast, "fused_casts", lambda x: False)
    real = fp8_linear.take_outliers
    monkeypatch.setattr(
        fp8_linear, "take_outliers", lambda columns, count, *, fused: real(columns, count, fused=False)
    )
    fp8_linear._logged_declines.clear()
    fp8_linear._declined_shapes.clear()
    _scaled_mm.calls = []
    yield _scaled_mm.calls
    fp8_linear._logged_declines.clear()
    fp8_linear._declined_shapes.clear()


def _projection(contraction, cols, *, fp8_backward=True, share=0.0, delayed=False):
    torch.manual_seed(1)
    linear = torch.nn.Linear(contraction, cols, bias=False).to(torch.bfloat16)
    fp8_linear.FP8Linear.convert_(linear, fp8_backward=fp8_backward, outlier_share=share, outlier_delayed=delayed)
    return linear


def _step(linear, rows, seed):
    """One forward and backward on a stand-in card tensor and on a plain copy; both outputs and both gradient pairs."""
    contraction = linear.weight.shape[1]
    x = torch.randn(rows, contraction, generator=torch.Generator().manual_seed(seed)).bfloat16()
    upstream = torch.randn(rows, linear.weight.shape[0], generator=torch.Generator().manual_seed(seed + 1)).bfloat16()
    on_card = x.clone().as_subclass(CudaLike).requires_grad_(True)
    plain = x.clone().requires_grad_(True)
    out = linear(on_card)
    dx, dw = torch.autograd.grad(out.as_subclass(torch.Tensor), (on_card, linear.weight), upstream)
    reference = F.linear(plain, linear.weight)
    ref_dx, ref_dw = torch.autograd.grad(reference, (plain, linear.weight), upstream)
    return (out.as_subclass(torch.Tensor), dx.as_subclass(torch.Tensor), dw), (reference, ref_dx, ref_dw)


def _error(actual, expected):
    return ((actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-12)).item()


@pytest.mark.parametrize("mode", ["plain", "split", "delayed"])
@pytest.mark.parametrize("rows", ROWS)
def test_every_row_count_ends_finite_and_inside_the_fp8_error(card, monkeypatch, rows, mode):
    """The cost gate forced open, so the alignment and the padding alone decide: an unaligned count pads its GEMMs to 16
    and drops the tail, a count of 1 pads fifteen zero rows, and none of them raises or yields a NaN. The delayed split's
    second call takes its channels from the first call's measurements."""
    monkeypatch.setattr(fp8_linear, "_cost_wins", lambda *args, **kwargs: True)
    linear = _projection(64, 96, share=0.0 if mode == "plain" else SHARE, delayed=mode == "delayed")
    for call in range(2):
        got, expected = _step(linear, rows, seed=rows + call)
        # A delayed split's second call takes its channels and scales from the first call's independent data, which one
        # or two rows leave far from this call's column abs-maxes: 0.17 and 0.15 measured at 1 and 2 rows.
        bound = DELAYED_FEW_ROWS_ERROR if mode == "delayed" and call and rows <= 2 else FP8_ERROR
        for actual, reference in zip(got, expected, strict=True):
            assert actual.shape == reference.shape
            assert torch.isfinite(actual.float()).all(), (mode, rows, call)
            assert _error(actual, reference) < bound, (mode, rows, call)
    assert len(card) >= 3, "the FP8 path ran"
    # every GEMM runs at an aligned row count where it has a row dimension
    padded = -(-rows // 16) * 16
    assert (padded, 96, 64) in card


@pytest.mark.parametrize("rows", [1, 3, 17, 129])
def test_a_forward_without_gradient_pads_nothing_and_stays_finite(card, monkeypatch, rows):
    monkeypatch.setattr(fp8_linear, "_cost_wins", lambda *args, **kwargs: True)
    linear = _projection(64, 96, fp8_backward=False)
    x = torch.randn(rows, 64).bfloat16().as_subclass(CudaLike)
    with torch.no_grad():
        out = linear(x).as_subclass(torch.Tensor)
    assert out.shape == (rows, 96) and torch.isfinite(out.float()).all()


def test_a_batch_of_no_rows_takes_the_plain_linear_and_says_so(card, caplog):
    linear = _projection(64, 96)
    x = torch.zeros(0, 64, dtype=torch.bfloat16).as_subclass(CudaLike).requires_grad_(True)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        out = linear(x)
        linear(x)
    assert out.shape == (0, 96) and card == []
    assert [r.message for r in caplog.records if "holds no rows" in r.message].__len__() == 1


@pytest.mark.parametrize("contraction", [1, 4, 8, 12, 24, 72])
@pytest.mark.parametrize("share", [0.0, SHARE])
def test_a_width_the_scaled_matmul_cannot_take_declines_once_and_equals_bf16(
    card, monkeypatch, caplog, contraction, share
):
    """A contraction below the split's minimum channel count (and every width off a multiple of 16) never reaches the
    FP8 path: the call is the BF16 linear bit for bit, forward and both gradients, and one warning names the cause."""
    monkeypatch.setattr(fp8_linear, "_cost_wins", lambda *args, **kwargs: True)
    linear = _projection(contraction, 32, share=share)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        for call in range(3):
            got, expected = _step(linear, 33, seed=call)
            for actual, reference in zip(got, expected, strict=True):
                torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    assert card == []
    lines = [r for r in caplog.records if "multiple of 16" in r.message]
    assert len(lines) == 1 and lines[0].levelno == logging.WARNING


@pytest.mark.parametrize("contraction", [16, 32, 48])
def test_the_narrowest_widths_that_split_keep_one_channel_for_fp8_and_stay_finite(card, monkeypatch, contraction):
    monkeypatch.setattr(fp8_linear, "_cost_wins", lambda *args, **kwargs: True)
    assert fp8_linear.outlier_channels(contraction, SHARE) < contraction
    linear = _projection(contraction, 16, share=SHARE, delayed=True)
    for call in range(3):
        got, expected = _step(linear, 20, seed=call)
        for actual, reference in zip(got, expected, strict=True):
            assert torch.isfinite(actual.float()).all()
            assert _error(actual, reference) < 0.15


@pytest.mark.parametrize("rows", [1, 3, 7, 16, 100, 127])
@pytest.mark.parametrize("share", [0.0, SHARE])
def test_rows_below_the_cost_gate_run_bf16_exactly_and_log_the_verdict_once(card, caplog, rows, share):
    """The real cost model, at Qwen3-4B's narrowest projection: too few rows to pay the casts, so the call is the BF16
    linear bit for bit with or without the split, and the verdict is one info line however many calls follow."""
    contraction, cols = QWEN3_K_PROJECTION
    assert not fp8_linear._cost_wins(rows, contraction, cols, True, outlier_share=share)
    linear = _projection(contraction, cols, share=share)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        for call in range(3):
            got, expected = _step(linear, rows, seed=call)
            for actual, reference in zip(got, expected, strict=True):
                torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    assert card == []
    lines = [r for r in caplog.records if "cost model" in r.message]
    assert len(lines) == 1 and lines[0].levelno == logging.INFO


@pytest.mark.parametrize("rows", [129, 1023, 2049, 4097])
def test_rows_the_real_cost_model_arms_run_fp8_and_stay_inside_the_fp8_error(card, rows):
    contraction, cols = QWEN3_K_PROJECTION
    armed = fp8_linear.eligible(rows, contraction, cols, torch.empty(1, dtype=torch.bfloat16), pad_rows=True)
    linear = _projection(contraction, cols)
    got, expected = _step(linear, rows, seed=rows)
    for actual, reference in zip(got, expected, strict=True):
        assert torch.isfinite(actual.float()).all()
        assert _error(actual, reference) < FP8_ERROR
    assert bool(card) is armed


@pytest.mark.parametrize("where", ["forward", "backward"])
def test_a_cublas_refusal_falls_back_with_one_warning_however_many_calls(card, monkeypatch, caplog, where):
    monkeypatch.setattr(fp8_linear, "_cost_wins", lambda *args, **kwargs: True)

    def refuse(a, b, *args, **kwargs):
        # The forward multiplies (rows, 64) by (64, 96); either backward GEMM has another shape.
        is_forward = a.shape[1] == 64 and b.shape[1] == 96
        if where == "forward" or not is_forward:
            raise RuntimeError("CUBLAS_STATUS_NOT_SUPPORTED when calling cublasLtMatmul")
        return _scaled_mm(a, b, *args, **kwargs)

    monkeypatch.setattr(torch, "_scaled_mm", refuse)
    linear = _projection(64, 96)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        for call in range(4):
            got, expected = _step(linear, 33, seed=call)
            for actual, reference in zip(got, expected, strict=True):
                assert torch.isfinite(actual.float()).all()
                assert _error(actual, reference) < FP8_ERROR
    lines = [r for r in caplog.records if "cuBLAS rejected" in r.message]
    assert len(lines) == 1 and lines[0].levelno == logging.WARNING


def test_a_decline_does_not_poison_the_next_armed_call_of_the_same_module(card, monkeypatch):
    """Armed, declined and armed row counts in turn on one module, split and delayed."""
    monkeypatch.setattr(fp8_linear, "_cost_wins", lambda rows, *args, **kwargs: rows >= 16)
    linear = _projection(64, 96, share=SHARE, delayed=True)
    for step, rows in enumerate([1024, 3, 129, 1, 17, 2049, 7, 128]):
        got, expected = _step(linear, rows, seed=step)
        for actual, reference in zip(got, expected, strict=True):
            assert torch.isfinite(actual.float()).all(), rows
            assert _error(actual, reference) < FP8_ERROR, rows


def _emitted_operand(rows, contraction):
    """What a producer kernel hands a consumer: the E4M3 rows, their transpose, the dequantization scale, the gradient edge."""
    row8 = (torch.randn(rows, contraction, generator=torch.Generator().manual_seed(rows)) * 2).to(torch.float8_e4m3fn)
    return fp8_linear.FP8Operand(
        row8.as_subclass(CudaLike),
        row8.t().contiguous().as_subclass(CudaLike),
        torch.tensor(0.02),
        torch.zeros(rows, contraction, dtype=torch.bfloat16),
    )


@pytest.mark.parametrize("rows", [1, 3, 17, 127, 129])
def test_an_emitted_operand_at_an_unaligned_count_dequantizes_and_says_so_once(card, monkeypatch, caplog, rows):
    """An emitted operand is held at the rows it has, so the alignment stays a requirement of its FP8 backward: the
    consumer multiplies the dequantized operand in BF16 and logs the cause once."""
    monkeypatch.setattr(fp8_linear, "_cost_wins", lambda *args, **kwargs: True)
    linear = _projection(64, 96)
    operand = _emitted_operand(rows, 64)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        for _ in range(3):
            out = linear(operand)
    expected = F.linear(
        (operand.row.as_subclass(torch.Tensor).float() * operand.deq).to(torch.bfloat16), linear.weight
    )
    torch.testing.assert_close(out.as_subclass(torch.Tensor), expected, rtol=0, atol=0)
    assert card == []
    lines = [r for r in caplog.records if "emitted operand" in r.message]
    assert len(lines) == 1 and "multiple of 16" in lines[0].message and lines[0].levelno == logging.WARNING


@pytest.mark.parametrize("rows", [1, 3, 17, 127, 129])
def test_the_tied_head_weight_gradient_at_an_unaligned_count_is_bf16_and_says_so_once(card, monkeypatch, caplog, rows):
    monkeypatch.setattr(fp8_linear, "_weight_grad_cost_wins", lambda *args: True)
    torch.manual_seed(1)
    head = torch.nn.Linear(64, 96, bias=False).to(torch.bfloat16)
    fp8_linear.FP8WeightGradLinear.convert_(head, fp8_backward=True)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        for call in range(3):
            x = torch.randn(rows, 64, generator=torch.Generator().manual_seed(call)).bfloat16()
            on_card = x.clone().as_subclass(CudaLike).requires_grad_(True)
            out = head(on_card).as_subclass(torch.Tensor)
            (dx, dw) = torch.autograd.grad(out, (on_card, head.weight), torch.ones_like(out))
            reference = F.linear(x.clone().requires_grad_(True), head.weight)
            torch.testing.assert_close(out, reference, rtol=0, atol=0)
            assert torch.isfinite(dw.float()).all() and torch.isfinite(dx.float()).all()
    assert card == []
    lines = [r for r in caplog.records if "tied head" in r.message]
    assert len(lines) == 1 and lines[0].levelno == logging.WARNING


def test_the_tied_head_weight_gradient_at_an_aligned_count_runs_fp8(card, monkeypatch):
    monkeypatch.setattr(fp8_linear, "_weight_grad_cost_wins", lambda *args: True)
    torch.manual_seed(1)
    head = torch.nn.Linear(64, 96, bias=False).to(torch.bfloat16)
    fp8_linear.FP8WeightGradLinear.convert_(head, fp8_backward=True)
    x = torch.randn(32, 64).bfloat16().as_subclass(CudaLike).requires_grad_(True)
    out = head(x).as_subclass(torch.Tensor)
    torch.autograd.grad(out, (x, head.weight), torch.ones_like(out))
    assert len(card) == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
