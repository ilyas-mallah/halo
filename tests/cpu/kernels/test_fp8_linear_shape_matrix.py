"""The FP8 projections at every row count the hidden points may take: a row count off a multiple of 16 declines in the
forward and the backward and runs the BF16 linear, an eligible one runs the scaled matmuls and agrees with BF16, a
cuBLAS refusal falls back, and a module that sees armed and declined row counts in turn trains on."""

import pytest
import torch
import torch.nn.functional as F

from halo.kernels.lowp import fp8_cast, fp8_linear
from tests.common.fake_cuda import CudaLike
from tests.cpu.kernels.test_fp8_linear import _scaled_mm

# Tokens per step at sequence 1, 3, 100, 1000, 3000 and 5000 at batch 1 and 3, 2049 at batch 1, and 1024 at batch 3.
ROWS = [1, 3, 9, 100, 300, 1000, 3000, 3072, 5000, 9000, 15000, 2049]
# Qwen3-4B's projections as (contraction, columns): q, k and v, o, gate and up, down.
QWEN3_4B_PROJECTIONS = [(2560, 4096), (2560, 1024), (4096, 2560), (2560, 9728), (9728, 2560)]
# What the FP8 operands are held to against BF16: the relative L2 error of per-tensor E4M3 on gaussian data.
FP8_ERROR = 0.1


@pytest.fixture
def card(monkeypatch):
    """A Hopper's answers where the dispatch asks the device, the scaled matmul a CPU can run, and casts through torch."""
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    monkeypatch.setattr(fp8_linear, "fused_casts", lambda like: True)
    monkeypatch.setattr(fp8_linear, "_workspace_fits", lambda like, needed: True)
    monkeypatch.setattr(fp8_cast, "fused_casts", lambda x: False)
    _scaled_mm.calls = []
    return _scaled_mm.calls


def _projection(contraction, cols, *, fp8_backward=True):
    torch.manual_seed(1)
    linear = torch.nn.Linear(contraction, cols, bias=False).to(torch.bfloat16)
    fp8_linear.FP8Linear.convert_(linear, fp8_backward=fp8_backward)
    return linear


def _batch(rows, contraction, seed=2):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(rows, contraction, generator=generator, dtype=torch.bfloat16)


def _grads(output, x, weight, seed=3):
    generator = torch.Generator().manual_seed(seed)
    upstream = torch.randn(output.shape, generator=generator, dtype=torch.bfloat16)
    return torch.autograd.grad(output, (x, weight), upstream)


def _relative_error(actual, expected):
    return ((actual.float() - expected.float()).norm() / expected.float().norm()).item()


@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize(("contraction", "cols"), QWEN3_4B_PROJECTIONS, ids=lambda value: str(value))
@pytest.mark.parametrize("fp8_backward", [True, False])
def test_the_gate_answers_every_shape_and_declines_an_unaligned_row_count(
    card, monkeypatch, rows, contraction, cols, fp8_backward
):
    """With the cost model saying yes, the alignment alone decides: an FP8 backward needs a row count at a multiple of
    16, and the cost model itself answers with a bool at every shape."""
    like = torch.empty(1, dtype=torch.bfloat16)
    assert isinstance(fp8_linear._cost_wins(rows, contraction, cols, fp8_backward), bool)
    monkeypatch.setattr(fp8_linear, "_cost_wins", lambda *args, **kwargs: True)
    verdict = fp8_linear.eligible(rows, contraction, cols, like, fp8_backward=fp8_backward)
    assert verdict is (not fp8_backward or rows % 16 == 0)
    monkeypatch.setattr(fp8_linear, "_cost_wins", lambda *args, **kwargs: False)
    assert not fp8_linear.eligible(rows, contraction, cols, like, fp8_backward=fp8_backward)


def test_the_gate_declines_an_empty_batch(card):
    like = torch.empty(1, dtype=torch.bfloat16)
    assert not fp8_linear.eligible(0, 2560, 9728, like)


@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("fp8_backward", [True, False])
def test_a_projection_runs_fp8_where_it_is_eligible_and_bf16_everywhere_else(card, monkeypatch, rows, fp8_backward):
    monkeypatch.setattr(fp8_linear, "_cost_wins", lambda *args, **kwargs: True)
    linear = _projection(64, 96, fp8_backward=fp8_backward)
    x = _batch(rows, 64).as_subclass(CudaLike).requires_grad_(True)
    reference_x = x.detach().as_subclass(torch.Tensor).requires_grad_(True)
    output = linear(x)
    reference = F.linear(reference_x, linear.weight)
    dx, dw = _grads(output.as_subclass(torch.Tensor), x, linear.weight)
    reference_dx, reference_dw = _grads(reference, reference_x, linear.weight)
    armed = not (fp8_backward and rows % 16)
    assert output.shape == (rows, 96)
    if armed:
        assert len(card) == (3 if fp8_backward else 1)
        for actual, expected in ((output, reference), (dx, reference_dx), (dw, reference_dw)):
            assert torch.isfinite(actual.float()).all()
            assert _relative_error(actual, expected) < FP8_ERROR
    else:
        assert card == []
        torch.testing.assert_close(output.as_subclass(torch.Tensor), reference, rtol=0, atol=0)
        torch.testing.assert_close(dx.as_subclass(torch.Tensor), reference_dx, rtol=0, atol=0)
        torch.testing.assert_close(dw, reference_dw, rtol=0, atol=0)


@pytest.mark.parametrize("rows", [16, 100, 3072])
def test_a_cublas_refusal_in_the_forward_falls_back_to_bf16(card, monkeypatch, rows):
    monkeypatch.setattr(fp8_linear, "_cost_wins", lambda *args, **kwargs: True)

    def refuse(*args, **kwargs):
        raise RuntimeError("CUBLAS_STATUS_NOT_SUPPORTED when calling cublasLtMatmul")

    monkeypatch.setattr(torch, "_scaled_mm", refuse)
    linear = _projection(64, 96)
    x = _batch(rows, 64).as_subclass(CudaLike).requires_grad_(True)
    output = linear(x)
    dx, dw = _grads(output.as_subclass(torch.Tensor), x, linear.weight)
    reference_x = x.detach().as_subclass(torch.Tensor).requires_grad_(True)
    reference = F.linear(reference_x, linear.weight)
    reference_dx, reference_dw = _grads(reference, reference_x, linear.weight)
    torch.testing.assert_close(output.as_subclass(torch.Tensor), reference, rtol=0, atol=0)
    torch.testing.assert_close(dx.as_subclass(torch.Tensor), reference_dx, rtol=0, atol=0)
    torch.testing.assert_close(dw, reference_dw, rtol=0, atol=0)


def test_a_cublas_refusal_in_the_backward_alone_gives_bf16_gradients(card, monkeypatch):
    """The forward's matmul is accepted and the two backward matmuls are refused: the gradients are the BF16 ones."""
    monkeypatch.setattr(fp8_linear, "_cost_wins", lambda *args, **kwargs: True)
    accepted = {"calls": 0}

    def refuse_after_the_forward(*args, **kwargs):
        accepted["calls"] += 1
        if accepted["calls"] > 1:
            raise RuntimeError("CUBLAS_STATUS_NOT_SUPPORTED when calling cublasLtMatmul")
        return _scaled_mm(*args, **kwargs)

    monkeypatch.setattr(torch, "_scaled_mm", refuse_after_the_forward)
    linear = _projection(64, 96)
    x = _batch(64, 64).as_subclass(CudaLike).requires_grad_(True)
    output = linear(x)
    dx, dw = _grads(output.as_subclass(torch.Tensor), x, linear.weight)
    reference_x = x.detach().as_subclass(torch.Tensor).requires_grad_(True)
    reference_dx, reference_dw = _grads(F.linear(reference_x, linear.weight), reference_x, linear.weight)
    torch.testing.assert_close(dx.as_subclass(torch.Tensor), reference_dx, rtol=0, atol=0)
    torch.testing.assert_close(dw, reference_dw, rtol=0, atol=0)


def test_a_fault_that_is_not_a_declined_shape_is_not_swallowed(card, monkeypatch):
    monkeypatch.setattr(fp8_linear, "_cost_wins", lambda *args, **kwargs: True)

    def fault(*args, **kwargs):
        raise RuntimeError("CUDA error: an illegal memory access was encountered")

    monkeypatch.setattr(torch, "_scaled_mm", fault)
    linear = _projection(64, 96)
    with pytest.raises(RuntimeError, match="illegal memory access"):
        linear(_batch(64, 64).as_subclass(CudaLike).requires_grad_(True))


def test_one_projection_that_sees_armed_and_declined_row_counts_in_turn_trains_on(card, monkeypatch):
    """The delayed scales a module carries from call to call span a row count that declines between two that arm."""
    monkeypatch.setattr(fp8_linear, "_cost_wins", lambda *args, **kwargs: True)
    linear = _projection(64, 96)
    for step, rows in enumerate([1024, 100, 3072, 1, 5000, 1024, 3, 2049, 1024]):
        x = _batch(rows, 64, seed=step).as_subclass(CudaLike).requires_grad_(True)
        output = linear(x)
        dx, dw = _grads(output.as_subclass(torch.Tensor), x, linear.weight)
        assert torch.isfinite(output.float()).all() and torch.isfinite(dx.float()).all()
        assert torch.isfinite(dw.float()).all(), rows
        reference_x = x.detach().as_subclass(torch.Tensor).requires_grad_(True)
        reference = F.linear(reference_x, linear.weight)
        assert _relative_error(output, reference) < FP8_ERROR, rows


def test_a_non_bf16_or_host_input_takes_the_plain_linear(card):
    linear = _projection(64, 96)
    host = _batch(64, 64)
    torch.testing.assert_close(linear(host), F.linear(host, linear.weight), rtol=0, atol=0)
    wide = _batch(64, 64).float().as_subclass(CudaLike)
    linear_fp32 = torch.nn.Linear(64, 96, bias=False)
    fp8_linear.FP8Linear.convert_(linear_fp32, fp8_backward=True)
    assert linear_fp32(wide).dtype == torch.float32 and card == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
