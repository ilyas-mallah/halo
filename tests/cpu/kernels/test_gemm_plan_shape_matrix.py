"""The tuned GEMM plan table at every row count the hidden points may take: a product the table names runs its plan
and agrees with torch, any other row count takes torch's GEMM, and a plan the library refuses retires and falls back."""

import ctypes
import types

import pytest
import torch
import torch.nn.functional as F

from halo.kernels import cublaslt_gemm, gemm_plan_linear, gemm_plans
from halo.kernels.gemm_plan_linear import PlanLinear, configure
from tests.cpu.kernels.test_gemm_plan_linear import _fingerprint

# Tokens per step at sequence 1, 3, 100, 1000, 3000 and 5000 at batch 1 and 3, 2049 at batch 1, and 1024 at batch 3.
ROWS = [1, 3, 9, 100, 300, 1000, 3000, 3072, 5000, 9000, 15000, 2049]
NAMED_ROWS = (16, 3072)
HIDDEN, WIDTH = 64, 96


def _plane(pointer, rows, cols):
    buffer = (ctypes.c_uint16 * (rows * cols)).from_address(pointer)
    return torch.frombuffer(buffer, dtype=torch.bfloat16).reshape(rows, cols)


class _Library:
    """cuBLASLt on the CPU: the product of the pointers a call names, written to its output pointer."""

    def __init__(self, monkeypatch, *, refuse=False):
        self.calls = []
        self.refuse = refuse
        monkeypatch.setattr(cublaslt_gemm, "available", lambda: True)
        monkeypatch.setattr(cublaslt_gemm, "run", self.run)
        monkeypatch.setattr(gemm_plan_linear, "_plan_workspace", lambda: torch.empty(16, dtype=torch.uint8))
        monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: types.SimpleNamespace(cuda_stream=0))

    def run(self, call, algo, workspace=0, workspace_bytes=0):
        if self.refuse:
            raise cublaslt_gemm.CublasLtError("CUBLAS_STATUS_NOT_SUPPORTED")
        self.calls.append((call.op_a, call.op_b, call.m, call.n, call.k))
        a_shape = (call.m, call.k) if call.op_a == "N" else (call.k, call.m)
        b_shape = (call.k, call.n) if call.op_b == "N" else (call.n, call.k)
        a, b = _plane(call.a, *a_shape).float(), _plane(call.b, *b_shape).float()
        a, b = (a if call.op_a == "N" else a.t()), (b if call.op_b == "N" else b.t())
        _plane(call.d, call.m, call.n).copy_((a @ b).to(torch.bfloat16))


def _table(rows_named):
    entries = {}
    for rows in rows_named:
        for op_a, op_b, m, n, k in (
            ("N", "T", rows, WIDTH, HIDDEN),
            ("N", "N", rows, HIDDEN, WIDTH),
            ("T", "N", WIDTH, HIDDEN, rows),
        ):
            key = gemm_plans.plan_key(op_a, op_b, m, n, k)
            entries[key] = gemm_plans.PlanEntry(
                key=key, algo=tuple(range(1, 9)), us=10.0, stock_us=12.0, max_rel_err=1e-4, calls_per_step=1
            )
    return gemm_plans.PlanTable(entries=entries, fingerprint=_fingerprint(), usable=True, reason="")


@pytest.fixture
def planned():
    yield
    configure(None)


def _run(rows, *, batched=False):
    torch.manual_seed(1)
    linear = torch.nn.Linear(HIDDEN, WIDTH, bias=False).to(torch.bfloat16)
    plain = torch.nn.Linear(HIDDEN, WIDTH, bias=False).to(torch.bfloat16)
    plain.load_state_dict(linear.state_dict())
    configure(_table(NAMED_ROWS))
    PlanLinear.convert_(linear, _table(NAMED_ROWS))
    shape = (1, rows, HIDDEN) if batched else (rows, HIDDEN)
    x = torch.randn(shape, dtype=torch.bfloat16, requires_grad=True)
    reference_x = x.detach().clone().requires_grad_(True)
    out, reference = linear(x), plain(reference_x)
    upstream = torch.randn(reference.shape, dtype=torch.bfloat16)
    grads = torch.autograd.grad(out, (x, linear.weight), upstream)
    reference_grads = torch.autograd.grad(reference, (reference_x, plain.weight), upstream)
    return out, reference, grads, reference_grads


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("rows", sorted({*ROWS, *NAMED_ROWS}))
def test_a_named_row_count_runs_its_plan_and_every_other_takes_torch(monkeypatch, planned, rows, batched):
    library = _Library(monkeypatch)
    out, reference, grads, reference_grads = _run(rows, batched=batched)
    assert len(library.calls) == (3 if rows in NAMED_ROWS else 0)
    for actual, expected in ((out, reference), *zip(grads, reference_grads, strict=True)):
        assert actual.shape == expected.shape and torch.isfinite(actual.float()).all()
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("rows", [16, 3072, 100])
def test_a_plan_the_library_refuses_retires_and_the_step_runs_on_torch(monkeypatch, planned, rows):
    library = _Library(monkeypatch, refuse=True)
    out, reference, grads, reference_grads = _run(rows)
    assert library.calls == []
    torch.testing.assert_close(out, reference, rtol=0, atol=0)
    for actual, expected in zip(grads, reference_grads, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    if rows in NAMED_ROWS:
        assert gemm_plan_linear._dead, "the refused shapes retire for the process"


def test_a_projection_that_sees_named_and_unnamed_row_counts_in_turn_stays_finite(monkeypatch, planned):
    _Library(monkeypatch)
    linear = torch.nn.Linear(HIDDEN, WIDTH, bias=False).to(torch.bfloat16)
    configure(_table(NAMED_ROWS))
    PlanLinear.convert_(linear, _table(NAMED_ROWS))
    for step, rows in enumerate([16, 100, 3072, 1, 5000, 16, 3, 2049, 3072]):
        x = torch.randn(rows, HIDDEN, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(step))
        x.requires_grad_(True)
        out = linear(x)
        dx, dw = torch.autograd.grad(out, (x, linear.weight), torch.ones_like(out))
        assert all(torch.isfinite(value.float()).all() for value in (out, dx, dw)), rows


@pytest.mark.xfail(
    strict=True,
    reason="_planned_mm hands cuBLASLt data_ptr() of a gradient or input it never checked is contiguous, so a "
    "named shape fed an expanded or strided tensor reads the wrong elements",
)
def test_a_gradient_that_is_not_contiguous_takes_torch_at_a_named_row_count(monkeypatch, planned):
    _Library(monkeypatch)
    linear = torch.nn.Linear(HIDDEN, WIDTH, bias=False).to(torch.bfloat16)
    configure(_table(NAMED_ROWS))
    PlanLinear.convert_(linear, _table(NAMED_ROWS))
    x = torch.randn(16, HIDDEN, dtype=torch.bfloat16, requires_grad=True)
    dx, dw = torch.autograd.grad(linear(x).sum(), (x, linear.weight))
    reference_x = x.detach().clone().requires_grad_(True)
    reference_dx, reference_dw = torch.autograd.grad(
        F.linear(reference_x, linear.weight).sum(), (reference_x, linear.weight)
    )
    torch.testing.assert_close(dx, reference_dx, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(dw, reference_dw, rtol=2e-2, atol=2e-2)


def test_a_non_bf16_input_takes_torch(monkeypatch, planned):
    library = _Library(monkeypatch)
    linear = torch.nn.Linear(HIDDEN, WIDTH, bias=False)
    configure(_table(NAMED_ROWS))
    PlanLinear.convert_(linear, _table(NAMED_ROWS))
    x = torch.randn(16, HIDDEN)
    torch.testing.assert_close(linear(x), F.linear(x, linear.weight), rtol=0, atol=0)
    assert library.calls == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
