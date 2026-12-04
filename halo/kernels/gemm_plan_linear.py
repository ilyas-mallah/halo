"""Apply a shipped GEMM plan to a dense projection: one lookup per product, and the stock path whenever the table
has nothing for that shape, the library refuses it, or the plan fails at run time."""

from __future__ import annotations

import logging
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.kernels import cublaslt_gemm
from halo.kernels.gemm_plans import PlanEntry, PlanTable, plan_key

logger = logging.getLogger(__name__)

_table: PlanTable | None = None
_workspace: torch.Tensor | None = None
_dead: set[str] = set()


def configure(table: PlanTable | None) -> None:
    """Pin the table this process routes from, drop any entry a previous table had failed on, and take the plan
    workspace now: the first planned call then allocates nothing, which a graph capture needs."""
    global _table
    _table = table
    _dead.clear()
    if table is not None and torch.cuda.is_available():
        _plan_workspace()


def configured_table() -> PlanTable | None:
    """The table in force, for the log line at install time."""
    return _table


def _plan_workspace() -> torch.Tensor | None:
    """One persistent workspace tensor, sized by the table's fingerprint: a fixed pointer is what a graph capture
    and a repeated plan both need, and the row has gigabytes of headroom for it."""
    global _workspace
    table = _table
    if table is None or table.fingerprint is None:
        return None
    wanted = table.fingerprint.workspace_bytes
    if wanted <= 0:
        return None
    if _workspace is None or _workspace.numel() < wanted or _workspace.device != torch.device("cuda"):
        _workspace = torch.empty(wanted, dtype=torch.uint8, device="cuda")
    return _workspace


def _entry(key: str, dtype: str) -> PlanEntry | None:
    """The plan for this shape, unless it was refused here or the library is gone."""
    table = _table
    if table is None or key in _dead:
        return None
    entry = table.select(key)
    if entry is None:
        return None
    if table.fingerprint is None or table.fingerprint.dtype != dtype:
        return None
    if not cublaslt_gemm.available():
        return None
    return entry


def _disabled(key: str, operation: str, exc: Exception) -> None:
    """Retire one shape for the process: a plan that fails once is not tried again this run."""
    _dead.add(key)
    logger.warning("Retiring the GEMM plan for %s (%s): %s. Falling back to torch.", key, operation, exc)


def _planned_mm(op_a: str, op_b: str, m: int, n: int, k: int, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor | None:
    """Run ``op(A) @ op(B)`` through the table's algorithm, or None so the caller keeps the stock path."""
    key = plan_key(op_a, op_b, m, n, k)
    dtype = "bfloat16" if a.dtype == torch.bfloat16 else ""
    entry = _entry(key, dtype) if dtype else None
    if entry is None:
        return None
    workspace = _plan_workspace()
    if workspace is None:
        return None
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    call = cublaslt_gemm.GemmCall(
        op_a=op_a,
        op_b=op_b,
        m=m,
        n=n,
        k=k,
        a=a.data_ptr(),
        b=b.data_ptr(),
        d=out.data_ptr(),
        stream=torch.cuda.current_stream(a.device).cuda_stream,
        dtype=dtype,
    )
    try:
        cublaslt_gemm.run(call, entry.algo, workspace=workspace.data_ptr(), workspace_bytes=workspace.numel())
    except (cublaslt_gemm.CublasLtError, RuntimeError) as exc:
        _disabled(key, f"{op_a}{op_b} {m}x{n}x{k}", exc)
        return None
    return out


def plan_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``x @ weight.T`` through the table, or torch's own GEMM in a shape's stead. Biasless only, which is what
    every Qwen3 decoder projection of this row is."""
    flat = x.reshape(-1, weight.shape[1])
    out = _planned_mm("N", "T", flat.shape[0], weight.shape[0], weight.shape[1], flat, weight)
    if out is None:
        out = flat @ weight.t()
    return out.reshape(*x.shape[:-1], weight.shape[0])


class _PlanLinearFunction(torch.autograd.Function):
    """The projection's three GEMMs, each routed on its own shape so a table that knows only some of them still
    keeps the rest on the stock path."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(-1, weight.shape[1])
        ctx.save_for_backward(flat, weight)
        ctx.input_shape = x.shape
        out = _planned_mm("N", "T", flat.shape[0], weight.shape[0], weight.shape[1], flat, weight)
        if out is None:
            out = flat @ weight.t()
        return out.reshape(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        flat, weight = ctx.saved_tensors
        grad = grad.reshape(-1, weight.shape[0])
        grad_input = grad_weight = None
        if ctx.needs_input_grad[0]:
            grad_input = _planned_mm("N", "N", grad.shape[0], weight.shape[1], weight.shape[0], grad, weight)
            if grad_input is None:
                grad_input = grad @ weight
            grad_input = grad_input.reshape(ctx.input_shape)
        if ctx.needs_input_grad[1]:
            grad_weight = _planned_mm("T", "N", weight.shape[0], weight.shape[1], grad.shape[0], grad, flat)
            if grad_weight is None:
                grad_weight = grad.t() @ flat
        return grad_input, grad_weight


class PlanLinear(nn.Linear):
    """An ``nn.Linear`` that asks the table first. :meth:`convert_` is the only way to make one, so an instance
    never holds a halfway state, and a table with nothing for its shape leaves it exactly as it was."""

    plan_table: PlanTable | None = None

    @classmethod
    def convert_(cls, linear: nn.Linear, table: PlanTable | None) -> PlanLinear:
        """Reclass one projection in place: the parameter objects, their storage and every other attribute are the
        ones the model already has."""
        if type(linear) is not nn.Linear:
            raise TypeError(f"PlanLinear.convert_ takes a plain nn.Linear, not {type(linear).__name__}")
        if linear.bias is not None:
            raise TypeError("GEMM plans cover biasless projections only, and Qwen3's decoder has none")
        linear.__class__ = cls
        converted = cast(PlanLinear, linear)
        converted.plan_table = table if table is not None and table.usable else None
        return converted

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.plan_table is None or not self.plan_table.usable:
            return F.linear(x, self.weight, self.bias)
        return _PlanLinearFunction.apply(x, self.weight)
