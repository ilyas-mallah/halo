"""Run the FP8 scaled matmuls of ``fp8_linear`` through a shipped cuBLASLt algorithm table. A shape the table does not
name, a card or library it was not measured on, a failed launch and the kill switch all leave the matmul to
``torch._scaled_mm``, which asks the library's own heuristic."""

from __future__ import annotations

import logging

import torch

from halo.kernels import cublaslt_gemm
from halo.kernels.gemm_plans import (
    DEFAULT_FP8_TABLE,
    FP8_DTYPE,
    FP8_ENABLE_ENV,
    FP8_NUMERIC_TOLERANCE,
    PlanTable,
    fp8_inventory,
    load_plan_table,
    plan_key,
)

logger = logging.getLogger(__name__)

_table: PlanTable | None = None
_workspace: torch.Tensor | None = None
# One launch per ``(m, n, k)`` seen so far, or None for a shape that stays on torch: no entry, or a failed launch.
_routes: dict[tuple[int, int, int], cublaslt_gemm.Prepared | None] = {}


def configure(table: PlanTable | None) -> None:
    """Pin the table this process routes from, forget every shape routed before, and take the workspace now: the first
    planned call then allocates nothing but its output, which a graph capture needs."""
    global _table, _workspace
    _table = table if table is not None and table.usable else None
    _routes.clear()
    _workspace = None
    if _table is not None and _table.fingerprint is not None and torch.cuda.is_available():
        _workspace = torch.empty(_table.fingerprint.workspace_bytes, dtype=torch.uint8, device="cuda")


def install_fp8_gemm_plans(table: PlanTable | None = None) -> PlanTable:
    """Read the shipped FP8 table (or take ``table``), route from it when this process may, and log the verdict."""
    resolved = (
        load_plan_table(
            DEFAULT_FP8_TABLE,
            calls=fp8_inventory(),
            tolerance=FP8_NUMERIC_TOLERANCE,
            switch=FP8_ENABLE_ENV,
            bound_to_env=False,
            default_on=False,
        )
        if table is None
        else table
    )
    configure(resolved)
    logger.info("FP8 %s", resolved.summary())
    return resolved


def _resolve(table: PlanTable, shape: tuple[int, int, int]) -> cublaslt_gemm.Prepared | None:
    """The launch for a shape's first call, or None with the reason logged once: the shape then stays on torch."""
    m, n, k = shape
    key = plan_key("N", "T", m, n, k)
    entry = table.entries.get(key)
    if entry is None:
        logger.info("FP8 GEMM plans: no entry for %s, so torch picks its algorithm.", key)
        return None
    call = cublaslt_gemm.GemmCall(
        "N", "T", m, n, k, 0, 0, 0, 0, dtype=FP8_DTYPE, out_dtype="bfloat16", scale_a=1, scale_b=1
    )
    try:
        return cublaslt_gemm.prepare(call, entry.algo)
    except RuntimeError as exc:
        logger.warning("Retiring the FP8 GEMM plan for %s: %s. Falling back to torch.", key, exc)
        return None


def planned_scaled_mm(
    a: torch.Tensor, b: torch.Tensor, scale_a: torch.Tensor, scale_b: torch.Tensor
) -> torch.Tensor | None:
    """``a @ b`` in bf16 from E4M3 operands with fp32 tensor scales, fast accumulated, through the table's algorithm
    for ``(m, n, k)``, or None so the caller keeps ``torch._scaled_mm``. ``a`` is a contiguous ``[m, k]`` tensor and
    ``b`` the transposed view of a contiguous ``[n, k]`` one, the only order cuBLASLt takes for FP8."""
    table, workspace = _table, _workspace
    if table is None or workspace is None:
        return None
    m, k = a.shape
    n = b.shape[1]
    shape = (m, n, k)
    if shape not in _routes:
        _routes[shape] = _resolve(table, shape)
    route = _routes[shape]
    if route is None:
        return None
    if not (
        a.dtype is torch.float8_e4m3fn
        and b.dtype is torch.float8_e4m3fn
        and a.stride() == (k, 1)
        and b.stride() == (1, k)
        and scale_a.dtype is torch.float32
        and scale_b.dtype is torch.float32
        and scale_a.numel() == scale_b.numel() == 1
    ):
        return None
    out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
    try:
        route.launch(
            a.data_ptr(),
            b.data_ptr(),
            out.data_ptr(),
            torch.cuda.current_stream(a.device).cuda_stream,
            workspace.data_ptr(),
            workspace.numel(),
            scale_a.data_ptr(),
            scale_b.data_ptr(),
        )
    except (cublaslt_gemm.CublasLtError, RuntimeError) as exc:
        _routes[shape] = None
        logger.warning(
            "Retiring the FP8 GEMM plan for %s: %s. Falling back to torch.", plan_key("N", "T", m, n, k), exc
        )
        return None
    return out
