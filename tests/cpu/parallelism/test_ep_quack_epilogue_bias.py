#!/usr/bin/env python
"""The fused gate and up epilogue refuses the per expert bias when a call has exactly as many rows as local experts
(quack 0.6.4 reads an ``[E, N]`` operand shaped ``(rows, N)`` as a tile, and a varlen launch has no tile loads). The
launch is replaced by a torch stand in that runs quack's own operand kind rule (``_infer_kind`` of quack 0.6.4
``epilogue/frontend.py``, copied below) and raises as the library does, so the layer's guard, the staged warm-up and the
layer's own warm-up path are checked without quack or a GPU."""

import logging

import pytest
import torch

from halo.distributed.expert_parallel.families import gpt_oss as gpt_oss_layer
from halo.kernels import quack_expert as qe
from halo.kernels.fused_glu import GluCombine
from tests.common.grouped_gemm_layers import gemm_layer

GLU = GluCombine.gptoss(1.702, 7.0)
EXPERTS, HIDDEN, WIDTH = 4, 16, 24


def infer_kind(name, value, m, n, varlen_m=False):
    """quack 0.6.4 ``epilogue/frontend.py`` ``_infer_kind``, copied (a python number branch dropped)."""
    if value.ndim == 0 or value.numel() == 1:
        return "scalar"
    if value.ndim in (2, 3) and tuple(value.shape[-2:]) == (m, n):
        return "tile"
    inner = value.shape[-1]
    if value.ndim <= 2 and inner in (m, n):
        if value.ndim == 1:
            if not (varlen_m and inner == m):
                raise ValueError(
                    f"operand '{name}': rank-1 vectors are varlen colvecs (total_m,); dense calls pass (l, dim)"
                )
            return "col"
        if m == n:
            raise ValueError(f"operand '{name}': m == n makes row/col inference ambiguous; pin it via RowVecLoad")
        return "row" if inner == n else "col"
    raise ValueError(f"cannot infer epilogue operand kind for '{name}' with shape {tuple(value.shape)}")


class FakeFrontend:
    """Torch launches; ``mod`` stands for ``swiglu_oai_limit_bias_mod``, with quack's inference ahead of the launch."""

    def __init__(self):
        self.epilogue_rows: list[int] = []
        self.plain_rows: list[int] = []

    def mod(self, x, w, _c, *, out, cu_seqlens_m, tuned=False, bias):
        rows, width = x.shape[0], w.shape[-1]
        kind = infer_kind(
            "bias", bias, rows, width, varlen_m=True
        )  # `m` is the call's total rows, `n` the output width
        if kind == "tile":  # frontend.py `gemm`: the check after the inference
            raise ValueError("operand 'bias': TileLoad does not support varlen_m yet")
        self.epilogue_rows.append(rows)
        h = self.varlen_m(x, w, cu_seqlens_m, bias=bias, record=False)
        out["D"].copy_(h)
        out["postact"].copy_(GLU._eager(h[:, 0::2], h[:, 1::2]))

    def varlen_m(self, a, b, cu, *, bias=None, tuned=False, record=True):
        if record and bias is not None:
            self.plain_rows.append(a.shape[0])
        out = torch.zeros(a.shape[0], b.shape[-1], dtype=a.dtype)
        for e in range(b.shape[0]):
            lo, hi = int(cu[e]), int(cu[e + 1])
            acc = a[lo:hi].float() @ b[e].float()
            out[lo:hi] = (acc if bias is None else acc + bias[e].float()).to(a.dtype)
        return out

    def varlen_k(self, a_t, b, cu, *, tuned=False):
        out = torch.zeros(cu.numel() - 1, a_t.shape[0], b.shape[-1], dtype=a_t.dtype)
        for e in range(cu.numel() - 1):
            lo, hi = int(cu[e]), int(cu[e + 1])
            out[e] = (a_t[:, lo:hi].float() @ b[lo:hi].float()).to(a_t.dtype)
        return out


@pytest.fixture
def frontend(monkeypatch):
    fake = FakeFrontend()
    monkeypatch.setattr(qe, "QUACK_IMPORT_ERROR", None)
    monkeypatch.setattr(qe, "swiglu_oai_limit_bias_mod", fake.mod)
    monkeypatch.setattr(qe, "varlen_m_gemm", fake.varlen_m)
    monkeypatch.setattr(qe, "varlen_k_gemm", fake.varlen_k)
    monkeypatch.setattr(gpt_oss_layer, "_logged_quack_outcomes", set())
    return fake


def _run(sizes, recompute):
    rows = sum(sizes)
    offs = torch.cumsum(torch.tensor(sizes), 0).to(torch.int32)
    eids = torch.repeat_interleave(torch.arange(EXPERTS), torch.tensor(sizes))
    torch.manual_seed(0)
    leaves = [
        (torch.randn(shape) * 0.1).to(torch.bfloat16).requires_grad_(True)
        for shape in (
            (rows, HIDDEN),
            (EXPERTS, HIDDEN, WIDTH),
            (EXPERTS, HIDDEN, WIDTH),
            (EXPERTS, WIDTH, HIDDEN),
            (EXPERTS, WIDTH),
            (EXPERTS, WIDTH),
        )
    ]
    x, gate, up, down, gate_bias, up_bias = leaves
    out = qe.quack_expert_ffn(x, gate, up, down, gate_bias, up_bias, offs, eids, GLU, recompute=recompute)
    grads = torch.autograd.grad(out.float().square().sum(), leaves)
    return out.detach(), grads


def test_the_stand_in_refuses_the_bias_of_a_call_with_as_many_rows_as_experts_and_the_layer_does_not_send_it(frontend):
    """The failure of Modal run 20261205-085257-gptoss-lab-pair-2: the warm-up's one row a group is E rows."""
    x, w = (
        torch.zeros(EXPERTS, HIDDEN, dtype=torch.bfloat16),
        torch.zeros(EXPERTS, HIDDEN, 2 * WIDTH, dtype=torch.bfloat16),
    )
    cu, bias = torch.arange(EXPERTS + 1, dtype=torch.int32), torch.zeros(EXPERTS, 2 * WIDTH, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="TileLoad does not support varlen_m"):
        frontend.mod(x, w, None, out={}, cu_seqlens_m=cu, bias=bias)
    h, y = qe.gate_up_epilogue(x, w, cu, bias)
    assert h.shape == (EXPERTS, 2 * WIDTH) and y.shape == (EXPERTS, WIDTH) and frontend.epilogue_rows == []


def test_the_stand_in_refuses_a_call_with_as_many_rows_as_the_interleaved_width(frontend):
    rows = 2 * WIDTH
    x, w = torch.zeros(rows, HIDDEN, dtype=torch.bfloat16), torch.zeros(EXPERTS, HIDDEN, rows, dtype=torch.bfloat16)
    cu = torch.arange(EXPERTS + 1, dtype=torch.int32) * (rows // EXPERTS)
    bias = torch.zeros(EXPERTS, rows, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="m == n makes row/col inference ambiguous"):
        frontend.mod(x, w, None, out={}, cu_seqlens_m=cu, bias=bias)


@pytest.mark.parametrize("recompute", (False, True))
def test_a_call_whose_rows_equal_the_experts_or_the_interleaved_width_takes_the_plain_gemm(frontend, recompute):
    """Rows E: quack reads the bias as a tile. Rows 2M: it cannot tell row from column. One more row, the epilogue."""
    for sizes in ([1] * EXPERTS, [2 * WIDTH // EXPERTS] * EXPERTS):
        frontend.epilogue_rows.clear(), frontend.plain_rows.clear()
        out, grads = _run(sizes, recompute)
        assert frontend.epilogue_rows == [] and frontend.plain_rows == [sum(sizes)]
        assert out.shape == (sum(sizes), HIDDEN) and all(torch.isfinite(g.float()).all() for g in grads)
    frontend.plain_rows.clear()
    _run([1] * (EXPERTS - 1) + [2], recompute)
    assert frontend.epilogue_rows == [EXPERTS + 1] and frontend.plain_rows == []


@pytest.mark.parametrize("recompute", (False, True))
def test_the_warm_up_passes_with_the_one_row_a_group_size_set(frontend, recompute):
    qe.warm_quack_expert(torch.device("cpu"), torch.bfloat16, HIDDEN, WIDTH, EXPERTS, GLU, recompute=recompute)
    assert EXPERTS not in frontend.epilogue_rows and EXPERTS in frontend.plain_rows
    assert 129 * EXPERTS in frontend.epilogue_rows


@pytest.mark.parametrize("recompute", ("0", "1"))
def test_the_layers_own_warm_up_path_keeps_quack_active_with_one_row_per_local_expert(
    monkeypatch, caplog, frontend, recompute
):
    """The layer's ``_warm_expert_kernels`` runs the real ``_try_quack_warm`` and ``_warm_expert_gemm`` (rows == E): the
    stand in's `_infer_kind` would refuse the colliding call, so a quack that stays active shows the guard works."""
    monkeypatch.setenv("HALO_EP_QUACK_GEMM", "hybrid")
    monkeypatch.setenv("HALO_EP_QUACK_RECOMPUTE", recompute)
    layer = gemm_layer("gpt_oss", "ep1", "defaults")
    with caplog.at_level(logging.WARNING):
        layer._warm_expert_kernels(torch.device("cpu"), torch.bfloat16, layer.hidden_dim, layer.top_k)
    assert layer._quack_active, [r.message for r in caplog.records]
    assert not any("FELL BACK" in r.message for r in caplog.records)
    assert layer.experts_per_rank not in frontend.epilogue_rows and layer.experts_per_rank in frontend.plain_rows


def test_a_kernel_failure_in_the_warm_up_names_the_exception_in_the_fallback_line(monkeypatch, caplog, frontend):
    """The loud line ends with the real exception text of the rank that failed, not a pointer to a log."""

    def broken(*args, **kwargs):
        raise RuntimeError("epilogue kernel could not be compiled: reason 4711")

    monkeypatch.setattr(qe, "swiglu_oai_limit_bias_mod", broken)
    monkeypatch.setenv("HALO_EP_QUACK_GEMM", "hybrid")
    layer = gemm_layer("gpt_oss", "ep1", "defaults")
    with caplog.at_level(logging.WARNING):
        layer._warm_expert_kernels(torch.device("cpu"), torch.bfloat16, layer.hidden_dim, layer.top_k)
    assert not layer._quack_active
    errors = [r.message for r in caplog.records if r.levelno == logging.ERROR and "FELL BACK" in r.message]
    assert errors and all("RuntimeError: epilogue kernel could not be compiled: reason 4711" in m for m in errors)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
