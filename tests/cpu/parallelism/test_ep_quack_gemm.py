#!/usr/bin/env python
"""``HALO_EP_QUACK_GEMM``: the gpt-oss expert FFN on quack varlen GEMMs, run with the quack launches replaced by torch
references. It pins the dispatch, the loud fallback every rank agrees on, the staged warm-up, empty groups and group
sizes off the tile, and the interleaved weight layout. The kernels themselves are checked on the device by
``bench/bench_quack_vs_grouped_mm.py``."""

import logging
from types import SimpleNamespace

import pytest
import torch

from halo.distributed.expert_parallel.families import gpt_oss as gpt_oss_layer
from halo.kernels import quack_expert as qe
from halo.kernels.fused_glu import GluCombine, interleaved_glu_backward, interleaved_glu_forward
from halo.models.moe.expert_layout import split_interleaved_gate_up
from tests.common.grouped_gemm_layers import gemm_layer, routed_receive

ENV = "HALO_EP_QUACK_GEMM"
GLU = GluCombine.gptoss(1.702, 7.0)


class FakeQuack:
    """Torch stand ins for the three launches, each recording what it was called with."""

    def __init__(self):
        self.calls: list[tuple] = []
        self.fail_epilogue = False

    def varlen_m(self, a, b, cu, *, bias=None, tuned=False):
        self.calls.append(("varlen_m", a.shape[0], bias is not None))
        out = torch.zeros(a.shape[0], b.shape[-1], dtype=a.dtype)
        for e in range(b.shape[0]):
            lo, hi = int(cu[e]), int(cu[e + 1])
            acc = a[lo:hi].float() @ b[e].float()
            out[lo:hi] = (acc if bias is None else acc + bias[e].float()).to(a.dtype)
        return out

    def varlen_k(self, a_t, b, cu, *, tuned=False):
        self.calls.append(("varlen_k", b.shape[0]))
        out = torch.zeros(cu.numel() - 1, a_t.shape[0], b.shape[-1], dtype=a_t.dtype)
        for e in range(cu.numel() - 1):
            lo, hi = int(cu[e]), int(cu[e + 1])
            out[e] = (a_t[:, lo:hi].float() @ b[lo:hi].float()).to(a_t.dtype)
        return out

    def epilogue(self, x, w_int, cu, bias_int, *, tuned=False):
        self.calls.append(("epilogue", x.shape[0]))
        if self.fail_epilogue:
            raise RuntimeError("the epilogue kernel failed to compile")
        h = self.varlen_m(x, w_int, cu, bias=bias_int)
        self.calls.pop()
        return h, GLU._eager(h[:, 0::2], h[:, 1::2])

    def count(self, kind: str) -> int:
        return sum(call[0] == kind for call in self.calls)


@pytest.fixture
def quack(monkeypatch):
    """quack importable and replaced by torch; the logged outcomes start empty."""
    fake = FakeQuack()
    monkeypatch.setattr(qe, "QUACK_IMPORT_ERROR", None)
    monkeypatch.setattr(qe, "varlen_m_gemm", fake.varlen_m)
    monkeypatch.setattr(qe, "varlen_k_gemm", fake.varlen_k)
    monkeypatch.setattr(qe, "gate_up_epilogue", fake.epilogue)
    monkeypatch.setattr(gpt_oss_layer, "_logged_quack_outcomes", set())
    return fake


def _layer(monkeypatch, mode: str, layout: str = "ep1", variant: str = "defaults"):
    monkeypatch.setenv(ENV, mode)
    layer = gemm_layer("gpt_oss", layout, variant)
    return layer


def _warm(layer):
    layer._warm_expert_kernels(torch.device("cpu"), torch.bfloat16, layer.hidden_dim, layer.top_k)


def _step(layer, rows_per_expert: int):
    tokens, experts, weights, counts = routed_receive(layer, rows_per_expert)
    tokens.retain_grad()
    out = layer._compute_experts(tokens, experts, weights, torch.bfloat16, recv_counts=counts)
    out.float().square().sum().backward()
    grads = {name: param.grad for name, param in layer.named_parameters() if param.grad is not None}
    return {"out": out.detach(), "tokens": tokens.grad, "weights": weights.grad, **grads}


def _rel_fro(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def test_the_mode_reads_auto_by_default_and_off_hybrid_or_auto_when_set_and_a_misspelling_raises(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    assert qe.quack_gemm_mode() == "auto"
    for mode in ("off", "hybrid", "auto", "HYBRID"):
        monkeypatch.setenv(ENV, mode)
        assert qe.quack_gemm_mode() == mode.lower()
    monkeypatch.setenv(ENV, "on")
    with pytest.raises(ValueError, match="HALO_EP_QUACK_GEMM"):
        qe.quack_gemm_mode()


def test_off_never_touches_quack(monkeypatch, quack):
    layer = _layer(monkeypatch, "off")
    _warm(layer)
    _step(layer, 8)
    assert not layer._quack_active and quack.calls == []


@pytest.mark.parametrize("layout", ("ep1", "ep2"))
def test_hybrid_trains_as_the_default_path_to_bf16_rounding(monkeypatch, quack, layout):
    """Output, token gradient, gate gradient and every weight and bias gradient, each within bf16 noise of the head."""
    default = _layer(monkeypatch, "off", layout)
    hybrid = _layer(monkeypatch, "hybrid", layout)
    _warm(hybrid)
    assert hybrid._quack_active
    quack.calls.clear()
    expected, got = _step(default, 24), _step(hybrid, 24)
    assert quack.count("epilogue") == 1 and quack.count("varlen_k") == 2 and quack.count("varlen_m") == 3
    assert expected.keys() == got.keys() and any(name.endswith("gmm_bias") for name in got)
    for name, value in expected.items():
        assert _rel_fro(got[name], value) < 0.03, name


def test_the_folded_down_bias_stays_with_the_unpermute(monkeypatch, quack):
    """Under HALO_EP_FOLD_EXPERT_BIAS the quack FFN returns the bias free output, as the default one does."""
    monkeypatch.setenv("HALO_EP_FOLD_EXPERT_BIAS", "1")
    default = _layer(monkeypatch, "off")
    hybrid = _layer(monkeypatch, "hybrid")
    _warm(hybrid)
    assert hybrid._quack_active
    expected, got = _step(default, 16), _step(hybrid, 16)
    assert _rel_fro(got["out"], expected["out"]) < 0.03
    assert _rel_fro(got["down_proj_bias"], expected["down_proj_bias"]) < 0.03


def test_the_warm_up_launches_forward_and_backward_at_three_group_size_sets(monkeypatch, quack):
    """One row a group, 129 a group (past the 128 tile) and an uneven set with an empty group, so the compile cache
    holds every variant before the first dispatch."""
    layer = _layer(monkeypatch, "hybrid")
    experts = layer.experts_per_rank
    qe.warm_quack_expert(
        torch.device("cpu"), torch.bfloat16, layer.hidden_dim, layer._expert_intermediate_width(), experts, GLU
    )
    assert quack.count("epilogue") == 3
    assert quack.count("varlen_k") == 6 and quack.count("varlen_m") == 9
    rows = [call[1] for call in quack.calls if call[0] == "epilogue"]
    assert rows[:2] == [experts, 129 * experts] and rows[2] % 2 == 1 and rows[2] != rows[0]


@pytest.mark.parametrize("sizes", ([3, 0, 131, 1], [0, 0, 0, 7], [130, 130, 130, 130], [1, 1, 1, 1]))
def test_group_sizes_off_the_tile_and_empty_groups_match_the_default_ffn(monkeypatch, quack, sizes):
    """An empty group trains nothing: its weight gradient is zero and nothing reads a row of it."""
    layer = _layer(monkeypatch, "hybrid")
    _warm(layer)
    experts = layer.experts_per_rank
    sizes = (sizes + [0] * experts)[:experts]
    rows = sum(sizes)
    torch.manual_seed(1)
    tokens = (torch.randn(rows, layer.hidden_dim) * 0.5).to(torch.bfloat16)
    offs = torch.cumsum(torch.tensor(sizes), 0).to(torch.int32)
    eids = torch.repeat_interleave(torch.arange(experts), torch.tensor(sizes))
    results = {}
    for active in (False, True):
        layer._quack_active = active
        layer.zero_grad()
        x = tokens.clone().requires_grad_(True)
        out = layer._grouped_expert_ffn(x, offs, eids, torch.bfloat16)
        out.float().square().sum().backward()
        results[active] = (out.detach(), x.grad, layer.gate_proj_gmm.grad.clone(), layer.down_proj.grad.clone())
    for ref, got in zip(results[False], results[True], strict=True):
        assert _rel_fro(got, ref) < 0.03
    for e, size in enumerate(sizes):
        if size == 0:
            assert not results[True][2][e].any() and not results[True][3][e].any()


def test_the_interleaved_weight_is_the_hf_layout_and_round_trips():
    gate, up = torch.randn(4, 8, 6), torch.randn(4, 8, 6)
    packed = qe.interleave_gate_up(gate, up)
    assert packed.shape == (4, 8, 12)
    assert torch.equal(packed[..., 0::2], gate) and torch.equal(packed[..., 1::2], up)
    for half, ref in zip(split_interleaved_gate_up(packed), (gate, up), strict=True):
        assert torch.equal(half, ref)
    for half, ref in zip(qe.split_interleaved(packed), (gate, up), strict=True):
        assert half.is_contiguous() and torch.equal(half, ref)
    bias = qe.interleave_gate_up(torch.randn(4, 6), torch.randn(4, 6))
    assert bias.shape == (4, 12)


def test_the_interleaved_glu_is_the_heads_glu_on_the_halves():
    """Forward and gradient over ``[g0, u0, ...]`` equal the head's combine on the contiguous halves, bit for bit on
    the eager branch."""
    torch.manual_seed(2)
    gate, up = (torch.randn(5, 12, dtype=torch.bfloat16) * 4 for _ in range(2))
    h = qe.interleave_gate_up(gate, up)
    assert torch.equal(interleaved_glu_forward(h, GLU), GLU(gate, up))
    gate_leaf, up_leaf = gate.clone().requires_grad_(True), up.clone().requires_grad_(True)
    out = GLU(gate_leaf, up_leaf)
    dy = torch.randn_like(out)
    out.backward(dy)
    grad = interleaved_glu_backward(h, dy, GLU)
    assert torch.equal(grad[:, 0::2], gate_leaf.grad) and torch.equal(grad[:, 1::2], up_leaf.grad)


def test_a_quack_that_cannot_be_imported_falls_back_loudly_to_the_default_path(monkeypatch, caplog, quack):
    monkeypatch.setattr(qe, "QUACK_IMPORT_ERROR", "ModuleNotFoundError: No module named 'quack'")
    default, layer = _layer(monkeypatch, "off"), _layer(monkeypatch, "hybrid")
    with caplog.at_level(logging.WARNING):
        _warm(layer)
    assert not layer._quack_active
    errors = [r.message for r in caplog.records if r.levelno == logging.ERROR]
    assert any("FELL BACK" in m and "quack is not importable" in m for m in errors)
    expected, got = _step(default, 8), _step(layer, 8)
    assert quack.calls == []
    assert all(torch.equal(got[name], value) for name, value in expected.items())


def test_a_kernel_that_fails_to_compile_falls_back_loudly_and_runs_the_default_path(monkeypatch, caplog, quack):
    quack.fail_epilogue = True
    default, layer = _layer(monkeypatch, "off"), _layer(monkeypatch, "hybrid")
    with caplog.at_level(logging.WARNING):
        _warm(layer)
    assert not layer._quack_active
    assert any("failed to compile or run" in r.message for r in caplog.records)
    assert any(r.levelno == logging.ERROR and "FELL BACK" in r.message for r in caplog.records)
    quack.calls.clear()
    expected, got = _step(default, 8), _step(layer, 8)
    assert quack.calls == []
    assert all(torch.equal(got[name], value) for name, value in expected.items())


def test_one_failing_rank_makes_every_rank_keep_the_default_path(monkeypatch, quack):
    """This rank's kernels compile, a peer's do not and the last consensus says so: this rank falls back too."""
    verdicts = iter([True, True, False])

    def consensus(ok, group=None):
        return SimpleNamespace(all_ok=next(verdicts) and ok, any_ok=ok)

    monkeypatch.setattr(gpt_oss_layer, "rank_consensus", consensus)
    layer = _layer(monkeypatch, "hybrid")
    _warm(layer)
    assert not layer._quack_active and quack.count("epilogue") == 3
    quack.calls.clear()
    _step(layer, 8)
    assert quack.calls == []


@pytest.mark.parametrize("local_main", (True, False))
def test_only_the_first_rank_of_a_node_compiles_before_the_others_load(monkeypatch, quack, local_main):
    """Stage one: the node's first rank warms while the rest wait in the consensus; stage two: the rest warm on the
    compile cache it filled. Eight ranks compiling alike would queue on quack's 60 s cache lock."""
    seen = []

    def consensus(ok, group=None):
        seen.append(quack.count("epilogue"))
        return SimpleNamespace(all_ok=ok, any_ok=ok)

    monkeypatch.setattr(gpt_oss_layer, "rank_consensus", consensus)
    monkeypatch.setattr(gpt_oss_layer, "is_local_main_process", lambda: local_main)
    layer = _layer(monkeypatch, "hybrid")
    _warm(layer)
    assert layer._quack_active
    assert seen == ([0, 3, 3] if local_main else [0, 0, 3])


def test_auto_on_a_cpu_device_keeps_the_default_path_without_a_warning_or_a_collective(monkeypatch, caplog, quack):
    """The CPU tier runs the default GEMMs under the default mode: nothing to say, nothing to agree on."""
    layer = _layer(monkeypatch, "auto")
    monkeypatch.setattr(gpt_oss_layer, "rank_consensus", lambda *a, **k: pytest.fail("no collective off CUDA"))
    with caplog.at_level(logging.INFO):
        _warm(layer)
    assert not layer._quack_active and quack.calls == []
    assert not any(r.levelno >= logging.WARNING for r in caplog.records)
    assert any("not CUDA" in r.message and r.levelno == logging.INFO for r in caplog.records)


@pytest.mark.parametrize(
    ("layout", "variant", "reason"),
    (("etp2", "defaults", "grouped layout"), ("ep1", "expert_lora", "adapters"), ("ep1", "fp32_experts", "bfloat16")),
)
def test_layers_off_the_measured_configuration_are_refused_with_their_reason(
    monkeypatch, caplog, quack, layout, variant, reason
):
    layer = _layer(monkeypatch, "hybrid", layout, variant)
    with caplog.at_level(logging.ERROR):
        _warm(layer)
    assert not layer._quack_active
    assert any("FELL BACK" in r.message and reason in r.message for r in caplog.records)


def test_a_rank_with_no_tokens_takes_the_loop_path_and_never_reaches_quack(monkeypatch, quack):
    layer = _layer(monkeypatch, "hybrid")
    _warm(layer)
    quack.calls.clear()
    out = layer._compute_experts(
        torch.zeros(0, layer.hidden_dim, dtype=torch.bfloat16),
        torch.zeros(0, layer.top_k, dtype=torch.long),
        torch.zeros(0, layer.top_k),
        torch.bfloat16,
        recv_counts=None,
    )
    assert out.shape == (0, layer.hidden_dim) and quack.calls == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
