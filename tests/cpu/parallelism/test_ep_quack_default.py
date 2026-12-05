#!/usr/bin/env python
"""``HALO_EP_QUACK_GEMM`` reads ``auto`` by default: quack on Hopper where it imports at the validated version and the
staged warm-up passes on every rank, a loud ERROR and the default GEMMs where it should have run and cannot, a quiet
default elsewhere. The quack launches are torch stand ins (``test_ep_quack_gemm.py``, ``test_ep_quack_epilogue_bias.py``
with quack's own operand kind rule), so the resolver, the agreement of the ranks, the hidden shapes of the row and the
placement gate run without quack or a GPU."""

import logging
import os
import sys
from types import SimpleNamespace
from typing import cast

import pytest
import torch
import torch.distributed as dist

from halo.distributed.expert_parallel import placement as placement_module
from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.families import gpt_oss as gpt_oss_layer
from halo.distributed.expert_parallel.placement import placement_memory_plan
from halo.kernels import jit_cache
from halo.kernels import quack_expert as qe
from halo.kernels.fused_glu import GluCombine
from halo.trainers import distributed_trainer as trainer_module
from halo.trainers.distributed_trainer import DistributedTrainerMixin, _quack_saved_bytes
from tests.common.ep_reference import dispatched_receive_counts
from tests.common.gloo import run_gloo_ranks
from tests.common.grouped_gemm_layers import gemm_layer
from tests.cpu.parallelism.test_ep_quack_epilogue_bias import FakeFrontend
from tests.cpu.parallelism.test_ep_quack_gemm import FakeQuack

ENV, ENV_QR = "HALO_EP_QUACK_GEMM", "HALO_EP_QUACK_RECOMPUTE"
ENV_RECOMPUTE = "HALO_EP_RECOMPUTE_EXPERT_ACT"
GLU = GluCombine.gptoss(1.702, 7.0)
# The row's own sizes: 4 local experts a rank at EP8, hidden and expert width 2,880, so the interleaved width is 5,760.
EXPERTS, WIDTH = 4, 2880
INTERLEAVED = 2 * WIDTH
# (name, tokens a rank): the ten judged points of the row and the batch cap of 49,152 tokens, 4 rows a token.
JUDGED_POINTS = (
    ("1024x1", 1024),
    ("1024x16", 1024 * 16),
    ("2048x1", 2048),
    ("2048x8", 2048 * 8),
    ("4096x1", 4096),
    ("4096x5", 4096 * 5),
    ("8192x1", 8192),
    ("8192x2", 8192 * 2),
    ("16384x1", 16384),
    ("32768x1", 32768),
    ("cap 49152", 49152),
)
TOP_K = 4
GIB = 1024**3
# The HF h200x8 card of the judged node and the gate's outside term (``test_ep_quack_recompute_gate.py``).
TOTAL = 143771 * 1024 * 1024
OUTSIDE = 4_061_265_920
QUACK_BYTES = 24 * EXPERTS * WIDTH * INTERLEAVED * 2


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for name in (
        ENV,
        ENV_QR,
        ENV_RECOMPUTE,
        placement_module.ENV_RECOMPUTE_AUTO_MARGIN,
        placement_module.ENV_GATE_CREDIT,
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(gpt_oss_layer, "_logged_quack_outcomes", set())


@pytest.fixture
def fake(monkeypatch):
    """quack importable and replaced by torch, as ``test_ep_quack_gemm.py``'s ``quack`` fixture."""
    stand_in = FakeQuack()
    monkeypatch.setattr(qe, "QUACK_IMPORT_ERROR", None)
    monkeypatch.setattr(qe, "varlen_m_gemm", stand_in.varlen_m)
    monkeypatch.setattr(qe, "varlen_k_gemm", stand_in.varlen_k)
    monkeypatch.setattr(qe, "gate_up_epilogue", stand_in.epilogue)
    return stand_in


@pytest.fixture
def hopper(monkeypatch, fake):
    """The validated machine: a Hopper device and quack 0.6.4. The tensors stay on the CPU."""
    monkeypatch.setattr(gpt_oss_layer, "hopper_reason", lambda device: None)
    monkeypatch.setattr(qe, "quack_version", lambda: qe.VALIDATED_QUACK_VERSION)
    return fake


@pytest.fixture
def frontend(monkeypatch):
    """The launches with quack 0.6.4's own operand kind rule in front of the epilogue."""
    stand_in = FakeFrontend()
    monkeypatch.setattr(qe, "QUACK_IMPORT_ERROR", None)
    monkeypatch.setattr(qe, "swiglu_oai_limit_bias_mod", stand_in.mod)
    monkeypatch.setattr(qe, "varlen_m_gemm", stand_in.varlen_m)
    monkeypatch.setattr(qe, "varlen_k_gemm", stand_in.varlen_k)
    monkeypatch.setattr(gpt_oss_layer, "hopper_reason", lambda device: None)
    monkeypatch.setattr(qe, "quack_version", lambda: qe.VALIDATED_QUACK_VERSION)
    return stand_in


def _layer(monkeypatch, mode: str | None, variant: str = "defaults", layout: str = "ep1", *, recompute: str = "0"):
    if mode is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, mode)
    monkeypatch.setenv(ENV_RECOMPUTE, recompute)
    return gemm_layer("gpt_oss", layout, variant)


def _warm(layer):
    layer._warm_expert_kernels(torch.device("cpu"), torch.bfloat16, layer.hidden_dim, layer.top_k)


def _rel_fro(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def _route(layer, tokens: int, *, experts_used: tuple[int, ...] | None = None, seed: int = 0):
    """``tokens`` routed to ``top_k`` distinct local experts of ``experts_used`` (all by default)."""
    generator = torch.Generator().manual_seed(seed)
    pool = torch.tensor(experts_used if experts_used is not None else range(layer.experts_per_rank))
    picks = [pool[torch.randperm(len(pool), generator=generator)[: layer.top_k]] for _ in range(tokens)]
    experts = torch.stack(picks) if picks else torch.zeros(0, layer.top_k, dtype=torch.long)
    hidden = (torch.randn(tokens, layer.hidden_dim, generator=generator) * 0.5).to(torch.bfloat16)
    weights = torch.full((tokens, layer.top_k), 1.0 / layer.top_k)
    return hidden, experts, weights


def _forward_backward(layer, hidden, experts, weights):
    layer.zero_grad()
    x = hidden.clone().requires_grad_(True)
    w = weights.clone().requires_grad_(True)
    counts = dispatched_receive_counts(layer, experts)
    out = layer._compute_experts(x, experts, w, torch.bfloat16, recv_counts=counts)
    out.float().square().sum().backward()
    grads = {name: p.grad.clone() for name, p in layer.named_parameters() if p.grad is not None}
    return {"out": out.detach(), "x": x.grad, "w": w.grad, **grads}


def _messages(caplog, level):
    return [r.message for r in caplog.records if r.levelno == level]


# --- the resolver: what ``auto`` does on each machine -------------------------------------------------------------------


def test_the_default_is_auto_and_off_turns_it_off(monkeypatch, hopper, caplog):
    monkeypatch.delenv(ENV, raising=False)
    assert qe.quack_gemm_mode() == "auto" and qe.DEFAULT_QUACK_GEMM == "auto"
    assert qe.quack_recompute_enabled()
    on, off = _layer(monkeypatch, None), _layer(monkeypatch, "off")
    with caplog.at_level(logging.INFO):
        _warm(on), _warm(off)
    assert on._quack_active and not off._quack_active
    assert on._quack_gemm_mode == "auto" and off._quack_gemm_mode == "off"
    assert hopper.count("epilogue") > 0


def test_auto_on_the_validated_machine_runs_quack_with_one_warning_and_no_error(monkeypatch, hopper, caplog):
    layer = _layer(monkeypatch, None)
    with caplog.at_level(logging.INFO):
        _warm(layer)
    assert layer._quack_active and layer.expert_quack_saved_bytes() > 0
    assert not _messages(caplog, logging.ERROR)
    assert any("HALO_EP_QUACK_GEMM=auto: expert GEMMs run on quack" in m for m in _messages(caplog, logging.WARNING))


def test_auto_on_the_validated_machine_trains_as_the_default_path_to_bf16_rounding(monkeypatch, hopper):
    default, auto = _layer(monkeypatch, "off"), _layer(monkeypatch, None)
    _warm(default), _warm(auto)
    hidden, experts, weights = _route(auto, 24)
    expected, got = (
        _forward_backward(default, hidden, experts, weights),
        _forward_backward(auto, hidden, experts, weights),
    )
    assert expected.keys() == got.keys()
    assert all(_rel_fro(got[name], value) < 0.03 for name, value in expected.items())


def test_auto_keeps_the_recompute_the_run_asks_for(monkeypatch, hopper):
    layer = _layer(monkeypatch, None, recompute="1")
    _warm(layer)
    assert layer._quack_active and layer._quack_recomputes() and layer.expert_act_recompute_effective()


@pytest.mark.parametrize(
    ("capability", "applies"), (((9, 0), True), ((10, 0), False), ((10, 3), False), ((12, 0), False), ((8, 0), False))
)
def test_auto_applies_to_sm_9x_only_so_h100_and_h200_run_it_and_blackwell_does_not(monkeypatch, capability, applies):
    """H100 and H200 are both compute capability 9.0; the kernels were measured on H200 only."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    reason = qe.hopper_reason(torch.device("cuda", 0))
    assert (reason is None) == applies
    assert applies or "not Hopper" in reason


def test_auto_on_blackwell_keeps_the_default_path_with_a_warning_and_no_error(monkeypatch, fake, caplog):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 0))
    layer = _layer(monkeypatch, None)
    with caplog.at_level(logging.INFO):
        layer._prepare_expert_backend(torch.device("cuda", 0), torch.bfloat16, layer.hidden_dim)
    assert not layer._quack_active and fake.calls == [] and layer.expert_quack_saved_bytes() == 0
    assert not _messages(caplog, logging.ERROR)
    assert any("keeps the default expert GEMMs" in m and "not Hopper" in m for m in _messages(caplog, logging.WARNING))


def test_auto_on_a_cpu_device_says_nothing_louder_than_info(monkeypatch, fake, caplog):
    layer = _layer(monkeypatch, None)
    with caplog.at_level(logging.INFO):
        _warm(layer)
    assert not layer._quack_active and fake.calls == []
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_auto_on_hopper_with_quack_missing_falls_back_with_an_error(monkeypatch, fake, caplog):
    monkeypatch.setattr(gpt_oss_layer, "hopper_reason", lambda device: None)
    monkeypatch.setattr(qe, "QUACK_IMPORT_ERROR", "ModuleNotFoundError: No module named 'quack'")
    default, layer = _layer(monkeypatch, "off"), _layer(monkeypatch, None)
    with caplog.at_level(logging.WARNING):
        _warm(layer)
    assert not layer._quack_active and fake.calls == []
    errors = _messages(caplog, logging.ERROR)
    assert any("FELL BACK" in m and "HALO_EP_QUACK_GEMM=auto" in m and "quack is not importable" in m for m in errors)
    hidden, experts, weights = _route(layer, 24)
    expected, got = (
        _forward_backward(default, hidden, experts, weights),
        _forward_backward(layer, hidden, experts, weights),
    )
    assert all(torch.equal(got[name], value) for name, value in expected.items())


def test_auto_on_hopper_with_another_quack_version_falls_back_with_an_error(monkeypatch, fake, caplog):
    monkeypatch.setattr(gpt_oss_layer, "hopper_reason", lambda device: None)
    monkeypatch.setattr(qe, "quack_version", lambda: "0.7.0")
    layer = _layer(monkeypatch, None)
    with caplog.at_level(logging.WARNING):
        _warm(layer)
    assert not layer._quack_active and fake.calls == []
    assert any(
        "FELL BACK" in m and "quack 0.7.0 is not the validated 0.6.4" in m for m in _messages(caplog, logging.ERROR)
    )


def test_auto_on_hopper_with_a_kernel_that_fails_falls_back_with_an_error_naming_it(monkeypatch, hopper, caplog):
    hopper.fail_epilogue = True
    layer = _layer(monkeypatch, None)
    with caplog.at_level(logging.WARNING):
        _warm(layer)
    assert not layer._quack_active
    assert any(
        "FELL BACK" in m and "the epilogue kernel failed to compile" in m for m in _messages(caplog, logging.ERROR)
    )


@pytest.mark.parametrize(
    ("variant", "layout", "reason"),
    (("expert_lora", "ep1", "adapters"), ("fp32_experts", "ep1", "bfloat16"), ("defaults", "etp2", "grouped layout")),
)
def test_auto_on_a_layer_off_the_measured_configuration_keeps_the_default_with_a_warning(
    monkeypatch, hopper, caplog, variant, layout, reason
):
    layer = _layer(monkeypatch, None, variant, layout)
    with caplog.at_level(logging.WARNING):
        _warm(layer)
    assert not layer._quack_active and hopper.calls == []
    assert not _messages(caplog, logging.ERROR)
    assert any("keeps the default expert GEMMs" in m and reason in m for m in _messages(caplog, logging.WARNING))


def test_a_check_that_raises_on_one_rank_becomes_a_reason_and_never_an_exception(monkeypatch, hopper, caplog):
    def boom():
        raise OSError("lsmod failed")

    monkeypatch.setattr(gpt_oss_layer, "installation_reason", boom)
    layer = _layer(monkeypatch, None)
    with caplog.at_level(logging.WARNING):
        _warm(layer)
    assert not layer._quack_active
    assert any("FELL BACK" in m and "OSError: lsmod failed" in m for m in _messages(caplog, logging.ERROR))


def test_a_misspelt_mode_still_raises_at_layer_build(monkeypatch):
    monkeypatch.setenv(ENV, "yes")
    with pytest.raises(ValueError, match="HALO_EP_QUACK_GEMM"):
        gemm_layer("gpt_oss", "ep1", "defaults")


def test_the_cache_dir_is_anchored_outside_the_repo_before_quack_is_imported(monkeypatch, tmp_path):
    """quack reads ``QUACK_CACHE_DIR`` as it is imported: halo sets it first to ``$HF_HOME/quack_cache`` (else the temp
    dir), and leaves a value the run exports."""
    monkeypatch.setattr(qe.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    monkeypatch.delenv("QUACK_CACHE_DIR", raising=False)
    qe.anchor_quack_cache_dir()
    assert os.environ["QUACK_CACHE_DIR"] == str(tmp_path / "quack_cache")
    monkeypatch.setenv("QUACK_CACHE_DIR", "/exported/by/the/run")
    qe.anchor_quack_cache_dir()
    assert os.environ["QUACK_CACHE_DIR"] == "/exported/by/the/run"
    monkeypatch.delenv("QUACK_CACHE_DIR")
    monkeypatch.setenv("HF_HOME", "/proc/not/writable")
    monkeypatch.setattr(jit_cache.tempfile, "gettempdir", lambda: str(tmp_path / "tmp"))
    (tmp_path / "tmp").mkdir()
    qe.anchor_quack_cache_dir()
    assert os.environ["QUACK_CACHE_DIR"] == str(tmp_path / "tmp" / "quack_cache")
    assert not os.environ["QUACK_CACHE_DIR"].startswith(os.getcwd())


def test_a_quack_imported_before_halo_gets_the_anchored_dir_too(monkeypatch, tmp_path):
    """quack's module constant was read at its own import, from an unset variable: it is set from the anchor."""
    cache_utils = SimpleNamespace(CACHE_DIR=None)
    monkeypatch.setitem(sys.modules, "quack.cache_utils", cache_utils)
    monkeypatch.setattr(qe.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    monkeypatch.delenv("QUACK_CACHE_DIR", raising=False)
    qe.anchor_quack_cache_dir()
    assert str(tmp_path / "quack_cache") == cache_utils.CACHE_DIR
    cache_utils.CACHE_DIR = "/chosen/by/quack"
    qe.anchor_quack_cache_dir()
    assert cache_utils.CACHE_DIR == "/chosen/by/quack"


def test_without_quack_installed_the_cache_dir_is_left_alone(monkeypatch):
    monkeypatch.setattr(qe.importlib.util, "find_spec", lambda name: None)
    monkeypatch.delenv("QUACK_CACHE_DIR", raising=False)
    qe.anchor_quack_cache_dir()
    assert "QUACK_CACHE_DIR" not in os.environ


# --- a launch that raises in training ------------------------------------------------------------------------------------


def test_a_forward_launch_that_raises_falls_back_to_the_default_gemms_and_logs_an_error(monkeypatch, hopper, caplog):
    default, layer = _layer(monkeypatch, "off"), _layer(monkeypatch, None)
    _warm(default), _warm(layer)
    hidden, experts, weights = _route(layer, 24)
    calls = []

    def raises(x, w_int, cu, bias_int, *, tuned=False):
        calls.append(x.shape[0])
        raise RuntimeError("no kernel for this shape")

    monkeypatch.setattr(qe, "gate_up_epilogue", raises)
    with caplog.at_level(logging.WARNING):
        got = _forward_backward(layer, hidden, experts, weights)
        again = _forward_backward(layer, hidden, experts, weights)
    expected = _forward_backward(default, hidden, experts, weights)
    assert calls == [48] and not layer._quack_active and layer.expert_quack_saved_bytes() == 0
    assert all(torch.equal(got[name], value) for name, value in expected.items())
    assert all(torch.equal(again[name], value) for name, value in expected.items())
    errors = _messages(caplog, logging.ERROR)
    assert len(errors) == 1 and "FELL BACK" in errors[0] and "no kernel for this shape" in errors[0]
    assert layer._quack_runtime_error is not None


def test_a_layer_that_raised_in_training_stays_off_at_the_next_agreed_warm_up(monkeypatch, hopper):
    layer = _layer(monkeypatch, None)
    _warm(layer)
    layer._decline_quack(RuntimeError("late failure"))
    layer._expert_kernels_warmed = False
    _warm(layer)
    assert not layer._quack_active


# --- the hidden shapes of the row ------------------------------------------------------------------------------------


def _ffn(sizes, width, hidden, recompute):
    """One call of the production Function over ``sizes`` rows a group, with the layer's own sort order."""
    experts = len(sizes)
    rows = sum(sizes)
    offs = torch.cumsum(torch.tensor(sizes), 0).to(torch.int32)
    eids = torch.repeat_interleave(torch.arange(experts), torch.tensor(sizes))
    torch.manual_seed(rows % 97)
    shapes = (
        (rows, hidden),
        (experts, hidden, width),
        (experts, hidden, width),
        (experts, width, hidden),
        (experts, width),
        (experts, width),
    )
    leaves = [(torch.randn(shape) * 0.1).to(torch.bfloat16).requires_grad_(True) for shape in shapes]
    x, gate, up, down, gate_bias, up_bias = leaves
    out = qe.quack_expert_ffn(x, gate, up, down, gate_bias, up_bias, offs, eids, GLU, recompute=recompute)
    grads = torch.autograd.grad(out.float().square().sum(), leaves)
    return out.detach(), grads, leaves


def _reference(leaves, sizes):
    """The default path in fp32: gate and up with biases, the clamped GLU, down."""
    x, gate, up, down, gate_bias, up_bias = (leaf.detach().float().requires_grad_(True) for leaf in leaves)
    pieces, lo = [], 0
    for e, size in enumerate(sizes):
        rows = x[lo : lo + size]
        g, u = rows @ gate[e] + gate_bias[e], rows @ up[e] + up_bias[e]
        pieces.append((GLU._eager(g, u)) @ down[e])
        lo += size
    out = torch.cat(pieces)
    grads = torch.autograd.grad(out.square().sum(), [x, gate, up, down, gate_bias, up_bias])
    return out.detach(), grads


@pytest.mark.parametrize("recompute", (False, True))
@pytest.mark.parametrize(
    "sizes",
    (
        [1, 0, 0, 0],
        [1, 1, 1, 0],
        [1, 1, 1, 1],
        [3, 0, 0, 0],
        [0, 0, 0, 0],
        [17, 0, 0, 0],
        [4, 4, 4, 5],
        [127, 0, 0, 0],
        [129, 0, 129, 0],
        [129] * 4,
        [1440] * 4,
        [5760, 0, 0, 0],
        [2880, 2880, 0, 0],
        [1439, 1440, 1440, 1441],
        [5759, 0, 0, 0],
        [5761, 0, 0, 0],
        [3, 0, 131, 1],
    ),
    ids=lambda sizes: "rows" + "_".join(map(str, sizes)),
)
def test_the_production_width_never_raises_at_the_rows_of_a_hidden_input_and_stays_near_fp32(
    frontend, sizes, recompute
):
    """E is 4 and the interleaved width 5,760 as at EP8. Rows 4 (== E) and 5,760 (== 2M) are the counts quack 0.6.4 cannot
    take through the fused epilogue; every other count, empty groups included, takes it. Zero rows are no call at all."""
    rows = sum(sizes)
    if rows == 0:
        out = qe.quack_expert_ffn(
            torch.zeros(0, 16, dtype=torch.bfloat16),
            torch.zeros(EXPERTS, 16, WIDTH, dtype=torch.bfloat16),
            torch.zeros(EXPERTS, 16, WIDTH, dtype=torch.bfloat16),
            torch.zeros(EXPERTS, WIDTH, 16, dtype=torch.bfloat16),
            torch.zeros(EXPERTS, WIDTH, dtype=torch.bfloat16),
            torch.zeros(EXPERTS, WIDTH, dtype=torch.bfloat16),
            torch.zeros(EXPERTS, dtype=torch.int32),
            torch.zeros(0, dtype=torch.long),
            GLU,
            recompute=recompute,
        )
        assert out.shape == (0, 16)
        return
    out, grads, leaves = _ffn(sizes, WIDTH, 16, recompute)
    ref_out, ref_grads = _reference(leaves, sizes)
    assert _rel_fro(out, ref_out) < 0.02
    assert all(_rel_fro(g, r) < 0.05 for g, r in zip(grads, ref_grads, strict=True) if r.abs().sum() > 0)
    collides = rows in (EXPERTS, INTERLEAVED)
    assert frontend.plain_rows == ([rows] if collides else []) and frontend.epilogue_rows == (
        [] if collides else [rows]
    )


@pytest.mark.parametrize("recompute", (False, True))
@pytest.mark.parametrize(("name", "tokens"), JUDGED_POINTS, ids=[name for name, _ in JUDGED_POINTS])
def test_every_judged_point_and_the_batch_cap_take_the_epilogue_with_skewed_and_empty_groups(
    frontend, name, tokens, recompute
):
    """4 rows a token at EP8, so 4,096 to 196,608 rows a rank, with one expert empty and one hot (the skew of a routed
    batch), at a narrow width so the CPU holds them."""
    rows = tokens * TOP_K
    sizes = [rows // 2, rows // 3, rows - rows // 2 - rows // 3, 0]
    out, grads, _ = _ffn(sizes, 24, 16, recompute)
    assert out.shape == (rows, 16) and all(torch.isfinite(g.float()).all() for g in grads)
    assert frontend.epilogue_rows == [rows] and frontend.plain_rows == []
    assert not grads[1][3].any() and not grads[3][3].any()  # the empty expert trains nothing


@pytest.mark.parametrize("recompute", ("0", "1"))
@pytest.mark.parametrize("tokens", (1, 2, 3, 4, 17, 127, 129, 256, 257))
def test_the_layer_takes_a_batch_of_one_to_three_tokens_and_the_counts_round_the_guard_without_raising(
    monkeypatch, frontend, tokens, recompute
):
    """Through ``_compute_experts`` and the layer's own warm-up. The tiny layer has 8 local experts, top 2 and width 512
    interleaved, so 4 tokens are rows == E and 256 tokens rows == 2M."""
    default = _layer(monkeypatch, "off", recompute=recompute)
    layer = _layer(monkeypatch, None, recompute=recompute)
    _warm(default), _warm(layer)
    assert layer._quack_active and layer._quack_recomputes() == (recompute == "1")
    frontend.epilogue_rows.clear(), frontend.plain_rows.clear()
    hidden, experts, weights = _route(layer, tokens)
    expected, got = (
        _forward_backward(default, hidden, experts, weights),
        _forward_backward(layer, hidden, experts, weights),
    )
    rows = tokens * layer.top_k
    interleaved = 2 * layer.down_proj.shape[1]
    assert layer._quack_active and layer._quack_runtime_error is None
    assert (rows in frontend.plain_rows) == (rows in (layer.experts_per_rank, interleaved))
    assert (rows in frontend.epilogue_rows) == (rows not in (layer.experts_per_rank, interleaved))
    assert all(_rel_fro(got[name], value) < 0.03 for name, value in expected.items())


@pytest.mark.parametrize("recompute", ("0", "1"))
def test_a_rank_with_no_tokens_and_a_rank_with_one_hot_expert_take_the_default_loop_or_empty_groups(
    monkeypatch, frontend, recompute
):
    layer = _layer(monkeypatch, None, recompute=recompute)
    _warm(layer)
    frontend.epilogue_rows.clear(), frontend.plain_rows.clear()
    out = layer._compute_experts(
        torch.zeros(0, layer.hidden_dim, dtype=torch.bfloat16),
        torch.zeros(0, layer.top_k, dtype=torch.long),
        torch.zeros(0, layer.top_k),
        torch.bfloat16,
        recv_counts=None,
    )
    assert out.shape == (0, layer.hidden_dim) and frontend.epilogue_rows == [] and frontend.plain_rows == []
    default = _layer(monkeypatch, "off", recompute=recompute)
    _warm(default)
    hidden, experts, weights = _route(layer, 33, experts_used=(2, 5))
    expected, got = (
        _forward_backward(default, hidden, experts, weights),
        _forward_backward(layer, hidden, experts, weights),
    )
    assert layer._quack_active and all(_rel_fro(got[name], value) < 0.03 for name, value in expected.items())
    for name in ("gate_proj_gmm", "down_proj"):
        grad = got[name]
        assert [e for e in range(layer.experts_per_rank) if grad[e].any()] == [2, 5]


# --- every rank on the same path ------------------------------------------------------------------------------------------


def _agreement_worker(rank: int, scenario: str) -> None:
    """One rank of a three rank world, each with its own layer and its own failure; every rank must end on one path."""
    stand_in = FakeQuack()
    qe.QUACK_IMPORT_ERROR = None
    qe.varlen_m_gemm, qe.varlen_k_gemm, qe.gate_up_epilogue = stand_in.varlen_m, stand_in.varlen_k, stand_in.epilogue
    qe.quack_version = lambda: qe.VALIDATED_QUACK_VERSION
    gpt_oss_layer.hopper_reason = lambda device: None
    failing = {"epilogue_on_first": 0, "epilogue_on_a_later_rank": 2, "import_on_one": 1, "check_raises": 1}.get(
        scenario
    )
    os.environ[ENV] = "off" if scenario == "divergent_mode" and rank == 1 else "auto"
    if scenario == "divergent_recompute" and rank == 2:
        os.environ[ENV_QR] = "0"
    os.environ[ENV_RECOMPUTE] = "0"
    if rank == failing and scenario.startswith("epilogue"):
        stand_in.fail_epilogue = True
    if rank == failing and scenario == "import_on_one":
        qe.QUACK_IMPORT_ERROR = "ModuleNotFoundError: No module named 'quack'"
    if rank == failing and scenario == "check_raises":

        def boom():
            raise OSError("this rank cannot tell")

        gpt_oss_layer.installation_reason = boom
    layer = gemm_layer("gpt_oss", "ep1", "defaults")
    if scenario.startswith("divergent"):
        with pytest.raises(ValueError, match="differs across ranks"):
            layer._warm_expert_kernels(torch.device("cpu"), torch.bfloat16, layer.hidden_dim, layer.top_k)
        return
    layer._warm_expert_kernels(torch.device("cpu"), torch.bfloat16, layer.hidden_dim, layer.top_k)
    states = [None] * dist.get_world_size()
    dist.all_gather_object(states, layer._quack_active)
    assert len(set(states)) == 1, f"ranks ended on different paths: {states}"
    assert states[0] == (scenario == "all_ok"), f"scenario {scenario}: {states}"
    # The step after the warm-up runs one backend on every rank.
    stand_in.calls.clear()
    hidden, experts, weights = _route(layer, 8)
    _forward_backward(layer, hidden, experts, weights)
    used = [None] * dist.get_world_size()
    dist.all_gather_object(used, bool(stand_in.calls))
    assert used == [states[0]] * dist.get_world_size(), f"backends used {used}"


@pytest.mark.parametrize(
    "scenario",
    (
        "all_ok",
        "epilogue_on_first",
        "epilogue_on_a_later_rank",
        "import_on_one",
        "check_raises",
        "divergent_mode",
        "divergent_recompute",
    ),
)
def test_a_failure_on_one_rank_puts_every_rank_on_the_default_gemms_and_a_disagreeing_setting_raises_on_all(scenario):
    """The forced failure sits on one rank only (the node's first rank that compiles, a later one that loads the cache,
    a missing import, a check that raises). A rank left on quack beside peers on the default GEMMs would still be a
    wrong run, and a rank waiting in a collective its peers never enter would be a hang: the worker would time out."""
    run_gloo_ranks(_agreement_worker, 3, scenario)


# --- the placement gate ---------------------------------------------------------------------------------------------------


def test_the_gate_line_adds_the_interleaved_weights_only_for_a_layer_that_is_really_active(monkeypatch, hopper):
    active, auto_off, off = _layer(monkeypatch, None), _layer(monkeypatch, None), _layer(monkeypatch, "off")
    _warm(active), _warm(off)
    monkeypatch.setattr(gpt_oss_layer, "hopper_reason", lambda device: "device cpu is not CUDA")
    _warm(auto_off)
    gate = active.gate_proj_gmm
    assert active.expert_quack_saved_bytes() == 2 * gate.numel() * gate.element_size() > 0
    assert auto_off.expert_quack_saved_bytes() == 0 and off.expert_quack_saved_bytes() == 0
    assert _quack_saved_bytes(object()) == 0
    declined = _layer(monkeypatch, None)
    monkeypatch.setattr(gpt_oss_layer, "hopper_reason", lambda device: None)
    _warm(declined)
    declined._decline_quack(RuntimeError("late"))
    assert declined.expert_quack_saved_bytes() == 0


def _plan(width, rows, *, recompute, held):
    return placement_memory_plan(
        width, rows, TOTAL, 0, OUTSIDE, 0, fused_head=True, lpt=True, recompute=recompute, held_bytes=held
    )


@pytest.mark.parametrize("recompute", (False, True))
@pytest.mark.parametrize(("name", "tokens"), JUDGED_POINTS, ids=[name for name, _ in JUDGED_POINTS])
def test_the_2_97_gib_of_the_hybrid_path_never_flips_the_gate_at_a_judged_point(name, tokens, recompute):
    """The gate admits and refuses the same points with the interleaved weights in its line as without them: 4096x5
    stays admitted (the recompute turns on there), 32768x1 and the 49,152 cap stay refused."""
    width, rows = (tokens, 1)
    stock, quack = (
        _plan(width, rows, recompute=recompute, held=0),
        _plan(width, rows, recompute=recompute, held=QUACK_BYTES),
    )
    assert quack[1] - stock[1] == QUACK_BYTES and quack[2] == stock[2]
    assert quack[0] == stock[0] == (tokens <= 20480)
    assert round(QUACK_BYTES / GIB, 2) == 2.97


class _GateLayer:
    def __init__(self, bytes_held):
        self._recompute_expert_act = False
        self._quack_active = bytes_held > 0
        self._placement_loads = object()
        self._bytes = bytes_held

    def expert_quack_saved_bytes(self):
        return self._bytes if self._quack_active else 0

    def expert_act_recompute_blocker(self):
        return "no recompute in this stub"


def _finish(monkeypatch, tokens, *, quack_active, total=TOTAL):
    """``_finish_expert_placement_warmup`` at ``tokens`` a rank over 24 stub layers: whether placement engaged."""
    layers = [_GateLayer(QUACK_BYTES // 24 if quack_active else 0) for _ in range(24)]
    finalized = []
    monkeypatch.setattr(
        trainer_module, "finalize_expert_placement", lambda layers, optimizer: finalized.append(layers)
    )
    ep_config = cast(EPConfig, SimpleNamespace(warmup_placement_steps=4))
    trainer = SimpleNamespace(optimizer=None, _ep_peak=None)
    trainer._ep_layers = lambda: layers
    trainer._expert_placement_memory_plan = lambda cfg, ls: placement_memory_plan(
        tokens,
        1,
        total,
        0,
        OUTSIDE,
        0,
        fused_head=True,
        lpt=True,
        recompute=False,
        held_bytes=sum(_quack_saved_bytes(l) for l in ls),
    )
    trainer._decide_expert_act_recompute = lambda cfg, ls, plan, engage: (plan, engage, "off, stub")
    DistributedTrainerMixin._finish_expert_placement_warmup(cast(DistributedTrainerMixin, trainer), ep_config)
    return bool(finalized), ep_config, layers


@pytest.mark.parametrize("quack_active", (True, False))
@pytest.mark.parametrize("tokens", (32768, 49152))
def test_a_refusal_keeps_the_contiguous_layout_and_the_launch_with_or_without_quack(monkeypatch, tokens, quack_active):
    engaged, ep_config, layers = _finish(monkeypatch, tokens, quack_active=quack_active)
    assert not engaged and ep_config.warmup_placement_steps == 0
    assert all(layer._placement_loads is None for layer in layers)
    assert all(layer._quack_active == quack_active for layer in layers)  # quack is no part of the placement decision


def test_a_point_that_only_the_interleaved_weights_push_over_the_limit_runs_unplaced_on_the_stock_layout(monkeypatch):
    """A card sized so the point admits without the 2.97 GiB and refuses with them: the refusal is the stock layout, never
    a failed launch, and the same point admits when the layers run the default GEMMs."""
    # The smallest card (to 0.1 GiB) whose limit admits the point as the stock layers hold it: 2.97 GiB short with quack.
    total = next(
        t
        for t in range(100 * GIB, 200 * GIB, GIB // 10)
        if placement_memory_plan(16384, 1, t, 0, OUTSIDE, 0, fused_head=True, lpt=True)[0]
    )
    assert not placement_memory_plan(
        16384, 1, total, 0, OUTSIDE, 0, fused_head=True, lpt=True, held_bytes=QUACK_BYTES
    )[0]
    on, _, _ = _finish(monkeypatch, 16384, quack_active=True, total=total)
    off, _, _ = _finish(monkeypatch, 16384, quack_active=False, total=total)
    assert (on, off) == (False, True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
