#!/usr/bin/env python
"""The quack hybrid expert layer with the expert activation recompute (``HALO_EP_QUACK_RECOMPUTE``, default on): the GLU
output is dropped after the down GEMM and recomputed from the saved preactivation in backward. quack is replaced by
torch as in ``test_ep_quack_gemm.py``: the saved tensor set, the bitwise equality with the saved-output backward, the
rule beside the recompute and the placement gate's credit, the warm-up of the recompute kernel and the loud fallback."""

import logging
from types import SimpleNamespace
from typing import cast

import pytest
import torch

from halo.distributed.expert_parallel import placement as placement_module
from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.families import gpt_oss as gpt_oss_layer
from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.distributed.expert_parallel.placement import (
    ENV_RECOMPUTE_AUTO_MARGIN,
    ENV_RECOMPUTE_EXPERT_ACT,
    placement_memory_plan,
)
from halo.kernels import quack_expert as qe
from halo.kernels.fused_glu import GluCombine
from halo.trainers.distributed_trainer import DistributedTrainerMixin, _quack_saved_bytes, _recomputes_expert_act
from tests.cpu.parallelism.test_ep_quack_gemm import ENV, _layer, _step, _warm, quack  # noqa: F401

GIB = 1024**3
GLU = GluCombine.gptoss(1.702, 7.0)
ENV_QR = qe.ENV_QUACK_RECOMPUTE
TOTAL = 150_123_511_808
OUTSIDE = 4_061_265_920
QUACK_BYTES_PER_LAYER = 4 * 2880 * 2 * 2880 * 2
HIDDEN, WIDTH = 24, 16  # unequal, so a saved ``[rows, width]`` tensor is the GLU output and nothing else


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in (ENV_RECOMPUTE_EXPERT_ACT, ENV_RECOMPUTE_AUTO_MARGIN, ENV_QR, placement_module.ENV_GATE_CREDIT):
        monkeypatch.delenv(name, raising=False)


def _inputs(sizes, *, seed=0, down_grad=True):
    torch.manual_seed(seed)
    experts, rows = len(sizes), sum(sizes)

    def leaf(*shape, scale):
        return (torch.randn(*shape) * scale).to(torch.bfloat16).requires_grad_(True)

    x = leaf(rows, HIDDEN, scale=0.5)
    gate, up = leaf(experts, HIDDEN, WIDTH, scale=0.2), leaf(experts, HIDDEN, WIDTH, scale=0.2)
    down = leaf(experts, WIDTH, HIDDEN, scale=0.2).requires_grad_(down_grad)
    gate_bias, up_bias = leaf(experts, WIDTH, scale=0.1), leaf(experts, WIDTH, scale=0.1)
    offs = torch.cumsum(torch.tensor(sizes), 0).to(torch.int32)
    eids = torch.repeat_interleave(torch.arange(experts), torch.tensor(sizes))
    return [x, gate, up, down, gate_bias, up_bias], offs, eids


def _ffn(leaves, offs, eids, recompute, *, saved=None):
    """The expert FFN on the stubbed quack launches, with a fixed output gradient; the saved tensors go to ``saved``."""
    leaves = [t.detach().clone().requires_grad_(t.requires_grad) for t in leaves]
    hooks = torch.autograd.graph.saved_tensors_hooks(
        lambda t: (saved.append((tuple(t.shape), t.dtype, t.untyped_storage())), t)[1] if saved is not None else t,
        lambda t: t,
    )
    with hooks:
        out = qe.quack_expert_ffn(*leaves[:3], leaves[3], leaves[4], leaves[5], offs, eids, GLU, recompute=recompute)
    torch.manual_seed(7)
    grad_out = torch.randn(out.shape).to(torch.bfloat16)
    wanted = [t for t in leaves if t.requires_grad]
    grads = torch.autograd.grad(out, wanted, grad_out)
    return out.detach(), dict(zip([i for i, t in enumerate(leaves) if t.requires_grad], grads, strict=True))


@pytest.mark.parametrize("sizes", ([3, 0, 131, 1], [0, 0, 0, 7], [130, 130, 130, 130], [1, 1, 1, 1], [5, 9, 2, 8]))
def test_the_recompute_backward_is_the_saved_output_backward_bit_for_bit(quack, sizes):  # noqa: F811
    """Group sizes off the tile and an empty group: output and every gradient ``torch.equal`` to the plain hybrid path."""
    leaves, offs, eids = _inputs(sizes)
    out_a, grads_a = _ffn(leaves, offs, eids, recompute=False)
    out_b, grads_b = _ffn(leaves, offs, eids, recompute=True)
    assert torch.equal(out_a, out_b) and grads_a.keys() == grads_b.keys() == {0, 1, 2, 3, 4, 5}
    assert all(torch.equal(grads_a[i], grads_b[i]) for i in grads_a)
    for e, size in enumerate(sizes):
        if size == 0:
            assert not grads_b[3][e].any() and not grads_b[1][e].any()


def test_zero_rows_give_zero_gradients_and_no_launch_on_nothing(quack):  # noqa: F811
    leaves, offs, eids = _inputs([0, 0, 0, 0])
    out_a, grads_a = _ffn(leaves, offs, eids, recompute=False)
    out_b, grads_b = _ffn(leaves, offs, eids, recompute=True)
    assert out_b.shape == (0, HIDDEN) and torch.equal(out_a, out_b)
    assert all(torch.equal(grads_a[i], grads_b[i]) and not grads_b[i].any() for i in grads_b)


def test_launch_counts_are_the_hybrids_and_the_recompute_launches_one_glu_forward(monkeypatch, quack):  # noqa: F811
    seen = []
    original = qe.interleaved_glu_forward
    monkeypatch.setattr(
        qe, "interleaved_glu_forward", lambda h, combine: (seen.append(h.shape), original(h, combine))[1]
    )
    leaves, offs, eids = _inputs([5, 9, 2, 8])
    _ffn(leaves, offs, eids, recompute=False)
    plain = (quack.count("epilogue"), quack.count("varlen_m"), quack.count("varlen_k"))
    assert seen == []
    quack.calls.clear()
    _ffn(leaves, offs, eids, recompute=True)
    assert (quack.count("epilogue"), quack.count("varlen_m"), quack.count("varlen_k")) == plain == (1, 3, 2)
    assert seen == [(24, 2 * WIDTH)]


def test_a_frozen_down_bank_skips_the_recompute_and_the_other_gradients_stay(monkeypatch, quack):  # noqa: F811
    seen = []
    original = qe.interleaved_glu_forward
    monkeypatch.setattr(qe, "interleaved_glu_forward", lambda h, combine: (seen.append(1), original(h, combine))[1])
    leaves, offs, eids = _inputs([5, 9, 2, 8], down_grad=False)
    out_a, grads_a = _ffn(leaves, offs, eids, recompute=False)
    out_b, grads_b = _ffn(leaves, offs, eids, recompute=True)
    assert seen == [] and grads_b.keys() == {0, 1, 2, 4, 5}
    assert torch.equal(out_a, out_b) and all(torch.equal(grads_a[i], grads_b[i]) for i in grads_b)


def test_the_output_is_not_saved_and_the_preactivation_is(quack):  # noqa: F811
    """The saved tensor set: ``y`` ``[rows, width]`` is saved by the plain path and absent from the recompute's, whose
    byte difference is exactly that plane; ``h`` ``[rows, 2 x width]`` is saved by both."""
    sizes = [5, 9, 2, 8]
    rows = sum(sizes)
    leaves, offs, eids = _inputs(sizes)
    kept, dropped = [], []
    _ffn(leaves, offs, eids, recompute=False, saved=kept)
    _ffn(leaves, offs, eids, recompute=True, saved=dropped)
    plane = (rows, WIDTH)
    assert any(shape == plane for shape, _, _ in kept) and not any(shape == plane for shape, _, _ in dropped)
    assert any(shape == (rows, 2 * WIDTH) for shape, _, _ in kept) and any(
        shape == (rows, 2 * WIDTH) for shape, _, _ in dropped
    )

    def storage_bytes(saved):
        return sum({s.data_ptr(): s.nbytes() for _, _, s in saved}.values())

    assert storage_bytes(kept) - storage_bytes(dropped) == rows * WIDTH * 2


def test_the_saved_table_at_gpt_oss_widths_per_row_and_per_1024_tokens():
    """Bytes a received row saves for backward on the layer (x, preactivation, output y, the unpermute's expert output,
    the three int64 maps and the router weight), the plain recompute's saved set and the hybrid's, then the gate's units."""
    hidden = width = 2880
    itemsize = 2
    x, h, y, out, maps = hidden * itemsize, 2 * width * itemsize, width * itemsize, hidden * itemsize, 26
    plain, recomputed = x + h + y + out + maps, x + h + out + maps
    assert (plain, recomputed, plain - recomputed) == (28_826, 23_066, 5_760)
    per_1k_tokens = 4096 * (plain - recomputed) * 24 / GIB  # 4 rows a token, 24 layers
    assert round(per_1k_tokens, 3) == 0.527
    # the gate credits 80 percent of the lab pair's measured 8.1 GiB at 16,384 tokens, never more than what is held
    credit = placement_module._RECOMPUTE_SAVED_GIB_PER_1K_TOKENS
    assert credit == pytest.approx(0.405, abs=0.001)
    assert credit < per_1k_tokens


def test_the_layer_keeps_one_activation_less_for_backward_with_the_hybrid_path(monkeypatch, quack):  # noqa: F811
    """Through the real layer, stubbed quack: the recompute arm holds exactly the output plane less than the plain
    hybrid arm."""
    from tests.common.glu_down_recompute_reference import _saved_bytes  # noqa: PLC0415
    from tests.common.grouped_gemm_layers import routed_receive  # noqa: PLC0415

    measured = {}
    for knob in ("0", "1"):
        monkeypatch.setenv(ENV_RECOMPUTE_EXPERT_ACT, knob)
        layer = _layer(monkeypatch, "hybrid")
        _warm(layer)
        assert layer._quack_active and layer._quack_recomputes() == (knob == "1")
        tokens, experts, weights, counts = routed_receive(layer, 24)
        measured[knob] = _saved_bytes(
            lambda: layer._compute_experts(tokens, experts, weights, torch.bfloat16, recv_counts=counts)
        )[0]
    expected = tokens.shape[0] * layer.top_k * layer.down_proj.shape[1] * 2
    assert measured["0"] - measured["1"] == expected


@pytest.mark.parametrize("layout", ("ep1", "ep2"))
def test_the_layer_with_the_recompute_trains_as_the_plain_hybrid_layer_bit_for_bit(monkeypatch, quack, layout):  # noqa: F811
    monkeypatch.setenv(ENV_RECOMPUTE_EXPERT_ACT, "0")
    plain = _layer(monkeypatch, "hybrid", layout)
    monkeypatch.setenv(ENV_RECOMPUTE_EXPERT_ACT, "1")
    recompute = _layer(monkeypatch, "hybrid", layout)
    _warm(plain), _warm(recompute)
    assert recompute._quack_active and not plain._recompute_expert_act and recompute._recompute_expert_act
    expected, got = _step(plain, 24), _step(recompute, 24)
    assert expected.keys() == got.keys() and all(torch.equal(got[name], value) for name, value in expected.items())


def test_the_recompute_is_a_no_op_while_it_is_off(monkeypatch, quack):  # noqa: F811
    monkeypatch.setenv(ENV_RECOMPUTE_EXPERT_ACT, "0")
    layer = _layer(monkeypatch, "hybrid")
    spy = []
    monkeypatch.setattr(
        qe._GateUpGluDownRecompute, "apply", staticmethod(lambda *args: spy.append(1) or pytest.fail("used"))
    )
    _warm(layer)
    _step(layer, 8)
    assert layer._quack_active and not layer._quack_recomputes() and spy == []
    assert layer.expert_act_recompute_effective() is False


def test_the_default_rule_runs_quack_with_the_recompute_and_says_so(monkeypatch, caplog, quack):  # noqa: F811
    monkeypatch.setenv(ENV_RECOMPUTE_EXPERT_ACT, "1")
    layer = _layer(monkeypatch, "hybrid")
    assert qe.quack_recompute_enabled() and layer._quack_recompute and layer._recompute_expert_act
    with caplog.at_level(logging.WARNING):
        _warm(layer)
    assert layer._quack_active and layer.expert_quack_saved_bytes() > 0 and layer.expert_act_recompute_effective()
    said = [r.message for r in caplog.records if "run on quack" in r.message]
    assert said and "with the expert activation recompute" in said[0]
    assert not any("takes precedence" in r.message or r.levelno >= logging.ERROR for r in caplog.records)
    quack.calls.clear()
    _step(layer, 8)
    assert quack.count("epilogue") == 1


def test_the_control_arm_keeps_the_older_rule(monkeypatch, caplog, quack):  # noqa: F811
    monkeypatch.setenv(ENV_RECOMPUTE_EXPERT_ACT, "1")
    monkeypatch.setenv(ENV_QR, "0")
    layer = _layer(monkeypatch, "hybrid")
    assert not qe.quack_recompute_enabled()
    with caplog.at_level(logging.WARNING):
        _warm(layer)
    assert not layer._quack_active and layer.expert_act_recompute_effective()
    said = [r for r in caplog.records if "takes precedence over quack" in r.message]
    assert said and all(r.levelno == logging.WARNING for r in said) and "HALO_EP_QUACK_RECOMPUTE=0" in said[0].message
    quack.calls.clear()
    _step(layer, 8)
    assert quack.calls == []


def test_the_recompute_enabled_later_keeps_the_hybrid_path_and_warms_the_new_kernel(monkeypatch, quack):  # noqa: F811
    """The placement step turns the recompute on: the hybrid layer stays active, and its re-warm runs the recompute
    Function's kernels (the stride 2 GLU forward) at the three size sets before the first dispatch."""
    seen = []
    original = qe.interleaved_glu_forward
    monkeypatch.setattr(
        qe, "interleaved_glu_forward", lambda h, combine: (seen.append(h.shape[0]), original(h, combine))[1]
    )
    layer = _layer(monkeypatch, "hybrid")
    _warm(layer)
    assert layer._quack_active and seen == [] and not layer._quack_recomputes()
    layer.enable_expert_act_recompute()
    assert layer._quack_active and layer.expert_quack_saved_bytes() > 0 and layer.expert_act_recompute_effective()
    quack.calls.clear()
    _warm(layer)
    assert layer._quack_active and layer._quack_recomputes()
    assert len(seen) >= 3 and quack.count("epilogue") >= 3  # warm_quack_expert: three size sets, then the real FFN


def test_a_recompute_kernel_that_fails_leaves_every_rank_on_the_default_recompute_path(monkeypatch, caplog, quack):  # noqa: F811
    """The fallback is c2's rule: quack off, the recompute stays on the default GEMMs, one ERROR from rank 0."""
    monkeypatch.setenv(ENV_RECOMPUTE_EXPERT_ACT, "1")
    recompute_only = _layer(monkeypatch, "off")
    layer = _layer(monkeypatch, "hybrid")

    original, broken = qe.interleaved_glu_forward, [True]

    def glu_forward(h, combine):
        if broken[0]:
            raise RuntimeError("the stride 2 GLU forward failed to compile")
        return original(h, combine)

    monkeypatch.setattr(qe, "interleaved_glu_forward", glu_forward)
    with caplog.at_level(logging.WARNING):
        _warm(layer)
        _warm(recompute_only)
    assert not layer._quack_active and layer.expert_quack_saved_bytes() == 0 and layer.expert_act_recompute_effective()
    errors = [r.message for r in caplog.records if r.levelno == logging.ERROR and "FELL BACK" in r.message]
    assert errors and "the expert activation recompute stays on" in errors[0]
    broken[0] = False
    quack.calls.clear()
    expected, got = _step(recompute_only, 8), _step(layer, 8)
    assert quack.calls == [] and all(torch.equal(got[name], value) for name, value in expected.items())


def test_one_failing_rank_after_the_recompute_warm_up_makes_every_rank_fall_back(monkeypatch, quack):  # noqa: F811
    monkeypatch.setenv(ENV_RECOMPUTE_EXPERT_ACT, "1")
    verdicts = iter([True, True, False])
    monkeypatch.setattr(
        gpt_oss_layer,
        "rank_consensus",
        lambda ok, group=None: SimpleNamespace(all_ok=next(verdicts) and ok, any_ok=ok),
    )
    layer = _layer(monkeypatch, "hybrid")
    _warm(layer)
    assert not layer._quack_active and layer._recompute_expert_act
    quack.calls.clear()
    _step(layer, 8)
    assert quack.calls == []


def test_a_recompute_the_layer_cannot_take_keeps_the_saved_output_path_and_no_credit(monkeypatch, quack):  # noqa: F811
    layer = _layer(monkeypatch, "hybrid")
    _warm(layer)
    monkeypatch.setattr(layer, "expert_act_recompute_blocker", lambda: "frozen quantized expert banks")
    layer._recompute_expert_act = True
    assert layer._quack_active and not layer._quack_recomputes()
    assert not layer.expert_act_recompute_effective() and not _recomputes_expert_act(layer)


def test_the_gate_takes_the_credit_only_where_the_layer_really_drops_the_output(monkeypatch, quack):  # noqa: F811
    layer = _layer(monkeypatch, "hybrid")
    _warm(layer)
    assert layer._quack_active and not _recomputes_expert_act(layer)
    layer.enable_expert_act_recompute()
    assert _recomputes_expert_act(layer)
    layer._quack_recompute = False  # a hybrid layer that would still save y: no credit
    assert layer._quack_active and not _recomputes_expert_act(layer)
    layer._quack_active = False  # the default recompute path drops it again
    assert _recomputes_expert_act(layer)


class _Layer:
    """The gate's view of a layer: the real recompute and quack methods over plain attributes."""

    expert_act_recompute_effective = EPGptOssMoELayer.expert_act_recompute_effective
    enable_expert_act_recompute = EPGptOssMoELayer.enable_expert_act_recompute
    disable_expert_act_recompute = EPGptOssMoELayer.disable_expert_act_recompute
    expert_quack_saved_bytes = EPGptOssMoELayer.expert_quack_saved_bytes

    def __init__(self, *, quack_recompute=True):
        self._recompute_expert_act = False
        self._quack_active = True
        self._quack_recompute = quack_recompute
        self._quack_active_before_recompute = False
        self._expert_kernels_warmed = True
        self.gate_proj_gmm = torch.empty(4, 2880, 2880, dtype=torch.bfloat16, device="meta")

    def expert_act_recompute_blocker(self):
        return None


def _decide(width, rows, layers):
    def plan(ep_config, layers):
        return placement_memory_plan(
            width,
            rows,
            TOTAL,
            0,
            OUTSIDE,
            0,
            fused_head=True,
            lpt=True,
            recompute=all(_recomputes_expert_act(layer) for layer in layers),
            held_bytes=sum(_quack_saved_bytes(layer) for layer in layers),
        )

    trainer = SimpleNamespace(_expert_placement_memory_plan=plan)
    first = plan(None, layers)
    return DistributedTrainerMixin._decide_expert_act_recompute(
        cast(DistributedTrainerMixin, trainer), cast(EPConfig, None), layers, first, first[0]
    )


def test_4096x5_keeps_the_hybrid_path_and_the_recompute_credit_admits_the_point():
    """c2 turned the hybrid path off here. With the rule of this commit the layers stay on quack, the gate holds their
    interleaved weights (2.97 GiB) and still admits with the credit: 121.2 plus 2.97 GiB against the limit of 132.8."""
    layers = [_Layer() for _ in range(24)]
    plan, engage, why = _decide(4096, 5, layers)
    assert engage and why.startswith("ON, auto")
    assert all(layer._recompute_expert_act and layer._quack_active for layer in layers)
    assert plan[1] / GIB == pytest.approx(121.2 + 2.97, abs=0.1) and plan[1] < plan[2]


def test_the_control_arm_at_4096x5_turns_the_hybrid_path_off_as_c2_does():
    layers = [_Layer(quack_recompute=False) for _ in range(24)]
    plan, engage, why = _decide(4096, 5, layers)
    assert engage and why.startswith("ON, auto")
    assert all(layer._recompute_expert_act and not layer._quack_active for layer in layers)
    assert plan[1] / GIB == pytest.approx(121.2, abs=0.1)


def test_8192x2_still_keeps_the_hybrid_path_without_the_recompute():
    layers = [_Layer() for _ in range(24)]
    plan, engage, why = _decide(8192, 2, layers)
    assert engage and why.startswith("off, auto")
    assert all(layer._quack_active and not layer._recompute_expert_act for layer in layers)
    assert plan[1] / GIB == pytest.approx(115.3, abs=0.1)


def test_a_point_the_credit_cannot_admit_gives_everything_back():
    layers = [_Layer() for _ in range(24)]
    _, engage, why = _decide(32768, 1, layers)
    assert not engage and why == "off, auto: the gate refuses this point even with it"
    assert all(layer._quack_active and not layer._recompute_expert_act for layer in layers)


def test_the_switch_reads_one_by_default_and_a_zero_turns_it_off(monkeypatch):
    assert qe.quack_recompute_enabled()
    monkeypatch.setenv(ENV_QR, "0")
    assert not qe.quack_recompute_enabled()
    assert ENV == "HALO_EP_QUACK_GEMM" and ENV_QR == "HALO_EP_QUACK_RECOMPUTE"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
