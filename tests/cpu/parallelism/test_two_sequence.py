#!/usr/bin/env python
"""W21, the two sequence pipeline. Cut into halves whose layers interleave, a Nemotron-H backbone returns the hidden state
and the gradients of the single batch forward, on two gloo ranks whose tokens cross a real all-to-all, with and without
checkpointed layers. With the switch off the forward is the class's own; a call the plan cannot split says why and runs
as one batch."""

from __future__ import annotations

import datetime
import logging
import os

import pytest
import torch
import torch.distributed as dist
from torch.utils._python_dispatch import TorchDispatchMode

from halo.distributed.expert_parallel import two_sequence
from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.deepep.capacity import bump_forward_generation
from halo.distributed.expert_parallel.deepep.lanes import current_lane, lane_scope
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.models.families.nemotron_h import forward_row_groups
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.introspection.module_tree import hidden_state_backbone
from tests.common.gloo import run_gloo_ranks
from tests.common.gloo_deepep import GlooElasticBuffer, install_gloo_deepep
from tests.common.models import TINY_NEMOTRON_H_CONFIG
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

SEQ = 16
# float32: the halves run smaller matrices, so a sum may land in another order (measured worst 3.6e-7, the hidden state
# bit for bit). Relative to the largest entry.
RELATIVE_BAND = 2e-6
GLOO_TIMEOUT = datetime.timedelta(seconds=300)


def _build(ep_size: int, switch: bool, checkpointed: tuple[int, ...] = ()):
    torch.manual_seed(7)
    model = tiny_family_model(TINY_MOE_FAMILIES["nemotron_h"])
    if ep_size > 1:
        config = EPConfig(
            ep_size,
            stage_world_size=ep_size,
            nvlink_domain_size=ep_size,
            use_grouped_gemm=False,
            experts_fsdp_managed=True,
        )
        with pytest.MonkeyPatch.context() as patch:
            patch.setenv("HALO_W21", "1" if switch else "0")
            apply_ep_layers(model, config)
    backbone = hidden_state_backbone(model)
    if checkpointed:
        enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
        for index, layer in enumerate(backbone.layers):
            layer.gradient_checkpointing = index in checkpointed
    model.train()
    return model, backbone


def _step(model, backbone, ids, cotangent, **forward_kwargs):
    model.zero_grad(set_to_none=True)
    bump_forward_generation()
    hidden = backbone(input_ids=ids, **forward_kwargs).last_hidden_state
    (hidden * cotangent).sum().backward()
    grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
    return hidden.detach().clone(), grads


def _assert_close(got, want, label):
    scale = want.abs().max().clamp_min(1e-30)
    error = ((got - want).abs().max() / scale).item()
    assert error <= RELATIVE_BAND, f"{label}: relative error {error:.3e} over the {RELATIVE_BAND:.0e} band"


def _assert_same_step(first, second, label):
    assert first[1].keys() == second[1].keys(), f"{label}: gradients on different parameters"
    _assert_close(first[0], second[0], f"{label} hidden state")
    for name in first[1]:
        _assert_close(first[1][name], second[1][name], f"{label} grad {name}")


def _data(rows: int, rank: int):
    g = torch.Generator().manual_seed(100 + rank)
    ids = torch.randint(0, TINY_NEMOTRON_H_CONFIG["vocab_size"], (rows, SEQ), generator=g)
    cot = torch.randn((rows, SEQ, TINY_NEMOTRON_H_CONFIG["hidden_size"]), generator=g)
    return ids, cot


# ---------------------------------------------------------------- the plan, from shape and topology


def test_the_larger_half_goes_first():
    assert [two_sequence.split_rows(n) for n in (2, 3, 6, 11, 32)] == [(1, 1), (2, 1), (3, 3), (6, 5), (16, 16)]


GOOD = {"rows": 6, "ep_size": 8, "legacy_backend": False, "training": True}


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"rows": 1}, "nothing to cut"),
        ({"ep_size": 1}, "no all-to-all"),
        ({"legacy_backend": True}, "legacy DeepEP buffer"),
        ({"training": False}, "not a training forward"),
        ({"extras": ("the call asks for a cache",)}, "asks for a cache"),
        ({"free_bytes": 1 << 20, "lane_bytes": 1 << 30}, "free"),
    ],
)
def test_each_refusal_names_its_reason(change, reason):
    reasons = two_sequence.two_sequence_refusals(**{**GOOD, **change})
    assert len(reasons) == 1 and reason in reasons[0], reasons


def test_a_batch_the_topology_and_memory_allow_has_no_refusal():
    assert two_sequence.two_sequence_refusals(**GOOD, free_bytes=8 << 30, lane_bytes=1 << 30) == []


def test_the_hold_refuses_until_released():
    two_sequence.hold_two_sequence()
    try:
        assert "held" in two_sequence.two_sequence_refusals(**GOOD)[0]
    finally:
        two_sequence.release_two_sequence()
    assert two_sequence.two_sequence_refusals(**GOOD) == []


def test_a_lane_buffer_is_the_elastic_arena_formula_at_its_headroom():
    # 8 ranks x 24,576 tokens x (2 x 2,816 wire columns + 4 x 6 top-k) x the arena's 1.5 headroom.
    assert two_sequence.lane_buffer_bytes(24_576, 8, 2_816, 6) == int(8 * 24_576 * (2 * 2_816 + 24) * 1.5)


def test_a_call_with_a_tensor_input_is_refused_and_one_with_flags_is_not():
    ids = torch.zeros((2, 4), dtype=torch.long)
    refused = two_sequence._call_extras(ids, None, None, None, False, {"seq_idx": ids})
    assert len(refused) == 1 and "seq_idx" in refused[0]
    assert two_sequence._call_extras(ids, None, None, None, False, {"output_router_logits": False, "scale": 2.0}) == ()
    assert two_sequence._call_extras(ids, None, None, None, True, {})[0].startswith("the call asks for a cache")


def test_the_lane_scope_selects_the_lane_and_leaves_it():
    assert current_lane() == 0
    with lane_scope(1):
        assert current_lane() == 1
    assert current_lane() == 0


# ---------------------------------------------------------------- the schedule on one process, no wire


class _Serial:
    """Lanes with no streams: the interleave and nothing else."""

    def __init__(self):
        self.order = []

    def begin(self, hidden):
        return list(hidden)

    def prepare_layer(self, layer):
        pass

    def lane(self, index):
        self.order.append(index)
        return lane_scope(index)

    def end(self, hidden):
        return hidden


@pytest.mark.parametrize("checkpointed", [(), (1, 3)], ids=["kept", "checkpointed"])
@pytest.mark.parametrize("rows", [2, 3], ids=["even", "uneven"])
def test_the_interleaved_forward_is_the_single_batch_forward(rows, checkpointed):
    model, backbone = _build(1, False, checkpointed)
    ids, cot = _data(rows, 0)
    want = _step(model, backbone, ids, cot)

    schedule = _Serial()
    halves = two_sequence.split_rows(rows)

    def two_halves(*, input_ids, **_):
        return forward_row_groups(backbone, halves, schedule, input_ids)

    original = backbone.forward
    backbone.forward = two_halves
    try:
        got = _step(model, backbone, ids, cot)
    finally:
        backbone.forward = original
    _assert_same_step(got, want, f"rows {rows}")
    assert schedule.order == [0, 1] * len(backbone.layers)


# ---------------------------------------------------------------- the pipeline on two gloo ranks


class _OpTrace(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops.append(str(func))
        return func(*args, **(kwargs or {}))


def _pipeline_worker(rank: int):
    os.environ.pop("HALO_W21", None)
    two_sequence.outcomes.clear()
    assert dist.get_world_size() == 2
    with pytest.MonkeyPatch.context() as patch:
        install_gloo_deepep(patch)
        cases = {"kept": (), "checkpointed": (1, 3, 5)}
        for name, checkpointed in cases.items():
            for rows in (2, 3):
                model, backbone = _build(2, True, checkpointed)
                ids, cot = _data(rows, rank)
                two_sequence.hold_two_sequence()
                want = _step(model, backbone, ids, cot)
                two_sequence.release_two_sequence()
                before = {id(b): b.dispatches for b in GlooElasticBuffer.created}
                got = _step(model, backbone, ids, cot)
                _assert_same_step(got, want, f"{name} rows {rows} rank {rank}")
                assert two_sequence.outcomes.get("applied", 0) >= 1, two_sequence.outcomes
                # Each lane dispatched through a buffer of its own.
                carried = [b for b in GlooElasticBuffer.created if b.dispatches > before.get(id(b), 0)]
                assert len(carried) == 2, f"{name} rows {rows}: {len(carried)} buffers carried the wire"
                two_sequence.outcomes.clear()

        # One sequence: loud fallback, the single batch result.
        model, backbone = _build(2, True)
        ids, cot = _data(1, rank)
        two_sequence.hold_two_sequence()
        want = _step(model, backbone, ids, cot)
        two_sequence.release_two_sequence()
        got = _step(model, backbone, ids, cot)
        _assert_same_step(got, want, "one sequence")
        assert any("nothing to cut" in key for key in two_sequence.outcomes), two_sequence.outcomes

        # Ranks holding different row counts agree to fall back, with no rank left in a collective its peers skipped.
        two_sequence.outcomes.clear()
        ids, cot = _data(2 + 2 * rank, rank)
        _step(model, backbone, ids, cot)
        assert any("ranks hold between 2 and 4" in key for key in two_sequence.outcomes), two_sequence.outcomes
    dist.barrier()


def test_two_gloo_ranks_run_the_pipeline_as_the_single_batch_does():
    run_gloo_ranks(_pipeline_worker, 2, pg_timeout=GLOO_TIMEOUT)


# ---------------------------------------------------------------- the switch off


def _off_worker(rank: int):
    os.environ.pop("HALO_W21", None)
    with pytest.MonkeyPatch.context() as patch:
        install_gloo_deepep(patch)
        model, backbone = _build(2, False)
        ids, cot = _data(2, rank)
        assert "forward" not in vars(backbone), "the switch is off and the backbone's forward is wrapped"

        def trace(call):
            bump_forward_generation()
            with _OpTrace() as recorded:
                call()
            return recorded.ops

        def step_of(forward):
            model.zero_grad(set_to_none=True)
            (forward(input_ids=ids).last_hidden_state * cot).sum().backward()

        step_of(backbone)  # the layers' first call warms their kernels, which no later call repeats
        installed = trace(lambda: step_of(backbone))
        stock = trace(lambda: step_of(lambda **kw: type(backbone).forward(backbone, **kw)))
        assert installed == stock and installed, "the step's op trace moved with the switch off"
        assert not two_sequence.outcomes
    dist.barrier()


def test_with_the_switch_off_the_step_trace_is_the_stock_forwards():
    run_gloo_ranks(_off_worker, 2, pg_timeout=GLOO_TIMEOUT)


def test_a_refusal_is_logged_once(caplog):
    two_sequence.outcomes.clear()
    two_sequence._warned.clear()
    model, backbone = _build(1, False)
    two_sequence.install_two_sequence(model)
    ids, cot = _data(2, 0)
    with caplog.at_level(logging.WARNING, logger=two_sequence.logger.name):
        for _ in range(3):
            _step(model, backbone, ids, cot)
    warnings = [r for r in caplog.records if "runs as one batch" in r.getMessage()]
    assert len(warnings) == 1 and "no EP layer" in warnings[0].getMessage(), [r.getMessage() for r in caplog.records]
    assert sum(two_sequence.outcomes.values()) == 3


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
