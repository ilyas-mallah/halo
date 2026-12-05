"""``HALO_EP_RECOMPUTE_EXPERT_ACT`` on two Gloo ranks with the expert placement fitted and applied mid run: the loss,
the input gradient, every expert and router gradient and the optimizer state equal, bit for bit, those of the stock
layer on the same placement."""

from __future__ import annotations

import copy
from unittest.mock import patch

import pytest
import torch
from torch.multiprocessing.spawn import spawn

from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.kernels.grouped_mm import grouped_mm
from tests.common.glu_down_recompute_reference import loop_grouped_mm
from tests.cpu.parallelism.test_ep_expert_placement_training import (
    WARMUP,
    _block,
    _gather,
    _layer,
    _Trainer,
    _worker,
)
from tests.cpu.parallelism.test_ep_vs_reference_equivalence_cpu import E

KNOB = "HALO_EP_RECOMPUTE_EXPERT_ACT"


def _function_grouped_mm(_self, x, weights, *, offs, lowp=True):
    """The production ``grouped_mm`` Function over :func:`loop_grouped_mm`, as the worker's autograd loop is not it."""
    return grouped_mm(x, weights, offs=offs)


def _assert_equal_experts(a: _Trainer, b: _Trainer, *, state: bool = False) -> None:
    """Both layers hold the same placement, so the banks compare slot for slot."""
    for (name, p), (_, q) in zip(a.layer.expert_named_params(), b.layer.expert_named_params(), strict=True):
        if state:
            for key, value in a.optimizer.state[p].items():
                other = b.optimizer.state[q][key]
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(_gather(value), _gather(other), rtol=0, atol=0, msg=f"{name}.{key}")
                else:
                    assert value == other, (name, key)
        else:
            assert p.grad is not None and q.grad is not None, name
            torch.testing.assert_close(_gather(p.grad), _gather(q.grad), rtol=0, atol=0, msg=name)


def _trainer(block, knob: str) -> _Trainer:
    with patch.dict("os.environ", {KNOB: knob, "HALO_EP_FOLD_EXPERT_BIAS": "1"}):
        return _Trainer(_layer(block, WARMUP))


def _same_step(directory):
    block = _block(torch.float32)
    stock, recomputed = _trainer(copy.deepcopy(block), "0"), _trainer(block, "1")
    assert recomputed.layer._recompute_expert_act and not stock.layer._recompute_expert_act
    with (
        patch("torch.nn.functional.grouped_mm", loop_grouped_mm),
        patch.object(EPGptOssMoELayer, "_grouped_mm", _function_grouped_mm),
    ):
        for step in range(WARMUP + 3):
            expected, dx = stock.step(step, 0)
            actual, dy = recomputed.step(step, 0)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=f"loss at step {step + 1}")
            torch.testing.assert_close(dy, dx, rtol=0, atol=0)
            _assert_equal_experts(stock, recomputed)
            for (name, p), (_, q) in zip(
                stock.layer.get_submodule("router").named_parameters(),
                recomputed.layer.get_submodule("router").named_parameters(),
                strict=True,
            ):
                torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0, msg=name)
            stock.update()
            recomputed.update()
            if step >= WARMUP:
                assert stock.layer._placement is not None and recomputed.layer._placement is not None
                ids = torch.arange(E)
                assert torch.equal(stock.layer._placement.slot_ids(ids), recomputed.layer._placement.slot_ids(ids))
    _assert_equal_experts(stock, recomputed, state=True)


def test_recomputed_activation_trains_bit_for_bit_under_placement(tmp_path):
    spawn(_worker, args=(tmp_path / "rendezvous", _same_step), nprocs=2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
