#!/usr/bin/env python
"""``HALO_ASYNC_HOOK_REDUCE``: the router and replicated-parameter hook launches its all-reduce asynchronously and the
sweep finishes it, with gradients and parameters byte equal to the blocking hook on a real 2-rank gloo group; the switch,
the order of the waits, the sweep's drain and the eager fallback are held on stubs."""

from __future__ import annotations

import logging
import os
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

import halo.distributed.grad_reduce as grad_reduce
from halo.distributed.expert_parallel.moe_layer.grad_sync import (
    EPGradSyncMixin,
    build_async_accumulate_guard,
    build_dp_average_grad_hook,
)
from halo.distributed.grad_reduce import finish_async_grad_reduces, reduce_grad, reduce_grad_async
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from tests.common.gloo import run_gloo_ranks

SWITCH = "HALO_ASYNC_HOOK_REDUCE"
WORLD_SIZE = 2
_LAYER_GS = "halo.distributed.expert_parallel.moe_layer.grad_sync"
_TRAINER_GS = "halo.trainers.parallelism.grad_sync"


def _ep(fp32: bool = False) -> SimpleNamespace:
    return SimpleNamespace(stage_world_size=WORLD_SIZE, dp_scope_group=None, fp32_grad_reduce=fp32)


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().contiguous().view(torch.uint8)


class _Trunk(nn.Module):
    """A bf16 shared-expert-like block, an fp32 router and a block the hook leaves alone."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(7)
        self.up = nn.Linear(8, 16, bias=False).bfloat16()
        self.down = nn.Linear(16, 8, bias=False).bfloat16()
        self.router = nn.Linear(8, 4, bias=False)
        self.local = nn.Linear(8, 8, bias=False)

    def forward(self, x):
        h = self.down(torch.relu(self.up(x.bfloat16()))).float()
        return self.router(h).square().sum() + self.local(x).square().sum()

    def hooked(self):
        return [*self.up.parameters(), *self.down.parameters(), *self.router.parameters()]


def _arm(rank: int, switch: str | None, fp32: bool, backwards: int):
    """Train one step of the trunk with the hooks of ``switch`` and return the model and the in-flight count."""
    if switch is None:
        os.environ.pop(SWITCH, None)
    else:
        os.environ[SWITCH] = switch
    model = _Trunk()
    hook = build_dp_average_grad_hook(_ep(fp32))
    guard = switch == "1"
    for param in model.hooked():
        if guard:
            param.register_hook(build_async_accumulate_guard(param))
        param.register_post_accumulate_grad_hook(hook)
    inflight = 0
    for micro in range(backwards):
        x = torch.randn(5, 8, generator=torch.manual_seed(100 * rank + micro))
        model(x).backward()
        inflight = max(inflight, len(grad_reduce._pending))
    return model, inflight


def _one_step(model: _Trunk) -> None:
    torch.optim.AdamW(model.parameters(), lr=1e-2).step()


def _worker(rank: int, tmp: str) -> None:
    failures: list[str] = []
    with patch(f"{_LAYER_GS}.should_sync_gradients", return_value=True):
        for fp32 in (False, True):
            for backwards in (1, 2):
                stock, stock_inflight = _arm(rank, None, fp32, backwards)
                fast, fast_inflight = _arm(rank, "1", fp32, backwards)
                tag = f"fp32={fp32} backwards={backwards}"
                if stock_inflight != 0:
                    failures.append(f"{tag}: the switch off left {stock_inflight} reduces in flight")
                # One backward leaves every hooked gradient pending; a second finishes the first's before accumulating.
                if backwards == 1 and fast_inflight != len(fast.hooked()):
                    failures.append(f"{tag}: {fast_inflight} reduces in flight, expected {len(fast.hooked())}")
                finished = finish_async_grad_reduces()
                if finished != len(fast.hooked()):
                    failures.append(f"{tag}: finished {finished} reduces, expected {len(fast.hooked())}")
                if grad_reduce._pending:
                    failures.append(f"{tag}: reduces left pending after the finish")
                for (name, a), (_, b) in zip(stock.named_parameters(), fast.named_parameters(), strict=True):
                    if not torch.equal(_bits(a.grad), _bits(b.grad)):
                        failures.append(f"{tag}: grad of {name} differs")
                _one_step(stock)
                _one_step(fast)
                for (name, a), (_, b) in zip(stock.named_parameters(), fast.named_parameters(), strict=True):
                    if not torch.equal(_bits(a), _bits(b)):
                        failures.append(f"{tag}: parameter {name} differs after a step")

    # reduce_grad_async against reduce_grad on the cases the hooks do not reach: a non contiguous gradient, fp32 upcast.
    for fp32 in (False, True):
        for dtype in (torch.bfloat16, torch.float32):
            base = torch.randn(6, 4, generator=torch.manual_seed(31 + rank)).to(dtype)
            for make in (lambda t: t.clone(), lambda t: t.t().clone().t()):
                want, got = make(base), make(base)
                reduce_grad(want, op=dist.ReduceOp.SUM, divisor=WORLD_SIZE, fp32=fp32)
                reduce_grad_async(got, op=dist.ReduceOp.SUM, divisor=WORLD_SIZE, fp32=fp32)
                finish_async_grad_reduces()
                if not torch.equal(_bits(want), _bits(got)) or got.stride() != want.stride():
                    failures.append(f"reduce_grad_async {dtype} fp32={fp32} contiguous={got.is_contiguous()} differs")

    # A launch that raises: logged, latched, reduced eagerly with the same values, and every later call eager.
    real = dist.all_reduce
    launches: list[bool] = []

    def refusing(*args, async_op=False, **kwargs):
        launches.append(async_op)
        if async_op:
            raise RuntimeError("no async here")
        return real(*args, **kwargs)

    base = torch.randn(4, 4, generator=torch.manual_seed(5 + rank))
    want, first, second = base.clone(), base.clone(), base.clone()
    reduce_grad(want, divisor=WORLD_SIZE)
    with patch.object(dist, "all_reduce", refusing):
        reduce_grad_async(first, divisor=WORLD_SIZE)
        reduce_grad_async(second, divisor=WORLD_SIZE)
    if grad_reduce._pending or finish_async_grad_reduces() != 0:
        failures.append("a failed launch left a reduce pending")
    if not (torch.equal(want, first) and torch.equal(want, second)):
        failures.append("the eager fallback changed the reduced values")
    if launches != [True, False, False] or not grad_reduce._async_failed:
        failures.append(f"fallback sequence {launches}, latched={grad_reduce._async_failed}")

    result = "PASS" if not failures else "FAIL: " + "; ".join(failures)
    if rank == 0:
        with open(tmp, "w") as fh:
            fh.write(result)


def test_async_hook_reduce_is_byte_equal_to_the_blocking_hook(tmp_path):
    out = str(tmp_path / "result.txt")
    run_gloo_ranks(_worker, WORLD_SIZE, out)
    with open(out) as fh:
        result = fh.read()
    assert result == "PASS", result


class _StubWork:
    def __init__(self, waited: list):
        self._waited = waited

    def wait(self):
        self._waited.append(self)


@pytest.fixture
def stub_collective(monkeypatch):
    """One process: an all-reduce doubles the buffer (two equal ranks) and returns a work that records its wait."""
    monkeypatch.setattr(grad_reduce, "_pending", {})
    monkeypatch.setattr(grad_reduce, "_async_failed", False)
    monkeypatch.setattr(grad_reduce, "_announced", False)
    waited: list = []
    launched: list = []

    def all_reduce(buf, op=None, group=None, async_op=False):
        buf.mul_(2)
        launched.append(buf)
        assert async_op, "the asynchronous path launched a blocking collective"
        return _StubWork(waited)

    monkeypatch.setattr(grad_reduce.dist, "all_reduce", all_reduce)
    monkeypatch.delenv(SWITCH, raising=False)
    return SimpleNamespace(waited=waited, launched=launched)


def test_the_divide_and_the_wait_come_at_the_finish_in_launch_order(stub_collective):
    grads = [torch.full((3,), float(index + 1)) for index in range(3)]
    for grad in grads:
        reduce_grad_async(grad, divisor=2)

    assert stub_collective.waited == []
    assert [grad.tolist()[0] for grad in grads] == [2.0, 4.0, 6.0], "launched but not yet divided"

    assert finish_async_grad_reduces() == 3
    assert [grad.tolist()[0] for grad in grads] == [1.0, 2.0, 3.0]
    assert len(stub_collective.waited) == 3
    assert finish_async_grad_reduces() == 0


def test_a_second_reduce_of_a_pending_gradient_finishes_the_first(stub_collective):
    grad = torch.ones(2)
    reduce_grad_async(grad, divisor=2)
    reduce_grad_async(grad, divisor=2)

    # The first finished (2 / 2 = 1) before the second launched, as two blocking reduces would.
    assert len(stub_collective.waited) == 1 and grad.tolist() == [2.0, 2.0]
    finish_async_grad_reduces()
    assert grad.tolist() == [1.0, 1.0]


def test_the_accumulate_guard_finishes_only_a_gradient_in_flight(stub_collective):
    param = nn.Parameter(torch.zeros(2))
    param.grad = torch.ones(2)
    guard = build_async_accumulate_guard(param)

    guard(torch.zeros(2))
    assert stub_collective.waited == []

    reduce_grad_async(param.grad, divisor=2)
    guard(torch.zeros(2))
    assert len(stub_collective.waited) == 1 and param.grad.tolist() == [1.0, 1.0]
    assert not grad_reduce._pending


def test_the_switch_picks_the_hook_path_and_defaults_off(monkeypatch, caplog):
    calls: list[str] = []
    param = nn.Parameter(torch.zeros(2))
    param.grad = torch.ones(2)
    monkeypatch.setattr(grad_reduce, "_announced", False)
    with (
        patch(f"{_LAYER_GS}.should_sync_gradients", return_value=True),
        patch(f"{_LAYER_GS}.reduce_grad", lambda grad, **kwargs: calls.append("blocking")),
        patch(f"{_LAYER_GS}.reduce_grad_async", lambda grad, **kwargs: calls.append("async")),
        caplog.at_level(logging.WARNING, logger=grad_reduce.logger.name),
    ):
        monkeypatch.delenv(SWITCH, raising=False)
        build_dp_average_grad_hook(_ep())(param)
        monkeypatch.setenv(SWITCH, "0")
        build_dp_average_grad_hook(_ep())(param)
        assert calls == ["blocking", "blocking"]
        assert not [r for r in caplog.records if f"{SWITCH}=1" in r.getMessage()]

        monkeypatch.setenv(SWITCH, "1")
        build_dp_average_grad_hook(_ep())(param)
        build_dp_average_grad_hook(_ep())(param)
    assert calls[2:] == ["async", "async"]
    assert len([r for r in caplog.records if f"{SWITCH}=1" in r.getMessage()]) == 1, "one warning a process"


def test_a_launch_that_raises_is_loud_once_and_reduces_eagerly(monkeypatch, caplog):
    monkeypatch.setattr(grad_reduce, "_pending", {})
    monkeypatch.setattr(grad_reduce, "_async_failed", False)
    eager: list[bool] = []

    def all_reduce(buf, op=None, group=None, async_op=False):
        if async_op:
            raise RuntimeError("no async here")
        eager.append(True)
        buf.mul_(2)

    monkeypatch.setattr(grad_reduce.dist, "all_reduce", all_reduce)
    grads = [torch.ones(2), torch.ones(2)]
    with caplog.at_level(logging.ERROR, logger=grad_reduce.logger.name):
        for grad in grads:
            reduce_grad_async(grad, divisor=2)

    assert eager == [True, True] and [grad.tolist() for grad in grads] == [[1.0, 1.0]] * 2
    assert not grad_reduce._pending and grad_reduce._async_failed
    assert len([r for r in caplog.records if "failed to launch" in r.getMessage()]) == 1


def test_hooks_register_the_guard_only_when_the_switch_is_on(monkeypatch):
    layer = SimpleNamespace(
        ep_config=SimpleNamespace(**{**vars(_ep()), "uses_backward_grad_hooks": True, "has_grad_sync_peers": True}),
        _grad_sync_hooks=[],
        _dp_averaged_named_params=lambda: [("weight", nn.Parameter(torch.zeros(2)))],
    )
    layer._hook_dp_averaged_params = MethodType(EPGradSyncMixin._hook_dp_averaged_params, layer)
    monkeypatch.delenv(SWITCH, raising=False)
    assert layer._hook_dp_averaged_params() == 1 and len(layer._grad_sync_hooks) == 1

    layer._grad_sync_hooks.clear()
    monkeypatch.setenv(SWITCH, "1")
    assert layer._hook_dp_averaged_params() == 1 and len(layer._grad_sync_hooks) == 2


def test_the_sweep_finishes_the_reduces_before_it_reads_the_expert_config():
    order: list[str] = []
    host = SimpleNamespace(
        _ep_config=SimpleNamespace(runs_post_backward_sweep=False),
        state=SimpleNamespace(global_step=1),
    )

    def require_ep_config(config):
        order.append("config")
        return config

    with (
        patch(f"{_TRAINER_GS}.finish_async_grad_reduces", lambda: order.append("finish") or 0),
        patch(f"{_TRAINER_GS}.require_ep_config", require_ep_config),
    ):
        DistributedTrainerMixin._run_deferred_grad_sweep(host)
    assert order == ["finish", "config"]


def test_nothing_is_in_flight_with_the_switch_off(monkeypatch):
    monkeypatch.setattr(grad_reduce, "_pending", {})
    monkeypatch.delenv(SWITCH, raising=False)
    assert not grad_reduce.async_hook_reduce_enabled()
    assert finish_async_grad_reduces() == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
