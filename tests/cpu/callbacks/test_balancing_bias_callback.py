#!/usr/bin/env python
""":class:`BalancingBiasCallback`: zero-load warning, summary gate, lazy counter.
All-zero counters make the DeepSeek-V3 sign update ``sign(0-0)=0``, a silent no-op every step."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import halo.callbacks.balancing as balancing
from halo.callbacks.balancing import BalancingBiasCallback
from halo.callbacks.moe_metrics import compute_moe_load_metrics


class _Router(torch.nn.Module):
    def __init__(self, counts=None, num_experts=4):
        super().__init__()
        self.balancing_biases = torch.zeros(num_experts)
        self.expert_load_counter = None if counts is None else torch.tensor(counts, dtype=torch.float32)


class _Model(torch.nn.Module):
    def __init__(self, routers):
        super().__init__()
        self.routers = torch.nn.ModuleList(routers)


def _capture_warnings(fn):
    calls: list[str] = []
    orig = balancing.logger.warning
    balancing.logger.warning = lambda msg, *a, **k: calls.append(str(msg))
    try:
        fn()
    finally:
        balancing.logger.warning = orig
    return calls


def _step(callback, model):
    callback.on_step_end(args=None, state=SimpleNamespace(global_step=1), control=None, model=model)


def test_warns_once_on_all_zero_counters_at_first_update():
    model = _Model([_Router(counts=[0, 0, 0, 0])])
    callback = BalancingBiasCallback()
    warnings = _capture_warnings(lambda: _step(callback, model))
    assert any("ZERO" in w for w in warnings), f"no zero-counter warning emitted: {warnings}"
    assert torch.equal(model.routers[0].balancing_biases, torch.zeros(4))
    model.routers[0].expert_load_counter = torch.zeros(4)
    warnings2 = _capture_warnings(lambda: _step(callback, model))
    assert not any("ZERO" in w for w in warnings2), f"zero-counter warning repeated: {warnings2}"


def test_no_warning_with_real_load_and_bias_moves():
    model = _Model([_Router(counts=[10, 0, 0, 0])])
    callback = BalancingBiasCallback(update_rate=1e-3)
    warnings = _capture_warnings(lambda: _step(callback, model))
    assert not any("ZERO" in w for w in warnings), f"spurious zero-counter warning: {warnings}"
    biases = model.routers[0].balancing_biases
    assert biases[0] < 0 < biases[1], "sign update did not move the biases toward balance"


def test_metric_summary_derives_on_the_first_step_and_every_nth():
    """Slot 0 carries the lowest load, so each update raises its bias by one ``update_rate`` step."""
    model = _Model([_Router(counts=[1, 2, 3, 4])])
    callback = BalancingBiasCallback(log_every_n_steps=3)
    derived, slot0_bias = [], []
    for step in range(1, 8):
        model.routers[0].expert_load_counter = torch.tensor([1.0, 2.0, 3.0, 4.0])
        callback.on_step_end(args=None, state=SimpleNamespace(global_step=step), control=None, model=model)
        slot0_bias.append(model.routers[0].balancing_biases[0].item())
        logs: dict = {}
        callback.on_log(args=None, state=None, control=None, logs=logs)
        if "moe/load_cv" in logs:
            derived.append(step)
    assert derived == [1, 3, 6]
    assert slot0_bias == pytest.approx([1e-3 * k for k in range(1, 8)])


def test_a_logged_step_end_reads_nothing_back_and_on_log_reads_the_same_metrics(monkeypatch):
    """The summary stays on its device from ``on_step_end`` to ``on_log``, which is where the host waits for it."""
    model = _Model([_Router(counts=[1, 2, 3, 4]) for _ in range(3)])
    callback = BalancingBiasCallback(log_every_n_steps=1)
    _step(callback, model)
    logs: dict = {}
    callback.on_log(args=None, state=None, control=None, logs=logs)
    first_metrics = dict(logs)
    for router in model.routers:
        router.expert_load_counter = torch.tensor([1.0, 2.0, 3.0, 5.0])
    reads = []
    for name in ("tolist", "item", "__bool__", "__float__"):
        original = getattr(torch.Tensor, name)
        monkeypatch.setattr(
            torch.Tensor, name, lambda self, *a, _o=original, _n=name, **k: (reads.append(_n), _o(self, *a, **k))[1]
        )
    callback.on_step_end(args=None, state=SimpleNamespace(global_step=2), control=None, model=model)
    assert reads == []
    logs = {}
    callback.on_log(args=None, state=None, control=None, logs=logs)
    assert reads == ["tolist"]
    assert set(logs) == set(first_metrics) and logs["moe/load_max"] != first_metrics["moe/load_max"]
    assert logs == compute_moe_load_metrics(torch.tensor([[1.0, 2.0, 3.0, 5.0]] * 3))
    callback.on_log(args=None, state=None, control=None, logs=(again := {}))
    assert again == {}


def _eager_update(biases, counts, rate, exclude_last_slot):
    """The per router loop the update replaces: the bias of each router stepped and its counter left to be zeroed."""
    real = counts[:, :-1] if exclude_last_slot else counts
    update = rate * torch.sign(real.mean(dim=-1, keepdim=True) - real)
    for bias, upd in zip(biases, update, strict=True):
        if exclude_last_slot:
            bias[:-1].add_(upd)
            bias[-1] = balancing._DISCARD_SLOT_BIAS
        else:
            bias.add_(upd)


class _OpNames(torch.utils._python_dispatch.TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.names = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.names.append(func.overloadpacket.__name__)
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("exclude_last_slot", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_the_update_of_every_router_in_one_foreach_equals_the_per_router_loop_bit_for_bit(exclude_last_slot, dtype):
    generator = torch.Generator().manual_seed(11)
    routers, width, steps = 23, 129, 6
    model = _Model([_Router(num_experts=width) for _ in range(routers)])
    for router in model.routers:
        router.balancing_biases = (torch.randn(width, generator=generator) * 1e-2).to(dtype)
        if exclude_last_slot:
            router.balancing_biases[-1] = 7.0  # the step puts the discard bias back, whatever it held
    expected = [router.balancing_biases.clone() for router in model.routers]
    callback = BalancingBiasCallback(update_rate=1e-3, exclude_last_slot=exclude_last_slot)
    for step in range(1, steps + 1):
        counts = (torch.rand(routers, width, generator=generator) * 100).round()
        counts[:, 0] = 0
        for router, row in zip(model.routers, counts, strict=True):
            router.expert_load_counter = row.clone()
        _eager_update(expected, counts, 1e-3, exclude_last_slot)
        with _OpNames() as recorded:
            callback.on_step_end(args=None, state=SimpleNamespace(global_step=step), control=None, model=model)
        for router, bias in zip(model.routers, expected, strict=True):
            assert torch.equal(router.balancing_biases, bias), step
            assert torch.equal(router.expert_load_counter, torch.zeros(width))
        names = recorded.names
        assert names.count("_foreach_add_") == 1 and names.count("_foreach_zero_") == 1
        assert names.count("_foreach_copy_") == int(exclude_last_slot)
        assert "zero_" not in names and "fill_" not in names
        # What is left of the per router ops is the run totals' add, one a router from the second step.
        assert names.count("add_") == (routers if step > 1 else 0)


def test_missing_counter_is_created_at_the_bias_width():
    router = _Router(counts=None, num_experts=5)
    _step(BalancingBiasCallback(), _Model([router]))
    assert router.expert_load_counter.dtype == torch.float32
    assert torch.equal(router.expert_load_counter, torch.zeros(5))
    assert torch.equal(router.balancing_biases, torch.zeros(5))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
