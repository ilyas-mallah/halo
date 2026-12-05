#!/usr/bin/env python
"""``HALO_SHARED_EXPERT_AFTER_ROUTED``: on the side-stream overlap path the shared expert is recorded after the routed
branch, so autograd runs its backward first. Values and gradients are byte equal to the stock order; the stream calls
(an event before the routed branch, no ``wait_stream`` on it) and the loud no-op without the overlap are held on stubs
that stand in for CUDA streams, since a CPU run has none."""

from __future__ import annotations

import contextlib
import logging
from types import SimpleNamespace

import pytest
import torch

from halo.distributed.expert_parallel.moe_layer import layer as layer_module
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase

SWITCH = "HALO_SHARED_EXPERT_AFTER_ROUTED"


class _Mark(torch.autograd.Function):
    """Identity that notes when its backward runs."""

    @staticmethod
    def forward(ctx, x, name, log):
        ctx.name, ctx.log = name, log
        return x.clone()

    @staticmethod
    def backward(ctx, grad):
        ctx.log.append(f"backward:{ctx.name}")
        return grad, None, None


class _Stream:
    def __init__(self, name, calls):
        self.name, self._calls = name, calls

    def wait_stream(self, other):
        self._calls.append(f"{self.name}.wait_stream({other.name})")

    def wait_event(self, event):
        self._calls.append(f"{self.name}.wait_event")


class _Event:
    def __init__(self, calls):
        self._calls = calls

    def record(self, stream):
        self._calls.append(f"event.record({stream.name})")


class _Torch:
    """``torch`` for the layer module with ``cuda`` standing in for streams on a CPU run."""

    def __init__(self, cuda):
        self.cuda = cuda

    def __getattr__(self, name):
        return getattr(torch, name)


@pytest.fixture
def fake_cuda(monkeypatch):
    calls: list[str] = []
    streams: dict[str, _Stream] = {}
    running = ["current"]

    def stream_of(name):
        return streams.setdefault(name, _Stream(name, calls))

    @contextlib.contextmanager
    def stream(side):
        running.append(side.name)
        calls.append(f"enter {side.name}")
        try:
            yield
        finally:
            running.pop()

    cuda = SimpleNamespace(
        Stream=lambda device=None: stream_of("side"),
        Event=lambda: _Event(calls),
        current_stream=lambda: stream_of("current"),
        current_device=lambda: 0,
        stream=stream,
    )
    monkeypatch.setattr(layer_module, "torch", _Torch(cuda))
    monkeypatch.setattr(layer_module, "_shared_overlap_streams", {})
    monkeypatch.setattr(layer_module, "_shared_after_routed_announced", False)
    monkeypatch.setattr(layer_module, "_SHARED_OVERLAP_ENABLED", True)
    return SimpleNamespace(calls=calls, running=running)


def _run(cuda=None, *, cuda_input: bool, after_routed: bool, monkeypatch):
    """One forward and backward of the layer's shared-leg method; returns the output, grads and the event log."""
    monkeypatch.setattr(layer_module, "_SHARED_AFTER_ROUTED", after_routed)
    torch.manual_seed(3)
    x = torch.randn(4, 8, requires_grad=True)
    routed_weight = torch.randn(8, 8, requires_grad=True)
    shared_weight = torch.randn(8, 8, requires_grad=True)
    log: list[str] = [] if cuda is None else cuda.calls

    def dispatch(flat, experts, weights, input_dtype):
        log.append("routed")
        return _Mark.apply(x @ routed_weight, "routed", log)

    def shared_fn():
        log.append(f"shared on {cuda.running[-1]}" if cuda is not None else "shared")
        return _Mark.apply(x @ shared_weight, "shared", log)

    layer = SimpleNamespace(_dispatch_compute_combine=dispatch)
    flat = SimpleNamespace(is_cuda=cuda_input, device=SimpleNamespace(index=0))
    if not cuda_input:
        flat = x
    out = EPMoELayerBase._dispatch_compute_combine_shared(layer, flat, None, None, torch.float32, x.shape, shared_fn)
    out.backward(torch.ones_like(out))
    grads = (x.grad, routed_weight.grad, shared_weight.grad)
    return out, grads, list(log)


def _bits(tensor):
    return tensor.detach().contiguous().view(torch.uint8)


@pytest.fixture(autouse=True)
def no_record_stream(monkeypatch):
    """``shared.record_stream(current)`` has no stream to record on a CPU tensor."""
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, stream: None, raising=False)


def test_on_records_the_shared_expert_after_the_routed_branch_and_runs_its_backward_first(fake_cuda, monkeypatch):
    _, _, off = _run(fake_cuda, cuda_input=True, after_routed=False, monkeypatch=monkeypatch)
    fake_cuda.calls.clear()
    _, _, on = _run(fake_cuda, cuda_input=True, after_routed=True, monkeypatch=monkeypatch)

    assert [c for c in off if c.startswith("backward")] == ["backward:routed", "backward:shared"]
    assert [c for c in on if c.startswith("backward")] == ["backward:shared", "backward:routed"]


def test_the_stream_calls_in_both_orders(fake_cuda, monkeypatch):
    _run(fake_cuda, cuda_input=True, after_routed=False, monkeypatch=monkeypatch)
    off = [c for c in fake_cuda.calls if not c.startswith("backward")]
    fake_cuda.calls.clear()
    monkeypatch.setattr(layer_module, "_shared_after_routed_announced", False)
    _run(fake_cuda, cuda_input=True, after_routed=True, monkeypatch=monkeypatch)
    on = [c for c in fake_cuda.calls if not c.startswith("backward")]

    assert off == [
        "side.wait_stream(current)",
        "enter side",
        "shared on side",
        "routed",
        "current.wait_stream(side)",
    ]
    # The side stream waits for the event recorded before the routed branch, never for the routed branch itself.
    assert on == [
        "event.record(current)",
        "routed",
        "side.wait_event",
        "enter side",
        "shared on side",
        "current.wait_stream(side)",
    ]


def test_values_and_gradients_are_byte_equal_in_both_orders_and_on_the_plain_path(fake_cuda, monkeypatch):
    plain = _run(None, cuda_input=False, after_routed=False, monkeypatch=monkeypatch)
    off = _run(fake_cuda, cuda_input=True, after_routed=False, monkeypatch=monkeypatch)
    on = _run(fake_cuda, cuda_input=True, after_routed=True, monkeypatch=monkeypatch)

    for name, (out, grads, _) in {"stock side stream": off, "after routed": on}.items():
        assert torch.equal(_bits(out), _bits(plain[0])), f"{name}: output differs"
        for index, (got, want) in enumerate(zip(grads, plain[1], strict=True)):
            assert torch.equal(_bits(got), _bits(want)), f"{name}: gradient {index} differs"


def test_on_is_loud_once_where_it_changes_the_order(fake_cuda, monkeypatch, caplog):
    with caplog.at_level(logging.WARNING, logger=layer_module.logger.name):
        _run(fake_cuda, cuda_input=True, after_routed=True, monkeypatch=monkeypatch)
        _run(fake_cuda, cuda_input=True, after_routed=True, monkeypatch=monkeypatch)

    messages = [r.getMessage() for r in caplog.records if f"{SWITCH}=1" in r.getMessage()]
    assert len(messages) == 1 and "backward is launched first" in messages[0], messages


def test_on_without_the_side_stream_is_a_loud_no_op(monkeypatch, caplog):
    monkeypatch.setattr(layer_module, "_shared_after_routed_announced", False)
    monkeypatch.setattr(layer_module, "_SHARED_OVERLAP_ENABLED", False)
    with caplog.at_level(logging.WARNING, logger=layer_module.logger.name):
        _, _, on = _run(None, cuda_input=False, after_routed=True, monkeypatch=monkeypatch)
        _, _, off = _run(None, cuda_input=False, after_routed=False, monkeypatch=monkeypatch)

    assert on == off == ["routed", "shared", "backward:shared", "backward:routed"]
    messages = [r.getMessage() for r in caplog.records if f"{SWITCH}=1" in r.getMessage()]
    assert len(messages) == 1 and "changes nothing here" in messages[0], messages


def test_off_is_the_default_and_logs_nothing(monkeypatch, caplog):
    assert layer_module._SHARED_AFTER_ROUTED is False
    monkeypatch.setattr(layer_module, "_shared_after_routed_announced", False)
    with caplog.at_level(logging.WARNING, logger=layer_module.logger.name):
        _run(None, cuda_input=False, after_routed=False, monkeypatch=monkeypatch)
    assert not [r for r in caplog.records if SWITCH in r.getMessage()]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
