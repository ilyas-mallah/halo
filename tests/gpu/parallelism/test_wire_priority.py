"""W24: with ``HALO_EP_WIRE_PRIORITY`` set, a dispatch or combine of a warm buffer runs on a stream above the default
priority and returns what the call returned; unset, or on its first call, it runs in place."""

import pytest
import torch

import halo.distributed.expert_parallel.moe_layer.wire_pipeline as wire_module
from halo.distributed.expert_parallel.moe_layer.wire_pipeline import on_wire_stream

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _where(x):
    return torch.cuda.current_stream().priority, x * 2


def test_the_wire_runs_on_a_raised_stream_when_asked(monkeypatch):
    x = torch.ones(8, device="cuda")
    monkeypatch.setattr(wire_module, "WIRE_PRIORITY", 1)
    priority, doubled = on_wire_stream(x, lambda: _where(x), warm=True)
    assert priority == -1
    assert torch.equal(doubled, x * 2)
    assert on_wire_stream(x, lambda: x + 1, warm=True).equal(x + 1)
    assert on_wire_stream(x, lambda: _where(x), warm=False)[0] == 0


def test_the_default_is_the_current_stream(monkeypatch):
    x = torch.ones(8, device="cuda")
    monkeypatch.setattr(wire_module, "WIRE_PRIORITY", 0)
    assert on_wire_stream(x, lambda: _where(x), warm=True)[0] == 0
