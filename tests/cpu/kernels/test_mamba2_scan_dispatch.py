#!/usr/bin/env python
"""Where the Mamba scan leaves FLA: on a Hopper GPU under Triton 3.4.0 up to 3.7.1, where FLA's gated backward raises, it
runs on the einsum pipeline instead, and that path keeps the fused scan's contract."""

import pytest
import torch

import halo.kernels.mamba2_scan as mamba2_scan_module
from halo.kernels.mamba2_scan import fla_refuses_gated_backward, mamba2_scan
from tests.common.mamba2_reference import discretized_dt, mamba2_reference
from tests.common.numerics import fro_rel_err

_HEADS, _GROUPS, _HEAD_DIM, _STATE = 4, 2, 8, 6
_LIMIT = (0.0, float("inf"))
_BAR = 1e-4


@pytest.fixture(autouse=True)
def fresh_decisions():
    fla_refuses_gated_backward.cache_clear()
    yield
    fla_refuses_gated_backward.cache_clear()


@pytest.mark.parametrize(
    ("capability", "name", "triton_version", "refused"),
    [
        (9, "NVIDIA H100 80GB HBM3", "3.6.0", True),
        (9, "NVIDIA H200", "3.4.0", True),
        (9, "NVIDIA H100 80GB HBM3", "3.7.0", True),
        (9, "NVIDIA H100 80GB HBM3", "3.7.1", False),
        (9, "NVIDIA H100 80GB HBM3", "3.3.1", False),
        (8, "NVIDIA H20", "3.6.0", True),
        (8, "NVIDIA A100-SXM4-80GB", "3.6.0", False),
        (8, "NVIDIA GeForce RTX 3070 Ti", "3.6.0", False),
        (10, "NVIDIA B200", "3.6.0", False),
        (12, "NVIDIA RTX PRO 6000 Blackwell", "3.6.0", False),
    ],
)
def test_the_scan_leaves_fla_where_its_backward_is_refused(monkeypatch, capability, name, triton_version, refused):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (capability, 0))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: name)
    monkeypatch.setattr(mamba2_scan_module.triton, "__version__", triton_version)
    assert fla_refuses_gated_backward(torch.device("cuda", 0)) is refused


def test_the_cpu_is_never_refused():
    assert fla_refuses_gated_backward(torch.device("cpu")) is False


def _inputs(batch, length, documents, carried):
    generator = torch.Generator().manual_seed(7)

    def normal(*shape):
        return torch.randn(*shape, generator=generator)

    values = {
        "hidden_states": normal(batch, length, _HEADS, _HEAD_DIM),
        "dt": 0.1 * normal(batch, length, _HEADS),
        "A": -torch.arange(1, _HEADS + 1, dtype=torch.float32),
        "B": normal(batch, length, _GROUPS, _STATE),
        "C": normal(batch, length, _GROUPS, _STATE),
        "D": 1 + 0.1 * normal(_HEADS),
        "dt_bias": 0.3 + 0.1 * normal(_HEADS),
    }
    sequences = len(documents) - 1 if documents else batch
    start = 0.5 * normal(sequences, _HEADS, _HEAD_DIM, _STATE) if carried else None
    return values, start


def _scan_through_einsum(monkeypatch, values, start, cu_seqlens):
    def refuse(*args, **kwargs):
        raise AssertionError("FLA's kernel ran where its backward is refused")

    monkeypatch.setattr(mamba2_scan_module, "fla_refuses_gated_backward", lambda device: True)
    monkeypatch.setattr(mamba2_scan_module, "chunk_simple_gla", refuse)
    leaves = {name: tensor.clone().requires_grad_() for name, tensor in values.items()}
    offsets = {} if cu_seqlens is None else {"cu_seqlens": cu_seqlens, "cu_seqlens_cpu": cu_seqlens}
    output, state = mamba2_scan(
        leaves["hidden_states"],
        leaves["dt"],
        leaves["A"],
        leaves["B"],
        leaves["C"],
        leaves["D"],
        leaves["dt_bias"],
        True,
        _LIMIT,
        initial_states=start,
        return_final_states=True,
        **offsets,
    )
    (output.sum() + state.sum()).backward()
    return output.detach().double(), state.detach().double(), leaves


@pytest.mark.parametrize(
    ("batch", "length", "documents", "carried"),
    [
        (2, 40, None, False),
        (2, 40, None, True),
        (2, 30, (0, 12, 30, 45, 60), False),
        (2, 30, (0, 12, 30, 45, 60), True),
    ],
    ids=["rows", "rows_carrying_a_state", "documents", "documents_carrying_a_state"],
)
def test_the_einsum_path_keeps_the_scans_contract(monkeypatch, batch, length, documents, carried):
    values, start = _inputs(batch, length, documents, carried)
    cu_seqlens = None if documents is None else torch.tensor(documents)
    output, state, leaves = _scan_through_einsum(monkeypatch, values, start, cu_seqlens)

    wide = {name: tensor.double() for name, tensor in values.items()}
    step = discretized_dt(wide["dt"], wide["dt_bias"], True, _LIMIT)
    reference_output, reference_state = mamba2_reference(
        wide["hidden_states"],
        step,
        wide["A"],
        wide["B"],
        wide["C"],
        wide["D"],
        None if start is None else start.double(),
        cu_seqlens,
    )
    assert fro_rel_err(output, reference_output) < _BAR
    assert fro_rel_err(state, reference_state) < _BAR
    assert all(leaf.grad is not None and torch.isfinite(leaf.grad).all() for leaf in leaves.values())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
