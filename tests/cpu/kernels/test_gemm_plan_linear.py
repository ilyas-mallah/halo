#!/usr/bin/env python
"""The projection level: a table the run cannot vouch for leaves every number exactly as ``nn.Linear`` left it,
and the conversions the installer makes touch the parameters a model already holds."""

from dataclasses import replace
from typing import Any, cast

import pytest
import torch
import torch.nn as nn

from halo.kernels import cublaslt_gemm, gemm_plan_linear, gemm_plans
from halo.kernels.gemm_plan_linear import PlanLinear, configure
from halo.model_loading.gemm_plan_decoder import install_qwen3_gemm_plans


def _fingerprint(**overrides) -> gemm_plans.DeviceFingerprint:
    base = gemm_plans.DeviceFingerprint(
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda,
        cublaslt_version=130000,
        device_name="NVIDIA H200",
        capability=(9, 0),
        sm_count=132,
        dtype="bfloat16",
        workspace_bytes=33554432,
    )
    return replace(base, **overrides)


def _usable_table(calls_per_step: int = 36) -> gemm_plans.PlanTable:
    key = gemm_plans.plan_key("N", "T", 8, 4, 4)
    entry = gemm_plans.PlanEntry(
        key=key,
        algo=tuple(range(1, 9)),
        us=10.0,
        stock_us=12.0,
        max_rel_err=1e-4,
        calls_per_step=calls_per_step,
    )
    return gemm_plans.PlanTable(entries={key: entry}, fingerprint=_fingerprint(), usable=True, reason="")


class _Attention(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)


class _Mlp(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, hidden, bias=False)
        self.up_proj = nn.Linear(hidden, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, hidden, bias=False)


class _Layer(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.self_attn = _Attention(hidden)
        self.mlp = _Mlp(hidden)


class _Model(nn.Module):
    """Qwen3's projection names on a two-layer module, small enough to run on the CPU. ``config`` is the substitute a
    test may swap by name, which is why the installer takes the model as ``Any`` here."""

    config: Any
    layers: nn.ModuleList

    def __init__(self, hidden: int = 4, layers: int = 2):
        super().__init__()
        self.config = type("Config", (), {"model_type": "qwen3"})()
        self.layers = nn.ModuleList([_Layer(hidden) for _ in range(layers)])
        self.dense = nn.Linear(hidden, hidden, bias=False)

    def get_decoder(self) -> "_Model":
        return self


def _layer(model: _Model, index: int) -> _Layer:
    """The decoder layer at ``index``, typed so a test can name its projections."""
    return cast(_Layer, model.layers[index])


def _projection(hidden: int = 4) -> nn.Linear:
    torch.manual_seed(0)
    return nn.Linear(hidden, hidden, bias=False)


def test_a_usable_table_on_a_host_without_the_library_still_matches_nn_linear(monkeypatch):
    monkeypatch.setattr(cublaslt_gemm, "available", lambda: False)
    linear = _projection()
    x = (torch.arange(32, dtype=torch.float32).reshape(8, 4) / 8).requires_grad_(True)
    stock = nn.functional.linear(x, linear.weight)
    stock_grad_weight, stock_grad_input = torch.autograd.grad(stock.sum(), [linear.weight, x])

    configure(_usable_table())
    converted = PlanLinear.convert_(linear, _usable_table())
    planned = converted(x)
    planned_grad_weight, planned_grad_input = torch.autograd.grad(planned.sum(), [converted.weight, x])
    assert torch.equal(planned, stock)
    assert torch.equal(planned_grad_weight, stock_grad_weight)
    assert torch.equal(planned_grad_input, stock_grad_input)
    configure(None)


def test_configuring_a_usable_table_allocates_nothing_on_a_host_without_cuda():
    configure(_usable_table())

    assert gemm_plan_linear._workspace is None, "the workspace is taken at configure and only on a CUDA host"
    configure(None)


def test_an_unusable_table_leaves_the_projection_on_the_stock_path():
    configure(None)
    linear = _projection()
    converted = PlanLinear.convert_(linear, gemm_plans.PlanTable(reason="no plan table"))
    assert converted.plan_table is None
    x = torch.ones(3, 4)
    assert torch.equal(converted(x), nn.functional.linear(x, linear.weight))


def test_a_conversion_keeps_the_parameters_the_model_already_holds():
    linear = _projection()
    weight, storage = linear.weight, linear.weight.data_ptr()
    converted = PlanLinear.convert_(linear, _usable_table())
    assert converted is linear
    assert converted.weight is weight and converted.weight.data_ptr() == storage
    assert converted.bias is None
    assert list(converted.state_dict()) == ["weight"]


def test_a_projection_with_a_bias_is_refused_because_its_epilogue_is_not_tuned():
    with pytest.raises(TypeError, match="biasless"):
        PlanLinear.convert_(nn.Linear(4, 4), _usable_table())


def test_a_projection_another_lever_already_converted_is_left_alone():
    class _Other(nn.Linear):
        pass

    with pytest.raises(TypeError, match="_Other"):
        PlanLinear.convert_(_Other(4, 4), _usable_table())


def test_the_installer_converts_every_dense_decoder_projection():
    model = _Model(hidden=4, layers=2)
    converted = install_qwen3_gemm_plans(cast(Any, model), table=_usable_table())
    assert converted == 2 * 7
    assert isinstance(_layer(model, 0).self_attn.q_proj, PlanLinear)
    assert isinstance(_layer(model, 1).mlp.down_proj, PlanLinear)
    assert not isinstance(model.dense, PlanLinear), "the head and any other module stay as they are"


def test_the_installer_converts_nothing_when_the_table_does_not_match():
    model = _Model(hidden=4, layers=2)
    assert install_qwen3_gemm_plans(cast(Any, model), table=gemm_plans.PlanTable(reason="another device")) == 0
    assert type(_layer(model, 0).self_attn.q_proj) is nn.Linear


def test_a_decoder_with_no_layer_list_converts_nothing():
    model = _Model(hidden=4, layers=0)
    assert install_qwen3_gemm_plans(cast(Any, model), table=_usable_table()) == 0


def test_another_family_is_refused_by_name():
    model = _Model(hidden=4, layers=1)
    model.config = type("Config", (), {"model_type": "llama"})()
    with pytest.raises(ValueError, match="Qwen3"):
        install_qwen3_gemm_plans(cast(Any, model), table=_usable_table())


def test_a_shape_the_table_does_not_name_is_computed_by_torch(monkeypatch):
    monkeypatch.setattr(cublaslt_gemm, "available", lambda: True)
    monkeypatch.setattr(
        cublaslt_gemm, "run", lambda *args, **kwargs: pytest.fail("a shape outside the table must not reach cuBLASLt")
    )
    configure(_usable_table())
    linear = PlanLinear.convert_(_projection(), _usable_table())
    x = torch.ones(3, 4)
    assert torch.equal(linear(x), nn.functional.linear(x, linear.weight))
    configure(None)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
