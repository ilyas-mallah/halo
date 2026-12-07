#!/usr/bin/env python
"""The LoRA epilogue against PEFT's own ``lora.Linear``, bit for bit (forward output and the gradients of the input and
of both adapter matrices) at the Inkling-2-Mini q, k, v, relative-position and o adapter shapes in bf16, scale 2 (r 16,
alpha 32). A control proves the comparison sees the one-rounding ``addmm`` form, which moves a fifth of the outputs;
every other scale, dtype or adapter state keeps PEFT's chain."""

import pytest
import torch
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn

from halo.kernels import lora_epilogue
from halo.kernels.lora_epilogue import _LoraEpilogue, install_lora_epilogue

_SHAPES = {"q": (2304, 3072), "k": (2304, 1024), "r": (2304, 384), "o": (3072, 2304)}


def _layer(width_in: int, width_out: int, alpha: int = 32, dtype=torch.bfloat16) -> LoraLinear:
    torch.manual_seed(0)
    holder = nn.Sequential(nn.Linear(width_in, width_out, bias=False).to(torch.bfloat16))
    layer = get_peft_model(holder, LoraConfig(r=16, lora_alpha=alpha, lora_dropout=0.0, target_modules=["0"]))
    layer = layer.base_model.model[0]
    nn.init.normal_(layer.lora_B["default"].weight, std=0.05)
    layer.lora_A.to(dtype)
    layer.lora_B.to(dtype)
    layer.requires_grad_(False)
    layer.lora_A.requires_grad_(True)
    layer.lora_B.requires_grad_(True)
    return layer


def _run(layer: LoraLinear, x: torch.Tensor, grad: torch.Tensor) -> list[torch.Tensor]:
    x = x.clone().requires_grad_(True)
    layer.zero_grad()
    y = layer(x)
    y.backward(grad)
    return [y.detach(), x.grad, layer.lora_A["default"].weight.grad, layer.lora_B["default"].weight.grad]


def _differing(layer: LoraLinear, rows: int = 2048, lead: tuple = ()) -> list[int]:
    torch.manual_seed(1)
    width_in, width_out = layer.in_features, layer.out_features
    x = torch.randn(*lead, rows, width_in).to(layer.lora_A["default"].weight.dtype)
    grad = (torch.randn(*lead, rows, width_out) * 1e-3).to(x.dtype)
    peft = _run(layer, x, grad)
    install_lora_epilogue(layer)
    ours = _run(layer, x, grad)
    return [int((a != b).sum()) for a, b in zip(peft, ours, strict=True)]


@pytest.mark.cpu
@pytest.mark.parametrize("shape", _SHAPES.values(), ids=_SHAPES.keys())
def test_the_epilogue_equals_peft_bit_for_bit(shape, monkeypatch):
    calls, real = [], _LoraEpilogue.apply
    monkeypatch.setattr(_LoraEpilogue, "apply", lambda *args: calls.append(1) or real(*args))
    layer = _layer(*shape)
    assert _differing(layer) == [0, 0, 0, 0]
    assert calls == [1]


@pytest.mark.cpu
def test_a_batched_input_equals_peft_too():
    assert _differing(_layer(2304, 1024), rows=512, lead=(2,)) == [0, 0, 0, 0]


@pytest.mark.cpu
def test_the_one_rounding_addmm_moves_the_output():
    layer = _layer(2304, 1024)
    x = torch.randn(2048, 2304).bfloat16()
    plain = torch.addmm(layer.base_layer(x), layer.lora_A["default"](x), layer.lora_B["default"].weight.t(), alpha=2.0)
    assert int((plain != layer(x)).sum()) > 1000


@pytest.mark.cpu
def test_an_input_without_a_gradient_still_gives_both_adapter_gradients():
    layer = _layer(2304, 384)
    install_lora_epilogue(layer)
    layer(torch.randn(64, 2304).bfloat16()).backward(torch.ones(64, 384).bfloat16())
    assert layer.lora_A["default"].weight.grad is not None and layer.lora_B["default"].weight.grad is not None


@pytest.mark.cpu
@pytest.mark.parametrize(("alpha", "dtype"), [(40, torch.bfloat16), (8, torch.bfloat16), (32, torch.float32)])
def test_a_scale_or_dtype_off_the_exact_path_keeps_pefts_chain(alpha, dtype, monkeypatch):
    monkeypatch.setattr(_LoraEpilogue, "apply", lambda *_: pytest.fail("the epilogue ran"))
    layer = _layer(2304, 384, alpha=alpha, dtype=dtype)
    x = torch.randn(32, 2304).to(torch.bfloat16)
    peft = layer(x)
    install_lora_epilogue(layer)
    assert torch.equal(layer(x), peft)


@pytest.mark.cpu
def test_disabled_and_merged_adapters_keep_pefts_chain(monkeypatch):
    monkeypatch.setattr(_LoraEpilogue, "apply", lambda *_: pytest.fail("the epilogue ran"))
    layer = _layer(2304, 384)
    install_lora_epilogue(layer)
    x = torch.randn(32, 2304).bfloat16()
    layer.enable_adapters(False)
    assert torch.equal(layer(x), layer.base_layer(x))
    layer.enable_adapters(True)
    layer.merge()
    layer(x)


@pytest.mark.cpu
def test_unfused_kernels_leaves_the_layer_on_pefts_forward(monkeypatch):
    monkeypatch.setattr(lora_epilogue, "is_kernel_fused", lambda name: name != "lora_epilogue")
    layer = _layer(2304, 384)
    install_lora_epilogue(layer)
    assert "forward" not in vars(layer)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
