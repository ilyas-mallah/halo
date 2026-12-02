#!/usr/bin/env python
"""A reentrant checkpoint's recompute never reads the layer's output, so the linears that feed that output alone skip
their matmul there. The gradients stay the bits of the full recompute, on a bare layer and on Nemotron-H's three block
kinds, and every call that is not exactly that matmul runs the real one."""

import functools

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers import NemotronHConfig, NemotronHForCausalLM

import halo.models.gradient_checkpointing as gradient_checkpointing
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.gradient_checkpointing import (
    enable_scoped_gradient_checkpointing,
    install_unread_output_linears,
    scoped_checkpoint_func,
)
from tests.common.models import TINY_NEMOTRON_H_CONFIG


class _Layer(nn.Module):
    """``x + tail(relu(head(x)))``, the tail being the one linear that feeds the output alone."""

    UNREAD_RECOMPUTE_OUTPUTS = ("tail",)

    def __init__(self, dtype: torch.dtype = torch.float32, bias: bool = False, strided_rows: bool = False):
        super().__init__()
        self.head = nn.Linear(8, 16, bias=False, dtype=dtype)
        self.tail = nn.Linear(16, 8, bias=bias, dtype=dtype)
        self.strided_rows = strided_rows

    def forward(self, x):
        if self.strided_rows:
            return x + self.tail(torch.relu(self.head(x.transpose(0, 1))).transpose(0, 1))
        return x + self.tail(torch.relu(self.head(x)))


def _checkpointed(layer: nn.Module, use_reentrant: bool = True) -> nn.Module:
    checkpoint_func = functools.partial(checkpoint, use_reentrant=use_reentrant)
    layer._gradient_checkpointing_func = scoped_checkpoint_func(checkpoint_func)
    return layer


def _count_linear_calls(monkeypatch, weights: list[torch.Tensor]) -> dict[int, int]:
    """The ``F.linear`` calls that carry each weight, by ``id``."""
    counts, real = {id(weight): 0 for weight in weights}, F.linear

    def spy(x, weight, bias=None):
        if id(weight) in counts:
            counts[id(weight)] += 1
        return real(x, weight, bias)

    monkeypatch.setattr(F, "linear", spy)
    return counts


def _same_bits(left: torch.Tensor | None, right: torch.Tensor | None) -> bool:
    return left is None and right is None or torch.equal(left, right)


def _step(layer: nn.Module, x: torch.Tensor, upstream: torch.Tensor) -> list[torch.Tensor | None]:
    x = x.clone().requires_grad_()
    layer._gradient_checkpointing_func(layer, x).backward(upstream)
    return [x.grad, *(parameter.grad for parameter in layer.parameters())]


@pytest.fixture(autouse=True)
def _arm_on(monkeypatch):
    monkeypatch.setenv("HALO_RECOMPUTE_DEAD_TAILS", "1")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float64])
def test_the_recompute_skips_the_tail_matmul_and_keeps_every_gradient_bit(monkeypatch, dtype):
    torch.manual_seed(0)
    x, upstream = torch.randn(3, 5, 8, dtype=dtype), torch.randn(3, 5, 8, dtype=dtype)
    full, skipping = _checkpointed(_Layer(dtype)), _checkpointed(_Layer(dtype))
    skipping.load_state_dict(full.state_dict())
    assert install_unread_output_linears(skipping) == 1
    counts = _count_linear_calls(monkeypatch, [full.tail.weight, skipping.tail.weight])
    reference, actual = _step(full, x, upstream), _step(skipping, x, upstream)
    assert (counts[id(full.tail.weight)], counts[id(skipping.tail.weight)]) == (2, 1)
    assert all(_same_bits(a, b) for a, b in zip(actual, reference, strict=True))


@pytest.mark.parametrize("shape", [(6, 8), (2, 5, 8), (2, 3, 4, 8)])
@pytest.mark.parametrize("requires_grad", [(True, True), (True, False), (False, True)])
def test_the_placeholder_function_matches_f_linear_for_every_requires_grad_pair(shape, requires_grad):
    x_grad, weight_grad = requires_grad
    torch.manual_seed(1)
    x, weight, upstream = torch.randn(*shape), torch.randn(16, shape[-1]), torch.randn(*shape[:-1], 16)
    reference_x, reference_weight = x.clone().requires_grad_(x_grad), weight.clone().requires_grad_(weight_grad)
    placeholder_x, placeholder_weight = x.clone().requires_grad_(x_grad), weight.clone().requires_grad_(weight_grad)
    F.linear(reference_x, reference_weight).backward(upstream)
    placeholder = gradient_checkpointing._LinearWithUnreadOutput.apply(placeholder_x, placeholder_weight)
    assert placeholder.shape == (*shape[:-1], 16) and placeholder.stride(-1) == 0
    placeholder.backward(upstream)
    assert _same_bits(reference_x.grad, placeholder_x.grad)
    assert _same_bits(reference_weight.grad, placeholder_weight.grad)


@pytest.mark.parametrize(
    ("layer", "use_reentrant", "paths", "installed"),
    [
        (_Layer(bias=True), True, ("tail",), 1),
        (_Layer(strided_rows=True), True, ("tail",), 1),
        (_Layer(), False, ("tail",), 0),
        (_Layer(), True, ("absent.tail",), 0),
    ],
    ids=["bias", "strided_rows", "non_reentrant", "missing_path"],
)
def test_a_call_that_is_not_the_plain_matmul_runs_the_real_one(monkeypatch, layer, use_reentrant, paths, installed):
    monkeypatch.setattr(type(layer), "UNREAD_RECOMPUTE_OUTPUTS", paths)
    assert install_unread_output_linears(_checkpointed(layer, use_reentrant)) == installed
    counts = _count_linear_calls(monkeypatch, [layer.tail.weight])
    _step(layer, torch.randn(4, 3, 8), torch.randn(4, 3, 8))
    assert counts[id(layer.tail.weight)] == 2


def test_an_autocast_cast_runs_the_real_matmul(monkeypatch):
    layer = _checkpointed(_Layer())
    assert install_unread_output_linears(layer) == 1
    counts = _count_linear_calls(monkeypatch, [layer.tail.weight])
    x = torch.randn(4, 3, 8, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output = layer._gradient_checkpointing_func(layer, x)
    output.backward(torch.randn(4, 3, 8, dtype=output.dtype))
    assert counts[id(layer.tail.weight)] == 2


def test_a_linear_a_layer_swapped_for_an_adapter_is_left_alone():
    class Adapted(nn.Linear):
        pass

    layer = _checkpointed(_Layer())
    layer.tail.__class__ = Adapted
    assert install_unread_output_linears(layer) == 0 and "forward" not in vars(layer.tail)


def test_a_forward_outside_the_recompute_runs_the_real_matmul(monkeypatch):
    layer = _checkpointed(_Layer())
    install_unread_output_linears(layer)
    counts = _count_linear_calls(monkeypatch, [layer.tail.weight])
    x = torch.randn(2, 3, 8, requires_grad=True)
    layer(x)
    with torch.no_grad():
        layer._gradient_checkpointing_func(layer, x)
    assert counts[id(layer.tail.weight)] == 2


def test_install_is_idempotent_and_leaves_the_other_linears_alone():
    layer = _checkpointed(_Layer())
    assert install_unread_output_linears(layer) == install_unread_output_linears(layer) == 1
    assert "forward" in vars(layer.tail) and "forward" not in vars(layer.head)


@pytest.mark.parametrize("value", [None, "0", "off"])
def test_the_arm_is_off_unless_the_env_flag_turns_it_on(monkeypatch, value):
    monkeypatch.delenv("HALO_RECOMPUTE_DEAD_TAILS")
    if value is not None:
        monkeypatch.setenv("HALO_RECOMPUTE_DEAD_TAILS", value)
    layer = _checkpointed(_Layer())
    assert install_unread_output_linears(layer) == 0 and "forward" not in vars(layer.tail)


def _nemotron_h(dtype: torch.dtype) -> NemotronHForCausalLM:
    torch.manual_seed(3)
    config = NemotronHConfig(**{**TINY_NEMOTRON_H_CONFIG, "moe_latent_size": None, "num_nextn_predict_layers": 0})
    return NemotronHForCausalLM(config).to(dtype).train()


def _tail_weights(model: NemotronHForCausalLM) -> list[torch.Tensor]:
    tails = {
        "linear_attention": lambda mixer: mixer.out_proj,
        "full_attention": lambda mixer: mixer.o_proj,
        "moe": lambda mixer: mixer.shared_experts.down_proj,
    }
    return [tails[layer.block_type](layer.mixer).weight for layer in model.model.layers]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_nemotron_h_trains_to_the_same_bits_with_its_block_tails_skipped(monkeypatch, dtype):
    apply_nemotron_h_patches()
    ids = torch.randint(0, 128, (2, 16), generator=torch.Generator().manual_seed(5))
    runs = {}
    for arm, install in (("full", lambda layer: 0), ("skipping", install_unread_output_linears)):
        monkeypatch.setattr(gradient_checkpointing, "install_unread_output_linears", install)
        model = _nemotron_h(dtype)
        enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
        tails = _tail_weights(model)
        with monkeypatch.context() as patch:
            counts = _count_linear_calls(patch, tails)
            loss = model(input_ids=ids, labels=ids).loss
            loss.backward()
        runs[arm] = (loss.detach(), dict(model.named_parameters()), {counts[id(weight)] for weight in tails})
    assert runs["full"][2] == {2} and runs["skipping"][2] == {1}
    assert torch.equal(runs["full"][0], runs["skipping"][0])
    assert runs["full"][1].keys() == runs["skipping"][1].keys()
    assert all(_same_bits(runs["full"][1][name].grad, runs["skipping"][1][name].grad) for name in runs["full"][1])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
