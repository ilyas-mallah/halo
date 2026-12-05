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
    count_unread_output_linears,
    enable_scoped_gradient_checkpointing,
    install_unread_output_linears,
    scoped_checkpoint_func,
)
from halo.models.gradient_checkpointing_plan import apply_checkpointing_policy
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


@pytest.mark.parametrize("value", ["0", "off"])
def test_the_arm_is_off_when_the_env_flag_turns_it_off(monkeypatch, value):
    monkeypatch.setenv("HALO_RECOMPUTE_DEAD_TAILS", value)
    layer = _checkpointed(_Layer())
    assert install_unread_output_linears(layer) == 0 and "forward" not in vars(layer.tail)


def test_the_arm_is_on_when_the_env_flag_is_unset(monkeypatch):
    monkeypatch.delenv("HALO_RECOMPUTE_DEAD_TAILS")
    layer = _checkpointed(_Layer())
    assert install_unread_output_linears(layer) == 1 and "forward" in vars(layer.tail)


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


def _nemotron_h_step(monkeypatch, dtype: torch.dtype, armed: bool, kept: frozenset[int] = frozenset()):
    """One checkpointed training step of the tiny model, ``armed`` or with the install a no-op as before the lever.
    Returns the loss, the gradients by name, the model, and the ``F.linear`` calls in order, named by their weight."""
    apply_nemotron_h_patches()
    ids = torch.randint(0, 128, (2, 16), generator=torch.Generator().manual_seed(5))
    monkeypatch.setattr(
        gradient_checkpointing,
        "install_unread_output_linears",
        install_unread_output_linears if armed else lambda layer: 0,
    )
    model = _nemotron_h(dtype)
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    apply_checkpointing_policy(model, kept)
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    trace, real = [], F.linear

    def spy(x, weight, bias=None):
        trace.append(names.get(id(weight)))
        return real(x, weight, bias)

    with monkeypatch.context() as patch:
        patch.setattr(F, "linear", spy)
        loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
    return loss.detach(), {name: parameter.grad for name, parameter in model.named_parameters()}, model, trace


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("kept", [frozenset(), frozenset({0, 3, 4})], ids=["all_checkpointed", "plan_keeps_three"])
def test_nemotron_h_trains_to_the_same_bits_with_its_block_tails_skipped(monkeypatch, dtype, kept):
    full_loss, full_grads, full_model, full_trace = _nemotron_h_step(monkeypatch, dtype, armed=False, kept=kept)
    loss, grads, model, trace = _nemotron_h_step(monkeypatch, dtype, armed=True, kept=kept)
    assert torch.equal(full_loss, loss) and full_grads.keys() == grads.keys()
    assert all(_same_bits(full_grads[name], grads[name]) for name in grads)
    # A recomputed block runs its tail twice in full and once skipping, a kept block once either way.
    tail_ids = {id(weight) for weight in _tail_weights(model)}
    tails = [name for name, parameter in model.named_parameters() if id(parameter) in tail_ids]
    assert len(tails) == len(model.model.layers)
    for name in tails:
        recomputed = int(name.split(".layers.")[1].split(".")[0]) not in kept
        assert (full_trace.count(name), trace.count(name)) == ((2, 1) if recomputed else (1, 1))
    assert all(layer.gradient_checkpointing == (index not in kept) for index, layer in enumerate(model.model.layers))
    assert (count_unread_output_linears(full_model), count_unread_output_linears(model)) == (0, len(tails))


def test_the_enable_log_counts_the_linears_that_skip_their_recompute(monkeypatch, caplog):
    apply_nemotron_h_patches()
    model = _nemotron_h(torch.float32)
    with caplog.at_level("INFO", logger=gradient_checkpointing.logger.name):
        enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    assert f"{len(model.model.layers)} linears skip their recompute matmul" in caplog.text
    caplog.clear()
    monkeypatch.setenv("HALO_RECOMPUTE_DEAD_TAILS", "0")
    model = _nemotron_h(torch.float32)
    with caplog.at_level("INFO", logger=gradient_checkpointing.logger.name):
        enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    assert "skip their recompute" not in caplog.text


def test_with_the_switch_off_the_step_trace_is_the_one_before_the_lever(monkeypatch):
    monkeypatch.setenv("HALO_RECOMPUTE_DEAD_TAILS", "0")
    before = _nemotron_h_step(monkeypatch, torch.float32, armed=False)
    after = _nemotron_h_step(monkeypatch, torch.float32, armed=True)
    assert after[3] == before[3]
    assert torch.equal(after[0], before[0])
    assert all(_same_bits(after[1][name], before[1][name]) for name in before[1])
    assert not any("forward" in vars(module) for module in after[2].modules())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
