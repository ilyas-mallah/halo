#!/usr/bin/env python
"""``HALO_INKLING2_SHARED_MESSAGE_READ``: Inkling-2-Mini's looped layers form their messages inside the layer from the
pass's one normed stack, and the loss and every gradient are the eager read's, bit for bit."""

from __future__ import annotations

import copy

import pytest
import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM

import halo.models.families.inkling2_message_read as message_read
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.tiny_models import TINY_MOE_FAMILIES, TINY_MOE_VLM_FAMILIES, tiny_family_model

BATCH, SEQ = 2, 24


@pytest.fixture(autouse=True, scope="module")
def _patched():
    apply_inkling2_patches()


def _model(composite: bool = False, dtype: torch.dtype = torch.float32):
    torch.manual_seed(0)
    family = TINY_MOE_VLM_FAMILIES["inkling2_loop"] if composite else TINY_MOE_FAMILIES["inkling2_loop_text"]
    model = tiny_family_model(family)
    excite_messages(model)
    return model.to(dtype).train()


def _step(monkeypatch, shared: bool, *, checkpoint, composite: bool = False, dtype: torch.dtype = torch.float32):
    """The loss and every parameter's gradient of one step."""
    monkeypatch.setattr(message_read, "_SHARED_MESSAGE_READ", shared)
    model = _model(composite, dtype)
    if checkpoint is not None:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": checkpoint})
    vocab = TINY_INKLING2_LOOP_TEXT["vocab_size"]
    ids = torch.randint(0, vocab, (BATCH, SEQ), generator=torch.Generator().manual_seed(1))
    loss = model(input_ids=ids, labels=ids).loss
    loss.backward()
    return loss.detach(), {name: param.grad for name, param in model.named_parameters()}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("checkpoint", [None, True, False])
def test_the_loss_and_every_gradient_match_the_eager_read_bit_for_bit(monkeypatch, checkpoint, dtype):
    eager_loss, eager_grads = _step(monkeypatch, False, checkpoint=checkpoint, dtype=dtype)
    shared_loss, shared_grads = _step(monkeypatch, True, checkpoint=checkpoint, dtype=dtype)
    assert torch.equal(eager_loss, shared_loss)
    assert eager_grads.keys() == shared_grads.keys()
    reached = 0
    for name, eager in eager_grads.items():
        shared = shared_grads[name]
        assert (eager is None) == (shared is None), name
        if eager is not None:
            assert torch.equal(eager, shared), name
            reached += 1
    assert any(
        "message_input.query" in name and grad is not None and grad.abs().sum() > 0
        for name, grad in shared_grads.items()
    )
    assert reached


def test_the_composite_model_finds_its_message_module(monkeypatch):
    eager_loss, eager_grads = _step(monkeypatch, False, checkpoint=True, composite=True)
    shared_loss, shared_grads = _step(monkeypatch, True, checkpoint=True, composite=True)
    assert torch.equal(eager_loss, shared_loss)
    assert all(
        torch.equal(eager_grads[name], shared_grads[name]) for name in eager_grads if eager_grads[name] is not None
    )


def test_a_pass_hands_every_layer_one_storage_and_the_next_step_keeps_none(monkeypatch):
    monkeypatch.setattr(message_read, "_SHARED_MESSAGE_READ", True)
    model = _model()
    seen: list[torch.Tensor] = []
    for layer in model.model.layers:
        layer.register_forward_pre_hook(
            lambda _module, args: seen.append(args[2]) if len(args) > 2 and args[2] is not None else None
        )
    ids = torch.randint(
        0, TINY_INKLING2_LOOP_TEXT["vocab_size"], (BATCH, SEQ), generator=torch.Generator().manual_seed(1)
    )
    model(input_ids=ids)
    loop = TINY_INKLING2_LOOP_TEXT["loop_layer_index_end"] - TINY_INKLING2_LOOP_TEXT["loop_layer_index_start"]
    passes = TINY_INKLING2_LOOP_TEXT["loop_num_passes"] - 1
    assert len(seen) == loop * passes
    for first in range(0, len(seen), loop):
        assert len({tensor.untyped_storage().data_ptr() for tensor in seen[first : first + loop]}) == 1
    assert len({tensor.untyped_storage().data_ptr() for tensor in seen}) == passes
    seen.clear()  # a layer's input holds its tap, which holds the pass's inputs
    assert model.model.message_input.__dict__.get("_shared_read") is None


def _ids() -> torch.Tensor:
    vocab = TINY_INKLING2_LOOP_TEXT["vocab_size"]
    return torch.randint(0, vocab, (BATCH, SEQ), generator=torch.Generator().manual_seed(1))


def _sibling(first):
    """A second model, with its own weights, built from the first's config object."""
    torch.manual_seed(7)
    second = Inkling2LoopForCausalLM(first.config)
    excite_messages(second)
    assert second.config is first.config, "premise: one config object"
    return second.train()


def _grads(model) -> dict:
    return {name: param.grad for name, param in model.named_parameters()}


def _two_models_interleaved(monkeypatch, shared: bool) -> tuple:
    """Both models forward before either backward, in the order that makes the first's recompute follow the second's
    whole forward and backward."""
    monkeypatch.setattr(message_read, "_SHARED_MESSAGE_READ", shared)
    first = _model()
    first.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    second = _sibling(first)
    second.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    ids = _ids()
    first_loss = first(input_ids=ids, labels=ids).loss
    second_loss = second(input_ids=ids, labels=ids).loss
    second_loss.backward()
    first_loss.backward()
    return first_loss.detach(), _grads(first), second_loss.detach(), _grads(second)


def test_two_models_built_from_one_config_object_each_match_their_eager_read(monkeypatch):
    eager = _two_models_interleaved(monkeypatch, False)
    shared = _two_models_interleaved(monkeypatch, True)
    assert not torch.equal(shared[0], shared[2]), "premise: the two models differ"
    for index in (0, 2):
        assert torch.equal(eager[index], shared[index])
    for index in (1, 3):
        assert eager[index].keys() == shared[index].keys()
        for name, grad in eager[index].items():
            assert (grad is None) == (shared[index][name] is None), name
            if grad is not None:
                assert torch.equal(grad, shared[index][name]), name


def test_a_model_built_while_another_is_mid_forward_changes_neither(monkeypatch):
    monkeypatch.setattr(message_read, "_SHARED_MESSAGE_READ", True)
    ids = _ids()

    def forward_backward(model) -> torch.Tensor:
        loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
        return loss.detach()

    alone = _model()
    alone_loss, alone_grads = forward_backward(alone), _grads(alone)

    first = _model()
    built: list = []
    loop_layer = first.model.layers[TINY_INKLING2_LOOP_TEXT["loop_layer_index_start"] + 1]
    loop_layer.register_forward_pre_hook(lambda *_: built.append(_sibling(first)) if not built else None)
    first_loss = forward_backward(first)
    assert built, "premise: a model was built inside the forward"
    assert torch.equal(first_loss, alone_loss)
    assert all(torch.equal(grad, alone_grads[name]) for name, grad in _grads(first).items() if grad is not None)

    monkeypatch.setattr(message_read, "_SHARED_MESSAGE_READ", False)
    reference = _sibling(first)
    reference.load_state_dict(built[0].state_dict())
    monkeypatch.setattr(message_read, "_SHARED_MESSAGE_READ", True)
    assert torch.equal(forward_backward(built[0]), forward_backward(reference).detach())


def test_a_deep_copy_reads_its_own_queries(monkeypatch):
    monkeypatch.setattr(message_read, "_SHARED_MESSAGE_READ", True)
    original = _model()
    duplicate = copy.deepcopy(original)
    for layer in duplicate.model.layers:
        if hasattr(layer, "q_message_gate"):
            assert layer.__dict__["_halo_message_reader"] is duplicate.model.message_input
    with torch.no_grad():
        duplicate.model.message_input.query.add_(1.0)
    ids = _ids()
    expected = original(input_ids=ids).logits
    after = original(input_ids=ids).logits
    assert torch.equal(expected, after)
    shared = duplicate(input_ids=ids).logits
    monkeypatch.setattr(message_read, "_SHARED_MESSAGE_READ", False)
    assert torch.equal(shared, duplicate(input_ids=ids).logits)
    assert not torch.equal(shared, expected)


def test_a_model_its_layers_were_not_linked_for_runs_the_per_call_read_and_says_so(monkeypatch):
    monkeypatch.setattr(message_read, "_SHARED_MESSAGE_READ", True)
    message_read._warn_unlinked_once.cache_clear()
    warnings: list[str] = []
    monkeypatch.setattr(message_read.logger, "warning", warnings.append)
    model = _model()
    model.model.message_input.__dict__.pop("_halo_message_layers_linked")
    ids = _ids()
    logits = model(input_ids=ids).logits
    model(input_ids=ids)
    assert len(warnings) == 1 and "per call read" in warnings[0]
    monkeypatch.setattr(message_read, "_SHARED_MESSAGE_READ", False)
    assert torch.equal(logits, model(input_ids=ids).logits)


def test_a_stack_of_four_blocks_stays_on_the_eager_read(monkeypatch):
    monkeypatch.setattr(message_read, "_SHARED_MESSAGE_READ", True)
    reader = _model().model.message_input
    assert message_read.shares_the_read(reader, torch.zeros(1, 5, 2, 8))
    assert not message_read.shares_the_read(reader, torch.zeros(1, 5, message_read.MESSAGES_PER_LAYER - 1, 8))
    monkeypatch.setattr(message_read, "_SHARED_MESSAGE_READ", False)
    assert not message_read.shares_the_read(reader, torch.zeros(1, 5, 2, 8))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
