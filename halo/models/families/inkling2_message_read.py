"""Inkling-2-Mini's message read with its pass-invariant part computed once per loop pass: the pass's stack is normed
once under ``no_grad`` and each looped layer forms its own messages from it inside its checkpoint, so a checkpointed
call keeps an alias of one shared tensor where the eager read kept the fp32 stack, its norm and the messages. The
gradients are the eager read's bit for bit (:class:`_NormedStackTap`). ``HALO_INKLING2_SHARED_MESSAGE_READ=0`` keeps
the eager read."""

from __future__ import annotations

import functools
import logging
import weakref

import torch

from halo.env import env_flag

logger = logging.getLogger(__name__)

_SHARED_MESSAGE_READ = env_flag("HALO_INKLING2_SHARED_MESSAGE_READ", True)

# A looped layer reaches the queries of its message read through the module its text model linked it to at construction,
# so each model owns its own and no state is shared between models, whatever config object they were built from.
_READER = "_halo_message_reader"
_LINKED = "_halo_message_layers_linked"
# Messages per looped layer: one each for the query, key, value and MLP inputs. A stack of this many blocks cannot be
# told from them by shape, so such a read stays eager.
MESSAGES_PER_LAYER = 4


def shared_message_read_enabled() -> bool:
    return _SHARED_MESSAGE_READ


def _normed_stack(norm, block_states: torch.Tensor, partial_block_states: torch.Tensor) -> torch.Tensor:
    return norm(torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float())


class _NormedStackTap(torch.autograd.Function):
    """One layer's link to the pass's normed stack: its forward returns an alias of ``normed``, which no layer's
    checkpoint copies, and its backward replays the stack, the cast and the norm for the inputs' gradients."""

    @staticmethod
    def forward(ctx, block_states, partial_block_states, normed, norm):
        ctx.norm = norm
        ctx.save_for_backward(block_states, partial_block_states)
        return normed.detach()

    @staticmethod
    def backward(ctx, grad_normed):
        block_states, partial_block_states = ctx.saved_tensors
        wanted = ctx.needs_input_grad[:2]
        with torch.enable_grad():
            inputs = [
                tensor.detach().requires_grad_(need)
                for tensor, need in zip((block_states, partial_block_states), wanted, strict=True)
            ]
            normed = _normed_stack(ctx.norm, *inputs)
            grads = iter(
                torch.autograd.grad(normed, [t for t, need in zip(inputs, wanted, strict=True) if need], grad_normed)
            )
        return tuple(next(grads) if need else None for need in wanted) + (None, None)


def _drop_dead_cache(module_ref: weakref.ref) -> None:
    module = module_ref()
    cached = module.__dict__.get("_shared_read") if module is not None else None
    if cached is not None and (cached[0]() is None or cached[1]() is None):
        module.__dict__["_shared_read"] = None


def _pass_normed_stack(module, block_states: torch.Tensor, partial_block_states: torch.Tensor) -> torch.Tensor:
    """The pass's normed stack, computed on the first layer's read and served to the other eleven. Keyed on the two
    tensors the text model holds across the pass and dropped when either dies, so no step keeps the previous one's."""
    cached = module.__dict__.get("_shared_read")
    if cached is not None and cached[0]() is block_states and cached[1]() is partial_block_states:
        return cached[2]
    with torch.no_grad():
        normed = _normed_stack(module.norm, block_states, partial_block_states)
    module_ref = weakref.ref(module)
    module.__dict__["_shared_read"] = (
        weakref.ref(block_states, lambda _ref: _drop_dead_cache(module_ref)),
        weakref.ref(partial_block_states, lambda _ref: _drop_dead_cache(module_ref)),
        normed,
    )
    return normed


@functools.cache
def _warn_unlinked_once() -> None:
    logger.warning(
        "Inkling-2-Mini's shared message read found a model whose looped layers its text model did not link to the "
        "message module (the model was built before the family's patches applied), so it runs the per call read. "
        "Build the model after apply_inkling2_patches() to share the read."
    )


def link_message_layers(text_model) -> None:
    """Hand each looped layer of ``text_model`` its own message module, as a plain attribute that is no submodule, so
    the state dict and the module tree are unchanged and a deep copy of the model links the copy's layers to the
    copy's module."""
    reader = text_model.message_input
    for layer in text_model.layers:
        if hasattr(layer, "q_message_gate"):
            layer.__dict__[_READER] = reader
    reader.__dict__[_LINKED] = True


def shares_the_read(module, block_states: torch.Tensor) -> bool:
    """Whether ``module``'s read takes the shared path: the switch is on, the stack cannot be taken for messages, and
    the module's text model linked its layers; a model that did not runs the per call read, with one warning."""
    if not _SHARED_MESSAGE_READ or block_states.shape[-2] + 1 == MESSAGES_PER_LAYER:
        return False
    if not module.__dict__.get(_LINKED):
        _warn_unlinked_once()
        return False
    return True


def shared_message_read(module, block_states, partial_block_states) -> torch.Tensor:
    """The pass's normed stack as a layer's checkpoint input, through a tap that carries the gradient back."""
    normed = _pass_normed_stack(module, block_states, partial_block_states)
    return _NormedStackTap.apply(block_states, partial_block_states, normed, module.norm)


def form_messages_in_call(layer, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
    """A looped layer's call with its ``messages`` (third positional, or by keyword) formed from the pass's normed
    stack where the shared read handed it that: the layer's own ``[tokens, 4, hidden]`` messages pass through. Runs in
    the layer's forward, so inside its checkpoint, whichever body the layer's class takes."""
    if not _SHARED_MESSAGE_READ or not hasattr(layer, "q_message_gate"):
        return args, kwargs
    if len(args) > 2:
        args = (*args[:2], _form_messages(layer, args[2]), *args[3:])
    elif kwargs.get("messages") is not None:
        kwargs = {**kwargs, "messages": _form_messages(layer, kwargs["messages"])}
    return args, kwargs


def _form_messages(layer, messages: torch.Tensor | None) -> torch.Tensor | None:
    """The eager read's two matmuls and softmax over the normed stack, with the layer's own queries."""
    if messages is None or messages.shape[-2] == MESSAGES_PER_LAYER:
        return messages  # the eager read's own messages
    reader = layer.__dict__.get(_READER)
    if reader is None:
        raise RuntimeError(
            "A looped layer got the pass's normed stack from the shared message read but was never linked to its "
            "message module (a layer swapped in after the model was built?). Set HALO_INKLING2_SHARED_MESSAGE_READ=0."
        )
    attention = layer.self_attn
    queries = reader.query[attention.layer_idx - attention.config.loop_layer_index_start].float()
    messages = messages.float()  # a forward-input cast the wrap leaves on would have rounded the stack
    hidden_size = messages.shape[-1]
    # [..., blocks, 4], normalized over the blocks -> [..., 4, hidden]
    weights = (messages @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ messages
