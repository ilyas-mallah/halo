"""The entry of Inkling 2's text backbone: the forward's one certified read of its inputs. A forward of one unpadded
document per row (the position ids are ``arange``, the padding mask is absent or all ones) never reads the device
again: the masks transformers builds (host syncs of ``find_packed_sequence_indices`` and of the all-ones tests), the
far-key attention's single-document test and the short convolutions' document-crossing taps all take the answer from
here. Where the backbone may run as a CUDA graph (:mod:`inkling2_graph`), it is handed to it from here."""

from __future__ import annotations

import functools

import torch
from transformers.modeling_outputs import MoeModelOutputWithPast

from halo.models.attention.inkling2_far_attention import ONE_DOCUMENT_ATTR
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.families import inkling2_graph as graph
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import verify_upstream_parameters

_FORWARD_PARAMETERS = (
    "self",
    "input_ids",
    "attention_mask",
    "position_ids",
    "cache",
    "inputs_embeds",
    "use_cache",
    "kwargs",
)
# What transformers builds for an unpadded document: no layer takes a mask.
_NO_MASKS = {"full_attention": None, "sliding_attention": None, "linear_attention": None}


def certify_inputs(model, input_ids, attention_mask, position_ids, cache, inputs_embeds, use_cache, kwargs):
    """``position_ids`` stamped as one document per row for a forward of one unpadded document per row, else None, and
    the forward runs as it was handed in. Reads the device once, for what the caller supplied (an ``arange`` made here
    is certified by construction)."""
    reference = input_ids if inputs_embeds is None else inputs_embeds
    if (
        model.config._attn_implementation != INKLING2_RELATIVE_FLEX  # the eager and stock paths read the masks
        or torch.compiler.is_compiling()
        or cache is not None
        or kwargs.get("past_key_values") is not None
        or isinstance(attention_mask, dict)
        or use_cache
        or (use_cache is None and model.config.use_cache)
        or not isinstance(reference, torch.Tensor)
        or reference.ndim < 2
    ):
        return None
    length = reference.shape[1]
    if attention_mask is not None and (attention_mask.shape != reference.shape[:2] or not bool(attention_mask.all())):
        return None
    if position_ids is None:
        position_ids = torch.arange(length, device=reference.device).unsqueeze(0)
    elif not bool((position_ids == torch.arange(length, device=position_ids.device)).all()):
        return None
    setattr(position_ids, ONE_DOCUMENT_ATTR, True)
    return position_ids


def _graph_forward(model, upstream, input_ids, inputs_embeds, position_ids, kwargs):
    """The backbone's output through its CUDA graph, or None where the graph does not take this forward. The graph's
    one input is the ids or, as Mini's trainer calls the backbone, the embeddings its caller computed."""
    inputs = input_ids if inputs_embeds is None else inputs_embeds
    if input_ids is not None and inputs_embeds is not None:
        return None

    def call(tensor):
        if (tail := getattr(model, "_call_tail", None)) is not None:
            tail.reset()
        given = {"input_ids": tensor} if inputs_embeds is None else {"inputs_embeds": tensor}
        return upstream(
            model, attention_mask=_NO_MASKS, position_ids=position_ids, use_cache=False, **given, **kwargs
        ).last_hidden_state

    hidden = graph.graph_of(model).run(model, call, inputs, kwargs)
    return None if hidden is None else MoeModelOutputWithPast(last_hidden_state=hidden, cache=None)


def certified_forward(upstream):
    """``upstream`` (a text model's forward) after :func:`certify_inputs`."""

    @functools.wraps(upstream)
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs,
    ):
        certified = certify_inputs(
            self, input_ids, attention_mask, position_ids, cache, inputs_embeds, use_cache, kwargs
        )
        if certified is not None:
            if (output := _graph_forward(self, upstream, input_ids, inputs_embeds, certified, kwargs)) is not None:
                return output
            attention_mask, position_ids = _NO_MASKS, certified
        return upstream(
            self,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )

    forward._certifies_inputs = True
    return forward


def patch_text_model(text_model: type) -> None:
    if not getattr(text_model.forward, "_certifies_inputs", False):
        verify_upstream_parameters(text_model.forward, _FORWARD_PARAMETERS, "certified_forward")
        patch_layer_forward(text_model, certified_forward(text_model.forward))
