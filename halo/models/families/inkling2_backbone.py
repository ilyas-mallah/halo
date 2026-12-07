"""The entry of Inkling 2's text backbone: the forward's one certified read of its inputs. A forward of one unpadded
document per row (the position ids are ``arange``, the padding mask is absent or all ones) never reads the device
again: the masks transformers builds (host syncs of ``find_packed_sequence_indices`` and of the all-ones tests), the
far-key attention's single-document test and the short convolutions' document-crossing taps all take the answer from
here."""

from __future__ import annotations

import functools

import torch

from halo.models.attention.inkling2_far_attention import ONE_DOCUMENT_ATTR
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
        torch.compiler.is_compiling()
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
        text_model.forward = certified_forward(text_model.forward)
