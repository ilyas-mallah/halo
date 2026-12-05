"""Mistral4's llama-4 query scale, skipped where it is exactly one.

``Mistral4Attention.forward`` multiplies every query by ``1 + beta * log(1 + floor(position / original_max))``, built
from the position ids in every layer. For a position under ``original_max_position_embeddings`` the floor is 0, the log
is 0 and the scale is exactly 1.0, so ``query * 1.0`` changes no bit. A caller that knows on the host that every
position of a forward is under that bound (a packed micro-batch builds its positions there, from its rows' lengths)
passes it as :data:`POSITION_BOUND_KWARG`, and the layer skips the scale's kernels. The decision rides in the layer's
own keyword arguments, so a gradient checkpoint's replay takes the same path as its forward; no bound, or a bound at or
above the original maximum, leaves the stock computation.

The patched forward is a copy of one transformers release's: it installs only when the stock source matches that
release, and a mismatch leaves the stock forward with a warning.
"""

import functools
import hashlib
import importlib
import inspect
import logging
from collections.abc import Callable

import torch

from halo.log import warn_once

logger = logging.getLogger(__name__)

# The keyword a caller passes a forward: the exclusive host-side bound on its position ids.
POSITION_BOUND_KWARG = "llama_4_positions_below"
# sha256 of the whitespace-stripped source of transformers 5.24.1's ``Mistral4Attention.forward``.
_STOCK_FORWARD_SHA256 = "9b0cbe930d3793ec51813431d097a2b5d04292abc7cea9fa877ad6eeb91957e6"
_INSTALLED_ATTR = "_halo_skips_llama_4_scale"
_WARNED: set[str] = set()


@functools.cache
def _modeling():
    """Imported on first use, so a run of another family never pays for it."""
    return importlib.import_module("transformers.models.mistral4.modeling_mistral4")


def _normalized_sha256(function: Callable) -> str:
    return hashlib.sha256("".join(inspect.getsource(function).split()).encode()).hexdigest()


def query_scale_skip_installed() -> bool:
    return getattr(_modeling().Mistral4Attention.forward, _INSTALLED_ATTR, False)


def positions_below(bound: int) -> dict[str, int]:
    """The keyword arguments that tell a patched layer every position id of the forward is under ``bound``; empty
    where the patch is not installed, so a stock layer never sees the keyword."""
    return {POSITION_BOUND_KWARG: int(bound)} if query_scale_skip_installed() else {}


def skips_query_scale(config, bound: int | None) -> bool:
    """Whether positions all under ``bound`` leave the query scale at exactly one: ``floor(position / original_max)``
    is 0 for every position below ``original_max_position_embeddings``."""
    original_max = config.rope_parameters.get("original_max_position_embeddings")
    return bound is not None and original_max is not None and bound <= original_max


def install_query_scale_skip() -> bool:
    """Replace ``Mistral4Attention.forward`` by the copy that honours :data:`POSITION_BOUND_KWARG`. Idempotent. False,
    after one warning, where the stock forward is not the release the copy was made from."""
    attention = _modeling().Mistral4Attention
    if query_scale_skip_installed():
        return True
    found = _normalized_sha256(attention.forward)
    if found != _STOCK_FORWARD_SHA256:
        warn_once(
            logger,
            _WARNED,
            found,
            "Mistral4 query-scale skip is off: transformers' Mistral4Attention.forward is not the release it was "
            "copied from (source hash %s), so every layer builds the llama-4 scale as the stock code does.",
            found[:12],
        )
        return False
    attention.forward = _forward_with_position_bound
    return True


def _forward_with_position_bound(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor,
    cache=None,
    **kwargs,
):
    """transformers' ``Mistral4Attention.forward``, the query scale skipped under :data:`POSITION_BOUND_KWARG`."""
    mistral4 = _modeling()
    bound = kwargs.pop(POSITION_BOUND_KWARG, None)
    batch_size, seq_length = hidden_states.shape[:-1]
    query_shape = (batch_size, seq_length, -1, self.qk_head_dim)

    if self.q_lora_rank is None:
        q_states = self.q_proj(hidden_states)
    else:
        q_states = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
    q_states = q_states.view(query_shape).transpose(1, 2)
    q_pass, q_rot = torch.split(q_states, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

    compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
    kv_pass, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
    k_pass = self.kv_a_layernorm(kv_pass).view(batch_size, 1, seq_length, self.kv_lora_rank)
    k_rot = k_rot.view(batch_size, 1, seq_length, self.qk_rope_head_dim)

    cos, sin = position_embeddings
    if self.config.rope_interleave:
        q_rot, k_rot = mistral4.apply_rotary_pos_emb_interleave(q_rot, k_rot, cos, sin)
    else:
        q_rot, k_rot = mistral4.apply_rotary_pos_emb(q_rot, k_rot, cos, sin)

    if cache is not None:
        k_pass, k_rot = cache.update(k_pass, k_rot, self.layer_idx, kwargs=kwargs)

    query_states = torch.cat((q_pass, q_rot), dim=-1)

    if not skips_query_scale(self.config, bound):
        query_states = query_states * mistral4.get_llama_4_attn_scale(
            position_ids,
            self.config.rope_parameters.get("llama_4_scaling_beta"),
            self.config.rope_parameters.get("original_max_position_embeddings"),
        ).to(query_states.dtype)

    key_states, value_states = self.expand_kv(k_pass, k_rot)

    attention_interface = mistral4.ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, mistral4.eager_attention_forward
    )

    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        position_ids=position_ids,
        **kwargs,
    )

    attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


setattr(_forward_with_position_bound, _INSTALLED_ATTR, True)
