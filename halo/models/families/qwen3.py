"""qwen3 dense family patches: the post-attention residual add and the post-attention RMSNorm run as one fused
kernel pair (see ``halo.kernels.fused_add_rms_norm``), 36 instances per step on the dense row, instead of a
separate add, a separate norm forward and a separate backward grad sum. Weight layout, parameter identities and
the other norms (q/k norms, ``model.norm``, the input layernorm) are untouched."""

from __future__ import annotations

import torch
from transformers.cache_utils import Cache
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer
from transformers.utils.deprecation import deprecate_kwarg

from halo.kernels.fused_add_rms_norm import fused_add_rms_norm
from halo.models.gradient_checkpointing import patch_layer_forward

_PATCHED_MARKER = "_halo_s7_fused_add_norm"


@deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
def _fused_decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache: Cache | None = None,
    use_cache: bool | None = False,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    **kwargs,
) -> torch.Tensor:
    residual = hidden_states
    hidden_states = self.input_layernorm(hidden_states)
    # Self Attention
    hidden_states, _ = self.self_attn(
        hidden_states=hidden_states,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        use_cache=use_cache,
        position_embeddings=position_embeddings,
        **kwargs,
    )
    # Fused post-attention pair: one add and one norm forward, one fused backward. The sum is the next residual,
    # the normed value feeds the MLP.
    residual, hidden_states = fused_add_rms_norm(hidden_states, residual, self.post_attention_layernorm)

    # Fully Connected
    hidden_states = self.mlp(hidden_states)
    hidden_states = residual + hidden_states
    return hidden_states


def apply_qwen3_patches() -> None:
    if getattr(Qwen3DecoderLayer, _PATCHED_MARKER, False):
        return
    patch_layer_forward(Qwen3DecoderLayer, _fused_decoder_layer_forward)
    setattr(Qwen3DecoderLayer, _PATCHED_MARKER, True)
