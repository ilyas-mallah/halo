"""Gemma 4's decoder layer with its dense MLP on a side stream beside the MoE dispatch, behind
``HALO_EP_SHARED_OVERLAP``. Off unless a launch sets it, and with it off no patch is installed, so the layer is
transformers' own.
"""

from __future__ import annotations

import torch
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling

from halo.env import env_flag
from halo.models.families.gemma4_attention import apply_gemma4_attention_patches
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

DENSE_MLP_OVERLAP_ENV = "HALO_EP_SHARED_OVERLAP"
_OVERLAP_ATTR = "_halo_gemma4_dense_mlp_overlap"
_side_streams: dict[int, torch.cuda.Stream] = {}

_LAYER_PARAMETERS = (
    "self",
    "hidden_states",
    "per_layer_input",
    "shared_kv_states",
    "position_embeddings",
    "attention_mask",
    "position_ids",
    "cache",
    "kwargs",
)


def uses_dense_mlp_overlap() -> bool:
    """``HALO_EP_SHARED_OVERLAP`` also gates the shared-expert overlap of the EP layer, which a Gemma 4 layer never
    reaches (its dense MLP is not a shared expert), so on this family the name picks the dense MLP overlap alone."""
    return env_flag(DENSE_MLP_OVERLAP_ENV, False)


def run_legs(residual: torch.Tensor, dense_leg, routed_leg):
    """``(dense_leg(), routed_leg())``, the dense leg first as upstream runs them. With the overlap on and CUDA tensors
    the dense leg runs on one side stream per device while the current stream carries the routed leg, as the EP layer's
    shared expert path does, and the current stream waits for it after."""
    if not (uses_dense_mlp_overlap() and residual.is_cuda):
        return dense_leg(), routed_leg()
    device = residual.device.index if residual.device.index is not None else torch.cuda.current_device()
    if device not in _side_streams:
        _side_streams[device] = torch.cuda.Stream(device=device)
    side = _side_streams[device]
    current = torch.cuda.current_stream()
    side.wait_stream(current)
    with torch.cuda.stream(side):
        dense = dense_leg()
    routed = routed_leg()
    current.wait_stream(side)
    dense.record_stream(current)
    return dense, routed


def _dense_mlp_overlap_forward(
    self,
    hidden_states: torch.Tensor,
    per_layer_input: torch.Tensor | None = None,
    shared_kv_states=None,
    position_embeddings: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    **kwargs,
) -> torch.Tensor:
    """Upstream's layer with the dense leg and the routed leg of a MoE layer run through :func:`run_legs`."""
    residual = hidden_states

    hidden_states = self.input_layernorm(hidden_states)
    hidden_states, _ = self.self_attn(
        hidden_states=hidden_states,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        shared_kv_states=shared_kv_states,
        position_ids=position_ids,
        cache=cache,
        **kwargs,
    )
    hidden_states = self.post_attention_layernorm(hidden_states)
    hidden_states = residual + hidden_states

    residual = hidden_states

    if not self.enable_moe_block:
        hidden_states = self.pre_feedforward_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
    else:

        def dense_leg() -> torch.Tensor:
            # The dense FFN reads only the post-attention residual, so it can run beside the routed leg.
            return self.post_feedforward_layernorm_1(self.mlp(self.pre_feedforward_layernorm(residual)))

        def routed_leg() -> torch.Tensor:
            hidden_states_flat = residual.reshape(-1, residual.shape[-1])
            _, top_k_weights, top_k_index = self.router(hidden_states_flat)
            hidden_states_2 = self.pre_feedforward_layernorm_2(hidden_states_flat)
            hidden_states_2 = self.experts(hidden_states_2, top_k_index, top_k_weights)
            hidden_states_2 = hidden_states_2.reshape(residual.shape)
            return self.post_feedforward_layernorm_2(hidden_states_2)

        hidden_states_1, hidden_states_2 = run_legs(residual, dense_leg, routed_leg)
        hidden_states = hidden_states_1 + hidden_states_2

    hidden_states = self.post_feedforward_layernorm(hidden_states)
    hidden_states = residual + hidden_states

    if self.hidden_size_per_layer_input:
        residual = hidden_states
        hidden_states = self.per_layer_input_gate(hidden_states)
        hidden_states = self.act_fn(hidden_states)
        hidden_states = hidden_states * per_layer_input
        hidden_states = self.per_layer_projection(hidden_states)
        hidden_states = self.post_per_layer_input_norm(hidden_states)
        hidden_states = residual + hidden_states

    hidden_states *= self.layer_scalar
    return hidden_states


def apply_gemma4_dense_mlp_overlap() -> None:
    """Idempotent. Replace ``Gemma4TextDecoderLayer.forward`` with the one that runs the legs through :func:`run_legs`."""
    layer = gemma4_modeling.Gemma4TextDecoderLayer
    if getattr(layer, _OVERLAP_ATTR, False):
        return
    verify_upstream_parameters(layer.forward, _LAYER_PARAMETERS, "apply_gemma4_dense_mlp_overlap")
    patch_layer_forward(layer, takes_legacy_cache_names(_dense_mlp_overlap_forward))
    setattr(layer, _OVERLAP_ATTR, True)


def apply_gemma4_family_patches() -> None:
    """What a Gemma 4 load installs: the dense MLP overlap when ``HALO_EP_SHARED_OVERLAP`` is on. With it off nothing
    is installed and the layer, its parameters and the kernel warm-ups are transformers' and r3's. The rotary
    dispatcher of ``gemma4_attention`` goes in first and reads ``HALO_GEMMA4_FUSED_QKV`` per call."""
    apply_gemma4_attention_patches()
    if uses_dense_mlp_overlap():
        apply_gemma4_dense_mlp_overlap()
