"""Gemma 4's decoder layer on one kernel a norm and add chain, behind ``HALO_GEMMA4_FUSED_CHAINS``.

The layer closes on five kernels and twelve plane passes for a chain whose whole working set is one row
(``post_feedforward_layernorm_1(mlp)``, ``post_feedforward_layernorm_2(moe)``, their add, the norm of that add and the
residual add), and the attention half of the layer is three passes for two. Both run here as one launch each
(``halo/kernels/rms_norm_add.py``), with the riders that belong to the same pass: ``hidden_states *= self.layer_scalar``
folded into the epilogue that writes the layer's output, the router's ``scale`` and ``scalar_root_size`` multiplies and
its weightless norm sharing one mean square with ``pre_feedforward_layernorm_2``.

The saved upstream forward is the reference and the fallback where a call cannot run on the kernels (see
``is_fused_chain_fusable``), so the knob off, or any such layer, runs transformers' arithmetic unchanged. The fused
forward keeps upstream's order and every module it does not replace.
"""

from __future__ import annotations

import functools
import logging

import torch
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling

from halo.env import env_flag
from halo.kernels.rms_norm_add import (
    SUPPORTED_DTYPES,
    kernel_weight,
    norm_add,
    norm_dual_add,
    router_split,
    warm_rms_norm_add_kernels,
)
from halo.log import warn_once
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_FORWARD_ATTR = "_halo_fused_chains"
# The reason of a call off CUDA or of a shape upstream rejects: expected, so never logged.
_EXPECTED_FALLBACK = "off CUDA, empty or misshapen input"
_warned_fallbacks: set[str] = set()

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


def uses_fused_chains() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling the patch. Off unless the launch sets it."""
    return env_flag("HALO_GEMMA4_FUSED_CHAINS", False)


def _norms(layer: gemma4_modeling.Gemma4TextDecoderLayer) -> tuple[torch.nn.Module, ...]:
    """The scaling norms the fused forward replaces, in the layer's order."""
    norms = [layer.post_attention_layernorm, layer.pre_feedforward_layernorm, layer.post_feedforward_layernorm]
    if layer.enable_moe_block:
        norms += [
            layer.post_feedforward_layernorm_1,
            layer.post_feedforward_layernorm_2,
            layer.pre_feedforward_layernorm_2,
        ]
    return tuple(norms)


def _read_weights(layer: gemma4_modeling.Gemma4TextDecoderLayer) -> list[torch.Tensor]:
    """The weights the kernels read: one per replaced norm, plus the router's two scale folds."""
    weights = [
        layer.post_attention_layernorm.weight,
        layer.pre_feedforward_layernorm.weight,
        layer.post_feedforward_layernorm.weight,
    ]
    if layer.enable_moe_block:
        weights += [
            layer.post_feedforward_layernorm_1.weight,
            layer.post_feedforward_layernorm_2.weight,
            layer.pre_feedforward_layernorm_2.weight,
            layer.router.scale,
        ]
    return weights


def _unfusable_reason(layer: gemma4_modeling.Gemma4TextDecoderLayer, hidden_states: torch.Tensor) -> str | None:
    """Why the kernels cannot run this call, or ``None``: the layer's structure first, then the call's tensor."""
    hidden = layer.hidden_size
    for module in _norms(layer):
        if getattr(module, "with_scale", True) is not True:
            return f"a weightless {type(module).__name__} in the chain"
        if module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks:
            return f"a forward or backward hook on {type(module).__name__}"
    if layer.enable_moe_block and layer.router.norm.with_scale is not False:
        return "a router norm that scales"
    eps = layer.config.rms_norm_eps
    owners = [*_norms(layer), layer.router.norm] if layer.enable_moe_block else list(_norms(layer))
    for owner in owners:
        if getattr(owner, "eps", eps) != eps:
            return f"a norm eps of {owner.eps} where the layer's is {eps}"
    for weight in _read_weights(layer):
        if weight.numel() != hidden:
            return f"a norm weight of {weight.numel()} where the hidden size is {hidden}"
        if kernel_weight(weight) is None:
            return "a weight this rank holds only a shard of"
    if not hidden_states.is_cuda or hidden_states.numel() == 0:
        return _EXPECTED_FALLBACK
    if hidden_states.dtype not in SUPPORTED_DTYPES:
        return f"hidden states in {hidden_states.dtype} (bf16, fp16 or fp32)"
    if hidden_states.shape[-1] != hidden or not hidden_states.is_contiguous():
        return f"hidden states of shape {tuple(hidden_states.shape)}, not contiguous rows of {hidden}"
    return None


def _log_fallback(reason: str) -> None:
    if reason != _EXPECTED_FALLBACK and is_global_main_process():
        warn_once(
            logger,
            _warned_fallbacks,
            reason,
            "Gemma 4's norm and add chains run upstream's modules where a layer has %s.",
            reason,
        )


def is_fused_chain_fusable(layer: gemma4_modeling.Gemma4TextDecoderLayer, hidden_states: torch.Tensor) -> bool:
    """Whether ``layer`` runs its chains on the kernels for ``hidden_states``: the knob is on and the layer's norms,
    router and weights are the plain, hook-free, full-width ones the kernels were written for. A layer the knob would
    take but that cannot run logs its reason once on rank 0."""
    if not uses_fused_chains():
        return False
    reason = _unfusable_reason(layer, hidden_states)
    if reason is None:
        return True
    _log_fallback(reason)
    return False


def router_from_normed(
    router: torch.nn.Module, scaled: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``Gemma4TextRouter.forward`` after its norm and scale folds, which the split kernel has applied."""
    expert_scores = router.proj(scaled)
    router_probabilities = torch.softmax(expert_scores, dim=-1, dtype=torch.float32)
    top_k_weights, top_k_index = torch.topk(router_probabilities, k=router.config.top_k_experts, dim=-1)
    top_k_weights /= top_k_weights.sum(dim=-1, keepdim=True)
    top_k_weights = top_k_weights * router.per_expert_scale[top_k_index]
    return router_probabilities, top_k_weights, top_k_index


def _build_forward(upstream):
    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(
        self,
        hidden_states: torch.Tensor,
        per_layer_input: torch.Tensor | None = None,
        shared_kv_states=None,
        position_embeddings: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        **kwargs,
    ):
        if not is_fused_chain_fusable(self, hidden_states):
            return upstream(
                self,
                hidden_states,
                per_layer_input,
                shared_kv_states=shared_kv_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )
        eps = self.config.rms_norm_eps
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
        hidden_states = norm_add(residual, hidden_states, self.post_attention_layernorm.weight, eps)

        residual = hidden_states
        hidden_states = self.pre_feedforward_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        # The layer's output is the last epilogue's, so ``hidden_states *= self.layer_scalar`` folds into it. With
        # per layer embeddings the last epilogue is the chain after this one and the multiply stays there.
        fold = None if self.hidden_size_per_layer_input else self.layer_scalar
        if self.enable_moe_block:
            hidden_states_flat = residual.reshape(-1, residual.shape[-1])
            router_input, hidden_states_2 = router_split(
                hidden_states_flat,
                self.router.scale,
                self.pre_feedforward_layernorm_2.weight,
                self.router.scalar_root_size,
                eps,
            )
            _, top_k_weights, top_k_index = router_from_normed(self.router, router_input)
            hidden_states_2 = self.experts(hidden_states_2, top_k_index, top_k_weights).reshape(residual.shape)
            hidden_states = norm_dual_add(
                residual,
                hidden_states,
                hidden_states_2,
                self.post_feedforward_layernorm_1.weight,
                self.post_feedforward_layernorm_2.weight,
                self.post_feedforward_layernorm.weight,
                eps,
                fold,
            )
        else:
            hidden_states = norm_add(residual, hidden_states, self.post_feedforward_layernorm.weight, eps, fold)

        if self.hidden_size_per_layer_input:
            residual = hidden_states
            hidden_states = self.per_layer_input_gate(hidden_states)
            hidden_states = self.act_fn(hidden_states)
            hidden_states = hidden_states * per_layer_input
            hidden_states = self.per_layer_projection(hidden_states)
            hidden_states = self.post_per_layer_input_norm(hidden_states)
            hidden_states = residual + hidden_states
            hidden_states = hidden_states * self.layer_scalar
        return hidden_states

    setattr(forward, _FORWARD_ATTR, True)
    return forward


def fused_chain_layouts(model: torch.nn.Module) -> set[tuple]:
    """``(device, dtype, hidden size, norm eps)`` of each decoder layer of ``model``, the dtype being the one the
    layer's norm weights carry: the checkpoint's own at load time, which is the dtype the planes run in."""
    return {
        (
            layer.post_attention_layernorm.weight.device,
            layer.post_attention_layernorm.weight.dtype,
            layer.hidden_size,
            layer.config.rms_norm_eps,
        )
        for layer in model.modules()
        if isinstance(layer, gemma4_modeling.Gemma4TextDecoderLayer)
    }


def warm_fused_chains(model: torch.nn.Module) -> None:
    """Compile the kernels each CUDA decoder layer of ``model`` runs, in its weights' dtypes, so no step compiles one.
    Rank-local, no collective; a no-op with the knob off."""
    if not uses_fused_chains() or not torch.cuda.is_available():
        return
    for device, dtype, hidden, eps in sorted(fused_chain_layouts(model), key=str):
        if device.type == "cuda" and dtype in SUPPORTED_DTYPES:
            warm_rms_norm_add_kernels(device, dtype, dtype, hidden, eps)


def apply_gemma4_patches() -> None:
    """Idempotent. Replace ``Gemma4TextDecoderLayer.forward`` with the fused forward that falls back to upstream's; a
    moved upstream signature raises."""
    layer = gemma4_modeling.Gemma4TextDecoderLayer
    if getattr(layer.forward, _FORWARD_ATTR, False):
        register_kernel_warmup(warm_fused_chains)
        return
    patch = "apply_gemma4_patches"
    verify_upstream_parameters(layer.forward, _LAYER_PARAMETERS, patch)
    verify_upstream_parameters(gemma4_modeling.Gemma4TextRouter.forward, ("self", "hidden_states"), patch)
    patch_layer_forward(layer, _build_forward(layer.forward))
    register_kernel_warmup(warm_fused_chains)
