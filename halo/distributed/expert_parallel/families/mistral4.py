"""EP layer for Mistral4 MoE: group-limited routing with a softmax score and no correction bias."""

from __future__ import annotations

import logging
from collections.abc import Callable, Hashable
from functools import partial, wraps

import torch
from transformers.models.mistral4.modeling_mistral4 import Mistral4DecoderLayer

from halo.distributed.expert_parallel.families.mistral4_retention import (
    DEFAULT_MARGIN_BYTES,
    DeviceMemory,
    RetentionGate,
    estimated_expert_rows,
    gate_up_bytes,
)
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.kernels.grouped_mm import grouped_mm
from halo.log import warn_once
from halo.models.gradient_checkpointing import _declares_non_reentrant, active_recompute_scope
from halo.models.moe.family_specs import MISTRAL4
from halo.optimizers.compact_expert_grad import CompactExpertCast, compact_expert_gradient

logger = logging.getLogger(__name__)
_checkpoint_budget_warnings: set[Hashable] = set()


class EPMistral4MoELayer(EPGroupLimitedMoELayerBase):
    HF_MODULE_NAMES = ("Mistral4MoE",)
    FAMILY = MISTRAL4

    def _routing_scores(self, router_logits: torch.Tensor) -> torch.Tensor:
        """``Mistral4TopkRouter`` scores with a softmax over all experts."""
        return router_logits.softmax(dim=-1)

    def _expert_base_proj(
        self, x: torch.Tensor, weight_attr: str, offs: torch.Tensor, out_dtype: torch.dtype
    ) -> torch.Tensor:
        scope = active_recompute_scope()
        replay_gate = (
            scope is not None
            and scope.gate_up_budget > 0
            and weight_attr == "gate_up_proj"
            and self._lowp is None
            and torch.is_grad_enabled() == scope.is_recompute
        )
        param = getattr(self, weight_attr)
        compact = (
            compact_expert_gradient(param)
            if out_dtype == torch.bfloat16 and scope is not None and scope.is_recompute
            else None
        )
        if not replay_gate and compact is None:
            return super()._expert_base_proj(x, weight_attr, offs, out_dtype)

        weight = CompactExpertCast.apply(param, compact) if compact is not None else param.to(out_dtype)
        if not replay_gate:
            return grouped_mm(x, weight, offs=offs)
        assert scope is not None
        needed = x.shape[0] * weight.shape[-1] * x.element_size()
        if needed > scope.gate_up_budget:
            warn_once(
                logger,
                _checkpoint_budget_warnings,
                "gate_up",
                f"Mistral4 gate-up replay needs {needed} bytes. Per-layer budget is {scope.gate_up_budget} bytes.",
            )
            return grouped_mm(x, weight, offs=offs)
        slot = scope.slot(self, "gate_up_projection")
        if scope.is_recompute:
            return grouped_mm(x, weight, offs=offs, replay=slot.pop("output"))
        out = grouped_mm(x, weight, offs=offs)
        slot["output"] = out.detach()
        return out


def _split_checkpoint(
    layer: Mistral4DecoderLayer,
    layer_index: int,
    gate: RetentionGate,
    total_budget: int,
    checkpoint,
):
    @wraps(checkpoint)
    def split(function, *args, **kwargs):
        # Transformers binds the decoder kwargs and the layer before invoking its checkpoint function.
        if (
            not isinstance(function, partial)
            or function.args != (layer,)
            or len(args) != 1
            or kwargs
            or _declares_non_reentrant(checkpoint)
        ):
            return checkpoint(function, *args, **kwargs)
        (hidden_states,) = args
        attn = layer.self_attn
        token_count = hidden_states.numel() // hidden_states.shape[-1]
        value_width = attn.v_head_dim
        if value_width is None or not torch.is_grad_enabled():
            return checkpoint(function, *args)
        qkv_width = attn.num_heads * (2 * attn.qk_head_dim + value_width)
        # Allow for projections, attention operands, residuals and the fp32 input-norm intermediates.
        attention_bytes = token_count * (qkv_width + 3 * layer.hidden_size) * hidden_states.element_size()
        mlp = layer.mlp
        gate_up = gate_up_bytes(
            estimated_expert_rows(token_count, mlp.top_k, mlp.ep_size, mlp.experts_per_rank, mlp.num_experts),
            mlp.gate_up_proj.shape[-1],
            hidden_states.element_size(),
        )
        budget = total_budget // gate.layer_count
        # The gate plans a whole forward at its first layer, from one layer's bytes (every decoder layer has one
        # shape): the attention bytes, and the gate-up output where the layer's own budget holds it.
        if layer_index == 0:
            retained = attention_bytes + (gate_up if attention_bytes + gate_up <= budget else 0)
            gate.begin_forward(retained, token_count, hidden_states.device)
        if attention_bytes >= budget:
            warn_once(
                logger,
                _checkpoint_budget_warnings,
                "attention",
                f"Mistral4 split checkpoint estimates {attention_bytes} attention bytes. "
                f"Per-layer budget is {budget} bytes.",
            )
            return checkpoint(function, *args)
        if not gate.retains(layer_index):
            return checkpoint(function, *args)

        residual = hidden_states
        attended, _ = attn(hidden_states=layer.input_layernorm(hidden_states), **(function.keywords or {}))
        hidden_states = residual + attended

        def experts(value):
            scope = active_recompute_scope()
            assert scope is not None
            scope.gate_up_budget = budget - attention_bytes
            return value + layer.mlp(layer.post_attention_layernorm(value))

        return checkpoint(experts, hidden_states)

    return split


def install_mistral4_split_checkpoint(
    model: torch.nn.Module,
    budget_bytes: int,
    margin_bytes: int = DEFAULT_MARGIN_BYTES,
    memory: Callable[[torch.device], DeviceMemory | None] | None = None,
) -> RetentionGate | None:
    """Leave attention live and checkpoint the routed MLP, with a bounded replay of its gate-up projection, in the
    layers the returned gate retains. ``budget_bytes`` caps the retained bytes of all layers together, each layer's
    share being its own budget."""
    layers = [
        layer
        for layer in model.modules()
        if isinstance(layer, Mistral4DecoderLayer) and isinstance(layer.mlp, EPMistral4MoELayer)
    ]
    if not layers:
        return None
    gate = RetentionGate(len(layers), margin_bytes=margin_bytes, memory=memory)
    for index, layer in enumerate(layers):
        vars(layer)["_halo_checkpoint_wrapper"] = partial(_split_checkpoint, layer, index, gate, budget_bytes)
    return gate
