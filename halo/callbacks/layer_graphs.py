"""Replays the Mamba, attention and router plus shared expert halves of a Nemotron-H model as CUDA graphs."""

from __future__ import annotations

import logging

from torch import nn
from transformers import TrainerCallback

from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPSharedExpertsMoELayerBase
from halo.runtime.layer_graphs import graph_forward

logger = logging.getLogger(__name__)

_GRAPHED_BLOCKS = ("linear_attention", "full_attention")


def graph_model_layers(model: nn.Module, max_shapes: int, max_tokens: int) -> int:
    """Graph every Mamba and attention block, and the static half of every EP MoE layer. Returns how many."""
    count = 0
    for module in model.modules():
        if getattr(module, "block_type", None) in _GRAPHED_BLOCKS:
            graph_forward(module, max_shapes=max_shapes, max_tokens=max_tokens)
        elif isinstance(module, EPSharedExpertsMoELayerBase):
            graph_forward(module, "static_half", max_shapes, max_tokens)
            module._graphed_half = True
        else:
            continue
        count += 1
    return count


class LayerGraphsCallback(TrainerCallback):
    """Graph the layers when training starts, so the first step captures one graph per row shape."""

    def __init__(self, max_shapes: int, max_tokens: int):
        self.max_shapes, self.max_tokens = max_shapes, max_tokens
        self.model: nn.Module | None = None

    def on_train_begin(self, args, state, control, model: nn.Module | None = None, **kwargs):
        if model is None:
            return
        self.model = model
        logger.info(
            f"Layer graphs: {graph_model_layers(model, self.max_shapes, self.max_tokens)} layers, up to {self.max_shapes} shapes of at most {self.max_tokens} tokens"
        )

    def on_train_end(self, args, state, control, **kwargs):
        pools = (
            [vars(m)["graph_pool_mib"] for m in self.model.modules() if "graph_pool_mib" in vars(m)]
            if self.model
            else []
        )
        total = sum(sum(pool.values()) for pool in pools)
        replays = sum(vars(m)["graph_replays"][0] for m in self.model.modules() if "graph_replays" in vars(m))
        captured = sum(len(pool) for pool in pools)
        logger.info(f"Layer graphs: {total:.0f} MiB captured across {captured} graphs, {replays} replays")
