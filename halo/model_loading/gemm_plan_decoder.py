"""Install tuned GEMM plans on the Qwen3 decoder projections. A table tuned for another card, another torch or
another workspace matches no fingerprint here, so installing it converts nothing and the run is the stock one."""

from __future__ import annotations

import logging

import torch.nn as nn
from transformers import PreTrainedModel

from halo.kernels.gemm_plan_linear import PlanLinear, configure
from halo.kernels.gemm_plans import PlanTable, load_plan_table
from halo.kernels.lowp.spec import ATTENTION_PROJECTIONS, MLP_PROJECTIONS
from halo.models.introspection.module_tree import decoder_layers

logger = logging.getLogger(__name__)


def install_qwen3_gemm_plans(model: PreTrainedModel, table: PlanTable | None = None) -> int:
    """Route every dense decoder projection through the table and return how many were converted. Zero when the
    table does not match this process, which is the only state a rerun on another GPU can reach."""
    if model.config.model_type != "qwen3":
        raise ValueError("GEMM plans cover the Qwen3 text model only")
    layers = decoder_layers(model.get_decoder())
    if layers is None or not len(layers):
        logger.warning("GEMM plans: no decoder layer list to walk, so every projection stays on the stock path")
        return 0
    resolved = load_plan_table() if table is None else table
    configure(resolved)
    logger.info("GEMM plans: %s", resolved.summary())
    if not resolved.usable:
        return 0

    converted = 0
    for layer in layers:
        projections = [
            (getattr(layer.self_attn, name, None) for name in ATTENTION_PROJECTIONS),
            (getattr(layer.mlp, name, None) for name in MLP_PROJECTIONS),
        ]
        for group in projections:
            for linear in group:
                # Only a dense, unsharded, unconverted projection: another lever that already reclassed one keeps it.
                if type(linear) is not nn.Linear or not isinstance(linear.weight, nn.Parameter):
                    continue
                PlanLinear.convert_(linear, resolved)
                converted += 1
    return converted
