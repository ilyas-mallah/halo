"""Install native FP8 projections on the middle blocks of a dense text decoder.

Which families qualify is decided by what their blocks expose, not by a config string: a decoder layer list of at least
three blocks whose attention and MLP own the projection modules this conversion replaces, as bias free dense
``nn.Linear``. Automatic selection declines other decoders. Explicit selection reports which projection is missing.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch.nn as nn
from transformers import PreTrainedModel

from halo.kernels.lowp.fp8_linear import FP8Linear, FP8WeightGradLinear, SharedActivationCast
from halo.kernels.lowp.spec import ATTENTION_PROJECTIONS, MLP_PROJECTIONS
from halo.model_loading.liger.dispatch import fused_loss_applied
from halo.models.introspection.module_tree import decoder_layers

GROUPS = ("off", "auto", "attention", "mlp", "all")
KV_PROJECTIONS = ("k_proj", "v_proj")


def _projections(module: nn.Module | None, names: Sequence[str], where: str) -> list[nn.Linear]:
    """The named projections of ``module``, each an unmodified bias free ``nn.Linear`` or a ``TypeError`` naming it."""
    found = []
    for name in names:
        linear = getattr(module, name, None)
        if linear is None or type(linear) is not nn.Linear or linear.bias is not None or "forward" in vars(linear):
            raise TypeError(f"FP8 linears require a dense bias free {where}.{name}, found {type(linear).__name__}.")
        found.append(linear)
    return found


def install_fp8_linears(
    model: PreTrainedModel,
    group: str,
    *,
    fp8_backward: bool,
    retain_weight_transpose: bool = False,
    include_boundary_blocks: bool = False,
    include_kv: bool = False,
    share_activation_cast: bool = False,
    outlier_share: float = 0.0,
    exact_projections: Sequence[str] = (),
) -> int:
    """Retype the requested projections and return their count. The first and last blocks are opt-in.

    ``outlier_share`` is the share of each projection's contraction whose channels multiply in BF16 inside an FP8
    call. ``exact_projections`` names projections that stay BF16 in every block.
    """
    if group not in GROUPS:
        raise ValueError(f"Unknown FP8 decoder projection group {group!r}.")
    unknown = sorted(set(exact_projections) - {*ATTENTION_PROJECTIONS, *MLP_PROJECTIONS})
    if unknown:
        raise ValueError(
            f"Unknown FP8 exact projections {unknown}: choose from {ATTENTION_PROJECTIONS + MLP_PROJECTIONS}."
        )
    if not 0.0 <= outlier_share < 1.0:
        raise ValueError(f"The FP8 outlier share must be in [0, 1), got {outlier_share}.")
    if share_activation_cast and outlier_share:
        raise ValueError("SFT FP8 activation cast sharing and the outlier split both cast the input: choose one.")
    implicit = group == "auto"
    if group == "off" and not include_kv:
        return 0
    decoder = model.get_decoder() if callable(getattr(model, "get_decoder", None)) else None
    layers = decoder_layers(decoder) if decoder is not None else None
    selected = layers if include_boundary_blocks or layers is None else layers[1:-1]
    if selected is None or not len(selected):
        if implicit:
            return 0
        raise ValueError("SFT FP8 linears require a decoder with at least one selected block.")
    if share_activation_cast and model.config.model_type != "qwen3":
        raise ValueError("SFT FP8 activation cast sharing requires a Qwen3 decoder.")
    shared: dict[nn.Linear, SharedActivationCast] = {}
    projections: dict[nn.Linear, bool] = {}
    try:
        for layer in selected:
            attention = mlp = None
            if group in ("attention", "all", "auto") or include_kv:
                attention = layer.get_submodule("self_attn")
                if group in ("attention", "all", "auto"):
                    names = tuple(
                        name
                        for name in ATTENTION_PROJECTIONS
                        if (not include_kv or name not in KV_PROJECTIONS) and name not in exact_projections
                    )
                    projections.update(dict.fromkeys(_projections(attention, names, "self_attn"), False))
                if include_kv:
                    kv = tuple(name for name in KV_PROJECTIONS if name not in exact_projections)
                    projections.update(dict.fromkeys(_projections(attention, kv, "self_attn"), True))
            if group in ("mlp", "all", "auto"):
                mlp = layer.get_submodule("mlp")
                names = tuple(name for name in MLP_PROJECTIONS if name not in exact_projections)
                projections.update(dict.fromkeys(_projections(mlp, names, "mlp"), False))
            if share_activation_cast:
                for owner, names in ((attention, ("q_proj", "k_proj", "v_proj")), (mlp, ("gate_proj", "up_proj"))):
                    if owner is None:
                        continue
                    siblings = [linear for name in names if (linear := getattr(owner, name, None)) in projections]
                    if len(siblings) > 1:
                        shared.update(dict.fromkeys(siblings, SharedActivationCast(owner)))
    except (AttributeError, TypeError):
        # Automatic selection declines a decoder whose blocks do not expose these projections, and a run that asked
        # for them by name is told which one is missing.
        if implicit:
            return 0
        raise
    for linear, use_kv_cost in projections.items():
        FP8Linear.convert_(
            linear,
            fp8_backward=fp8_backward,
            retain_weight_transpose=retain_weight_transpose,
            use_kv_cost=use_kv_cost,
            shared_activation=shared.get(linear),
            outlier_share=outlier_share,
        )
    return len(projections)


def install_fp8_tied_head(model: PreTrainedModel, *, fp8_backward: bool, weight_grad_only: bool = False) -> None:
    """Retype the output module and keep its weight shared with the input embedding."""
    if fused_loss_applied(model.config):
        raise ValueError("SFT FP8 on the tied head requires fused_linear_cross_entropy to be off.")
    head = model.get_output_embeddings()
    embedding = model.get_input_embeddings()
    if not isinstance(head, nn.Linear) or embedding is None or head.weight is not getattr(embedding, "weight", None):
        raise TypeError("SFT FP8 on the tied head requires a linear sharing the input embedding weight.")
    linear_type = FP8WeightGradLinear if weight_grad_only else FP8Linear
    linear_type.convert_(head, fp8_backward=fp8_backward)
