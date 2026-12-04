"""Install native FP8 projections on the middle blocks of the Qwen3 text decoder."""

import torch.nn as nn
from transformers import PreTrainedModel

from halo.kernels.lowp.fp8_linear import FP8Linear
from halo.kernels.lowp.spec import MLP_PROJECTIONS
from halo.models.introspection.module_tree import decoder_layers

_ATTENTION_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")


def install_qwen3_fp8_linears(model: PreTrainedModel, group: str, *, fp8_backward: bool) -> int:
    if group not in ("attention", "mlp", "all"):
        raise ValueError(f"Unknown FP8 decoder projection group {group!r}.")
    if model.config.model_type != "qwen3":
        raise ValueError("SFT FP8 linears require a Qwen3 text model.")
    layers = decoder_layers(model.get_decoder())
    if layers is None or len(layers) <= 2:
        raise ValueError("SFT FP8 linears require at least three Qwen3 decoder blocks.")

    projections = []
    for layer in layers[1:-1]:
        if group in ("attention", "all"):
            projections.extend(getattr(layer.self_attn, name) for name in _ATTENTION_PROJECTIONS)
        if group in ("mlp", "all"):
            projections.extend(getattr(layer.mlp, name) for name in MLP_PROJECTIONS)
    for linear in projections:
        if not isinstance(linear, nn.Linear):
            raise TypeError("SFT FP8 linears require dense Qwen3 decoder projections.")
        FP8Linear.convert_(linear, fp8_backward=fp8_backward)
    return len(projections)
