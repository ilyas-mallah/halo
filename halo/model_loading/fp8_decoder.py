"""Install native FP8 projections on the middle blocks of a dense text decoder.

Which families qualify is decided by what their blocks expose, not by a config string: a decoder layer list of at least
three blocks whose attention and MLP own the projection modules this conversion replaces, as bias free dense
``nn.Linear``. Automatic selection declines other decoders. Explicit selection reports which projection is missing.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch.nn as nn
from transformers import PreTrainedModel

from halo.kernels.lowp.fp8_linear import FP8Linear
from halo.kernels.lowp.spec import ATTENTION_PROJECTIONS, MLP_PROJECTIONS
from halo.models.introspection.module_tree import decoder_layers

GROUPS = ("attention", "mlp", "all", "auto")


def _projections(module: nn.Module | None, names: Sequence[str], where: str) -> list[nn.Linear]:
    """The named projections of ``module``, each an unmodified bias free ``nn.Linear`` or a ``TypeError`` naming it."""
    found = []
    for name in names:
        linear = getattr(module, name, None)
        if type(linear) is not nn.Linear or linear.bias is not None or "forward" in vars(linear):
            raise TypeError(f"FP8 linears require a dense bias free {where}.{name}, found {type(linear).__name__}.")
        found.append(linear)
    return found


def install_fp8_linears(model: PreTrainedModel, group: str, *, fp8_backward: bool) -> int:
    """Retype the requested projections of every decoder block but the first and last, and return how many."""
    if group not in GROUPS:
        raise ValueError(f"Unknown FP8 decoder projection group {group!r}.")
    implicit = group == "auto"
    decoder = model.get_decoder() if callable(getattr(model, "get_decoder", None)) else None
    layers = decoder_layers(decoder) if decoder is not None else None
    if layers is None or len(layers) <= 2:
        if implicit:
            return 0
        raise ValueError("SFT FP8 linears require a decoder with at least three blocks to convert.")
    projections: list[nn.Linear] = []
    try:
        for layer in layers[1:-1]:
            if group in ("attention", "all", "auto"):
                projections.extend(_projections(getattr(layer, "self_attn", None), ATTENTION_PROJECTIONS, "self_attn"))
            if group in ("mlp", "all", "auto"):
                projections.extend(_projections(getattr(layer, "mlp", None), MLP_PROJECTIONS, "mlp"))
    except TypeError:
        if implicit:
            return 0
        raise
    for linear in projections:
        FP8Linear.convert_(linear, fp8_backward=fp8_backward)
    return len(projections)
