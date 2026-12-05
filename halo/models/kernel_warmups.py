"""The load-time kernel warm-ups a family's patches register, run once by the post-load finalization so no kernel
compiles mid-run."""

import logging
from collections.abc import Callable

import torch
from torch import nn

from halo.models.startup_warm import BackgroundWarm, WarmUnit, start_background_warm, triton_warm_enabled

logger = logging.getLogger(__name__)

KernelWarmup = Callable[[nn.Module], None]
# ``builder(model, dtype, keep_fp32, device)``: the units a family can run while its weights still stream in, from
# the model's meta shell alone. ``keep_fp32`` names the parameters the load keeps at fp32, the rest take ``dtype``.
LoadOverlapBuilder = Callable[[nn.Module, torch.dtype, frozenset[str], torch.device], list[WarmUnit]]

_warmups: list[KernelWarmup] = []
_load_overlap_builders: list[LoadOverlapBuilder] = []


def register_kernel_warmup(warmup: KernelWarmup) -> None:
    """Idempotent. ``warmup(model)`` is rank-local, takes no collective and compiles only what ``model``'s own
    modules run."""
    if warmup not in _warmups:
        _warmups.append(warmup)


def warm_registered_kernels(model: nn.Module) -> None:
    """Runs every registered warm-up with autograd on and inference mode off: a warm-up compiles the backward by
    running it, which a model loaded under ``no_grad`` or ``inference_mode`` would otherwise forbid."""
    with torch.inference_mode(False), torch.enable_grad():
        for warmup in _warmups:
            warmup(model)


def register_load_overlap_warmup(builder: LoadOverlapBuilder) -> None:
    """Idempotent. The units must be rank-local, take no collective, read no weight and compile only what the model's
    own modules launch."""
    if builder not in _load_overlap_builders:
        _load_overlap_builders.append(builder)


def start_load_overlap_warmups(
    model: nn.Module, dtype: torch.dtype, keep_fp32: frozenset[str], device: torch.device
) -> BackgroundWarm | None:
    """Starts every registered family's units on one background thread beside the weight read, or returns ``None``
    (``HALO_STARTUP_TRITON_WARM`` off, no CUDA device, or no unit). A builder that raises costs only its own units."""
    if not triton_warm_enabled() or device.type != "cuda" or dtype is None:
        return None
    units: list[WarmUnit] = []
    for builder in _load_overlap_builders:
        try:
            units += builder(model, dtype, keep_fp32, device)
        except Exception as error:
            logger.warning(
                f"Startup kernel warm: {builder.__name__} could not list its units ({type(error).__name__}: "
                f"{error}); those kernels compile at their first use."
            )
    if not units:
        return None
    return start_background_warm("startup kernel warm", units, device)
