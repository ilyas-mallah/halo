"""``HALO_UNFUSED_KERNELS``: the fused paths a run turns off by name, each falling back to the eager chain it replaces,
so one fusion can be timed or checked against that chain with every other fusion left on."""

from __future__ import annotations

import functools
from typing import Literal, get_args

from halo.env import env_str

FusedKernel = Literal[
    "block_residual",
    "dynamic_short_convolution",
    "far_attention",
    "gate_input",
    "gate_lerp",
    "gated_output",
    "l2_clip",
    "message_residual",
    "residual_add",
    "rms_norm",
    "short_convolution",
    "sink_rescale",
    "softcapped_swiglu",
]


@functools.cache
def resolve_unfused_kernels() -> frozenset[str]:
    """The comma-separated names ``HALO_UNFUSED_KERNELS`` lists, read once per process; an unknown name raises."""
    names = frozenset(name.strip() for name in (env_str("HALO_UNFUSED_KERNELS") or "").split(",") if name.strip())
    unknown = sorted(names - set(get_args(FusedKernel)))
    if unknown:
        raise ValueError(
            f"HALO_UNFUSED_KERNELS names {unknown}, which no fused path answers to; use any of "
            f"{list(get_args(FusedKernel))}, comma separated."
        )
    return names


def is_kernel_fused(name: FusedKernel) -> bool:
    """Whether the fused path ``name`` stays on, which it does unless ``HALO_UNFUSED_KERNELS`` lists it."""
    return name not in resolve_unfused_kernels()
