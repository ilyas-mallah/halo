"""Gemma 4's attention rotary on the exact kernel of ``halo/kernels/rotary_exact.py``, behind ``HALO_GEMMA4_FUSED_QKV``.
Any call the kernel was not proven on, and the knob off, runs upstream's function, so the result is the eager
arithmetic bit for bit either way. The owning page is ``agent-docs/models/gemma4.md``."""

from __future__ import annotations

import functools
import logging

import torch
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling

from halo.env import env_flag
from halo.kernels.rotary_exact import rotary_exact, unfusable_reason
from halo.log import warn_once
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

FUSED_QKV_ENV = "HALO_GEMMA4_FUSED_QKV"
_PATCHED_ATTR = "_halo_exact_rotary"
_ROTARY_PARAMETERS = ("x", "cos", "sin", "unsqueeze_dim")
# A call off CUDA or of the vision tower's other layout: expected, so never logged.
_EXPECTED_FALLBACKS = ("a plane off CUDA", "planes that are not [batch, seq, heads, dim] and [batch, seq, dim]")
_warned_fallbacks: set[str] = set()


def uses_fused_qkv() -> bool:
    return env_flag(FUSED_QKV_ENV, False)


def _build_rotary(upstream):
    @functools.wraps(upstream)
    def apply_rotary_pos_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1):
        if uses_fused_qkv():
            reason = unfusable_reason(x, cos, sin, unsqueeze_dim)
            if reason is None:
                return rotary_exact(x, cos, sin)
            if reason not in _EXPECTED_FALLBACKS and is_global_main_process():
                warn_once(
                    logger,
                    _warned_fallbacks,
                    reason,
                    "Gemma 4's rotary embedding runs upstream's chain for %s.",
                    reason,
                )
        return upstream(x, cos, sin, unsqueeze_dim)

    setattr(apply_rotary_pos_emb, _PATCHED_ATTR, True)
    return apply_rotary_pos_emb


def attention_layouts(model: torch.nn.Module) -> set[tuple]:
    """``(device, dtype, heads, head dim)`` of each query and key plane the attention layers of ``model`` rotate, in
    the dtype the layer's projection weights carry, which is the dtype the planes run in."""
    layouts = set()
    for module in model.modules():
        if isinstance(module, gemma4_modeling.Gemma4TextAttention):
            weight = module.q_proj.weight
            heads = module.q_proj.out_features // module.head_dim
            kv_heads = module.k_proj.out_features // module.head_dim if hasattr(module, "k_proj") else heads
            for count in (heads, kv_heads):
                layouts.add((weight.device, weight.dtype, count, module.head_dim))
    return layouts


def warm_exact_rotary(model: torch.nn.Module) -> None:
    """Compile the forward and backward each CUDA attention layer of ``model`` runs, so no step compiles one.
    Rank-local, no collective; a no-op with the knob off."""
    if not uses_fused_qkv() or not torch.cuda.is_available():
        return
    for device, dtype, heads, head_dim in sorted(attention_layouts(model), key=str):
        if device.type != "cuda":
            continue
        x = torch.zeros(1, 1, heads, head_dim, dtype=dtype, device=device, requires_grad=True)
        table = torch.zeros(1, 1, head_dim, dtype=dtype, device=device)
        if unfusable_reason(x, table, table, 2) is None:
            rotary_exact(x, table, table).sum().backward()


def apply_gemma4_attention_patches() -> None:
    """Idempotent. Replace the module's ``apply_rotary_pos_emb`` with the form that takes the kernel and falls back to
    upstream's; a moved upstream signature raises. The kernel warm-up registers only with the switch on at load, so
    a load without it leaves the warm-up registry as it was."""
    upstream = gemma4_modeling.apply_rotary_pos_emb
    if not getattr(upstream, _PATCHED_ATTR, False):
        verify_upstream_parameters(upstream, _ROTARY_PARAMETERS, "apply_gemma4_attention_patches")
        gemma4_modeling.apply_rotary_pos_emb = _build_rotary(upstream)
    if uses_fused_qkv():
        register_kernel_warmup(warm_exact_rotary)
