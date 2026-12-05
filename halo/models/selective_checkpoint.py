"""Operator-level selective activation checkpointing of the decoder layers. A layer checkpoint replays the whole layer in
the backward, GEMMs and attention included. Here the output of every matmul and of the attention kernel is kept and
only the other ops (norms, RoPE, gates, SwiGLU) replay: those are memory-bound, cheap in bytes to keep only as a GEMM or
attention output, and expensive to hold as the fp32 intermediates eager autograd saves between them. The replayed ops
are the ops of the forward, so loss and gradients match the layer checkpoint bit for bit."""

from __future__ import annotations

import functools
from collections import Counter

import torch.nn as nn
from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.models.gradient_checkpointing import declares_non_reentrant
from halo.models.gradient_checkpointing_plan import plan_layers

# The matmuls whose outputs are kept. ``linear`` and ``matmul`` decompose to these before the dispatch mode sees them.
GEMM_OPS = frozenset({"aten::mm", "aten::addmm", "aten::bmm", "aten::baddbmm"})
# The attention forwards whose outputs (the context and the logsumexp) are kept, by schema name. The flash varlen call
# Halo makes on Hopper (transformers' ``flash_attention_3``) reaches ``flash_attn_3::_flash_attn_forward``, FlashAttention-2
# the ``flash_attn::`` ones, and the SDPA kernels cover a run on ``sdpa``. FA4's cute kernels are no torch op, so on
# Blackwell the attention replays (correct, and the saved set stays the GEMM outputs). Which of these a step hit is counted
# by :class:`OperatorSavePolicy`, as a name that matches nothing would replay the attention without a sign.
ATTENTION_FORWARD_OPS = frozenset(
    {
        "flash_attn_3::_flash_attn_forward",
        "flash_attn_3::fwd",
        "flash_attn::_flash_attn_forward",
        "flash_attn::_flash_attn_varlen_forward",
        "aten::_scaled_dot_product_flash_attention",
        "aten::_scaled_dot_product_flash_attention_for_cpu",
        "aten::_scaled_dot_product_efficient_attention",
        "aten::_scaled_dot_product_cudnn_attention",
    }
)
# The logsumexp a flash kernel returns next to its context is fp32, one value a head.
LOGSUMEXP_BYTES = 4

_SELECTIVE_MARKER = "_halo_selective_checkpoint"


class OperatorSavePolicy:
    """torch's selective-checkpoint policy: ``MUST_SAVE`` for a matmul or attention forward, replay for the rest.
    ``saved`` counts the saved ops by schema name over the original forwards (the replay never counts), which is what
    tells a run that an attention name matched."""

    def __init__(self, saved_ops: frozenset[str] = GEMM_OPS | ATTENTION_FORWARD_OPS):
        self.saved_ops = saved_ops
        self.saved: Counter[str] = Counter()

    def __call__(self, ctx, op, *args, **kwargs) -> CheckpointPolicy:
        name = getattr(getattr(op, "_schema", None), "name", None)
        if name not in self.saved_ops:
            return CheckpointPolicy.PREFER_RECOMPUTE
        if not ctx.is_recompute:
            self.saved[name] += 1
        return CheckpointPolicy.MUST_SAVE

    def contexts(self):
        """The ``context_fn`` of one checkpoint call: a fresh pair of dispatch modes, as the cache is the call's own."""
        return create_selective_checkpoint_contexts(self)


def retained_bytes_per_token(layer: nn.Module, itemsize: int) -> int:
    """What :class:`OperatorSavePolicy` keeps of one decoder layer for one token at ``itemsize`` bytes an activation
    element, counted from the layer's modules: the output of every ``nn.Linear`` (a matmul), the attention's context (the
    input of its output projection) and its logsumexp. Exact for a dense layer whose projections are plain linears, as
    Glimmer's are; for another layer it is an estimate, which the budget's log of the measured peak checks."""
    linears = [module for module in layer.modules() if isinstance(module, nn.Linear)]
    total = sum(module.out_features for module in linears) * itemsize
    attention = getattr(layer, "self_attn", None)
    o_proj = getattr(attention, "o_proj", None)
    if o_proj is not None:
        total += o_proj.in_features * itemsize
        head_dim = getattr(attention, "head_dim", None)
        if head_dim:
            total += o_proj.in_features // head_dim * LOGSUMEXP_BYTES
    return total


def _selective(stock: functools.partial | object, policy: OperatorSavePolicy):
    """``stock`` (the layer's installed checkpoint function) with the policy's contexts handed to torch's checkpoint.
    ``functools.wraps`` keeps the ``__wrapped__`` chain the non-reentrant check and the EP scope marker read."""

    @functools.wraps(stock)
    def selective(function, *args, **kwargs):
        return stock(function, *args, context_fn=policy.contexts, **kwargs)

    setattr(selective, _SELECTIVE_MARKER, True)
    return selective


def apply_selective_checkpoint(model: nn.Module, policy: OperatorSavePolicy | None) -> int:
    """Idempotent. With a policy, each checkpointed decoder layer replays through it; with ``None`` the layer's own
    installed function is back. Only the function moves, as the flags of a stride or a plan stay the caller's. Returns
    the layers switched.

    Raises on a reentrant checkpoint, which has no ``context_fn``, and when gradient checkpointing is not enabled."""
    layers = plan_layers(model)
    if not layers:
        raise RuntimeError(f"{type(model).__name__} has no text decoder GradientCheckpointingLayer to checkpoint.")
    switched = 0
    for layer in layers:
        function = getattr(layer, "_gradient_checkpointing_func", None)
        if function is None:
            raise RuntimeError("Selective checkpointing needs gradient checkpointing enabled on the model first.")
        stock = function.__wrapped__ if getattr(function, _SELECTIVE_MARKER, False) else function
        if policy is not None and not declares_non_reentrant(stock):
            raise ValueError(
                "Selective checkpointing needs gradient_checkpointing_kwargs.use_reentrant: false: only a "
                "non-reentrant checkpoint takes a context_fn."
            )
        layer._gradient_checkpointing_func = stock if policy is None else _selective(stock, policy)
        switched += layer.gradient_checkpointing
    return switched


def is_selective(layer: GradientCheckpointingLayer) -> bool:
    return getattr(getattr(layer, "_gradient_checkpointing_func", None), _SELECTIVE_MARKER, False)


def non_reentrant_layers(model: nn.Module) -> bool:
    """Whether every decoder layer's installed checkpoint function declares ``use_reentrant=False``; false for a model
    with no layer function yet."""
    layers = plan_layers(model)
    functions = [getattr(layer, "_gradient_checkpointing_func", None) for layer in layers]
    return bool(layers) and all(f is not None and declares_non_reentrant(f) for f in functions)
