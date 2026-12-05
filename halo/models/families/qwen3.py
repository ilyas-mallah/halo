"""qwen3 dense family patches: the post-attention residual add and RMSNorm run as one fused kernel pair
(``halo.kernels.fused_add_rms_norm``), and with the FP8 decoder installed each norm and the SwiGLU emit the next
projections' E4M3 operand in flight (``halo.kernels.lowp.fp8_linear.FP8Operand``). ``HALO_S12_EMIT8=0`` runs every
norm and the SwiGLU stock. The decoder layer's forward below says what each patch changes."""

from __future__ import annotations

import torch
from transformers.cache_utils import Cache
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer
from transformers.utils.deprecation import deprecate_kwarg

from halo.env import env_flag
from halo.kernels.fused_add_rms_norm import (
    add_rms_norm_emit8,
    fused_add_rms_norm,
    fused_add_rms_norm_grad_emit,
    rms_norm_emit8,
)
from halo.kernels.fused_glu import swiglu_emit8
from halo.kernels.lowp.fp8_linear import FP8Operand, operand_scale
from halo.models.gradient_checkpointing import patch_layer_forward

_PATCHED_MARKER = "_halo_s7_fused_add_norm"
# ``HALO_S12_EMIT8=0`` runs every norm and the SwiGLU stock, so every projection casts its own operands.
_EMIT8_ENABLED = env_flag("HALO_S12_EMIT8", True)
_ATTN_CONSUMERS = ("q_proj", "k_proj", "v_proj")


def _emit8_attn_input(self, hidden_states: torch.Tensor) -> torch.Tensor | FP8Operand:
    """The input layernorm, or its output as the E4M3 operand the q/k/v projections consume in flight, when all
    three want it and the shared delayed scale can emit."""
    consumers = [getattr(self.self_attn, name, None) for name in _ATTN_CONSUMERS]
    if not _EMIT8_ENABLED or hidden_states.dim() != 2 or any(consumer is None for consumer in consumers):
        return self.input_layernorm(hidden_states)
    flat = hidden_states.view(-1, hidden_states.shape[-1])
    scale = operand_scale(
        [consumer for consumer in consumers if consumer is not None], flat.shape[0], flat.shape[1], flat
    )
    if scale is None:
        return self.input_layernorm(hidden_states)
    operand = rms_norm_emit8(hidden_states, self.input_layernorm, scale)
    return operand if operand is not None else self.input_layernorm(hidden_states)


def _halo_mlp_forward(self, x: torch.Tensor | FP8Operand) -> torch.Tensor:
    """The MLP forward on the post attention norm's output, which may be the E4M3 operand the gate and up
    projections consume in flight, with the SwiGLU emitting the down projection's operand in flight when
    ``down_proj`` wants it, and the Liger bits everywhere the emit path declines."""
    mlp = self.mlp
    gate_proj, up_proj, down_proj = mlp.gate_proj, mlp.up_proj, mlp.down_proj
    if (
        not _EMIT8_ENABLED
        or not isinstance(x, FP8Operand)
        or gate_proj is None
        or up_proj is None
        or down_proj is None
    ):
        return mlp(x)
    gate, up = gate_proj(x), up_proj(x)
    # down_proj's contraction is the gate width, not the operand's: its input is the SwiGLU output.
    scale_down = operand_scale([down_proj], gate.shape[0], gate.shape[1], gate)
    operand = swiglu_emit8(gate, up, scale_down) if scale_down is not None else None
    if operand is None:
        return down_proj(torch.nn.functional.silu(gate) * up)
    return down_proj(operand)


@deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
def _fused_decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache: Cache | None = None,
    use_cache: bool | None = False,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    **kwargs,
) -> torch.Tensor:
    """The post-attention residual add and the post-attention RMSNorm run as one fused kernel pair, 36 instances per
    step on the dense row, instead of a separate add, a separate norm forward and a separate backward grad sum. Weight
    layout, parameter identities and the other norms (q/k norms, ``model.norm``, the input layernorm) are untouched.

    S12: when the FP8 decoder is installed and the producer's gate arms it, each norm's output is also emitted as the
    E4M3 operand its projections consume in flight, and the SwiGLU emits the down projection's operand the same way, so
    the three bf16 activations of a block never land in memory. ``HALO_S12_EMIT8=0`` runs every norm and the SwiGLU
    stock.
    """
    residual = hidden_states
    # S12: the input layernorm, or its output as the E4M3 operand the q/k/v projections consume in flight.
    attn_input = _emit8_attn_input(self, hidden_states)
    # Self Attention
    hidden_states, _ = self.self_attn(
        hidden_states=attn_input,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        use_cache=use_cache,
        position_embeddings=position_embeddings,
        **kwargs,
    )
    # Fused post-attention pair: one add and one norm forward, one fused backward. The sum is the next residual,
    # the normed value feeds the MLP. S12: when the FP8 decoder is installed and every consumer wants it, the
    # norm output is the E4M3 operand the gate and up projections take in flight, and the SwiGLU emits the down
    # projection's operand the same way.
    scale_mlp = None
    if _EMIT8_ENABLED and hidden_states.dim() == 2:
        flat = hidden_states.view(-1, hidden_states.shape[-1])
        scale_mlp = operand_scale([self.mlp.gate_proj, self.mlp.up_proj], flat.shape[0], flat.shape[1], flat)
    emitted = (
        add_rms_norm_emit8(hidden_states, residual, self.post_attention_layernorm, scale_mlp) if scale_mlp else None
    )
    if emitted is None:
        # I3: the same fused pair, with its backward emitting the total gradient's E4M3 pair into o_proj's gradient
        # scale, so o_proj's backward reads the operand instead of casting the bf16 gradient; the residual stream's
        # own gradient stays bf16. Everything the consumer's gate declines runs the stock pair.
        grad_emitted = (
            fused_add_rms_norm_grad_emit(hidden_states, residual, self.post_attention_layernorm, self.self_attn.o_proj)
            if _EMIT8_ENABLED
            else None
        )
        if grad_emitted is None:
            residual, hidden_states = fused_add_rms_norm(hidden_states, residual, self.post_attention_layernorm)
        else:
            residual, hidden_states = grad_emitted
        # Fully Connected
        hidden_states = self.mlp(hidden_states)
    else:
        residual, operand = emitted
        hidden_states = _halo_mlp_forward(self, operand)
    hidden_states = residual + hidden_states
    return hidden_states


def apply_qwen3_patches() -> None:
    if getattr(Qwen3DecoderLayer, _PATCHED_MARKER, False):
        return
    patch_layer_forward(Qwen3DecoderLayer, _fused_decoder_layer_forward)
    setattr(Qwen3DecoderLayer, _PATCHED_MARKER, True)
