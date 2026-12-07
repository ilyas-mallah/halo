"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, the compact relative logits ``inkling2_relative_flex`` reads, short convolutions whose taps
stop at the start of each packed document, and the block and message attention residuals as plain matmuls."""

from __future__ import annotations

import functools
import logging
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels.block_residual import (
    _shape_message,
    fused_block_attention_residual,
    supports_fused_block_attention_residual,
    warm_fused_block_attention_residual_kernels,
)
from halo.kernels.block_residual_read import (
    KERNEL_FAILURE,
    fused_block_residual_read,
    one_query_read_enabled,
    read_shape_message,
    supports_fused_block_residual_read,
    warm_fused_block_residual_read_kernels,
)
from halo.kernels.gate_input import (
    fused_message_gate_input,
    supports_fused_gate_input,
    warm_fused_gate_input_kernels,
)
from halo.kernels.gate_lerp import (
    fused_gate_lerp,
    supports_fused_gate_lerp,
    warm_fused_gate_lerp_kernels,
)
from halo.kernels.gated_output import (
    fused_gated_output,
    supports_fused_gated_output,
    warm_fused_gated_output_kernels,
)
from halo.kernels.l2_clip import (
    fused_l2_clip,
    fused_scaled_l2_clip,
    supports_fused_l2_clip,
    warm_fused_l2_clip_kernels,
)
from halo.kernels.residual_add import (
    fused_residual_add,
    fused_residual_downcast,
    supports_fused_residual_add,
    warm_fused_residual_add_kernels,
)
from halo.kernels.rms_norm import (
    fused_rms_norm,
    fused_rms_norm_unweighted,
    supports_fused_rms_norm,
    warm_fused_rms_norm_kernels,
)
from halo.kernels.short_convolution import (
    fused_dynamic_short_convolution,
    fused_short_convolution,
    supports_fused_dynamic_short_convolution,
    supports_fused_short_convolution,
    warm_fused_dynamic_short_convolution_kernels,
    warm_fused_short_convolution_kernels,
)
from halo.kernels.sink_rescale import warm_fused_sink_rescale_kernels
from halo.kernels.softcapped_swiglu import (
    fused_softcapped_swiglu,
    supports_fused_softcapped_swiglu,
    warm_fused_softcapped_swiglu_kernels,
)
from halo.kernels.unfused_kernels import FusedKernel, is_kernel_fused, resolve_unfused_kernels
from halo.models.attention.inkling2_far_attention import ONE_DOCUMENT_ATTR
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.families.inkling2_backbone import patch_text_model
from halo.models.families.inkling2_message_read import (
    form_messages_in_call,
    link_message_layers,
    shared_message_read,
    shares_the_read,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

logger = logging.getLogger(__name__)

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward

# Cache taps that cross document starts on the forward's position IDs, keyed by kernel size.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"


def _rms_norm_forward(upstream):
    """The layer norm's eager fp32 chain (cast, square, mean, reciprocal root, two multiplies, cast) as one fused
    Triton kernel with our own backward on CUDA; CPU and the parity tests keep upstream's chain."""

    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if not (supports_fused_rms_norm(hidden_states) and is_kernel_fused("rms_norm")):
            return upstream(self, hidden_states)
        return fused_rms_norm(hidden_states, self.weight, self.variance_epsilon)

    return forward


def _unweighted_rms_norm_forward(upstream):
    """``torch.rsqrt(x.square().mean(-1) + eps)`` fused as above, without the weight scale."""

    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if not (supports_fused_rms_norm(hidden_states) and is_kernel_fused("rms_norm")):
            return upstream(self, hidden_states)
        return fused_rms_norm_unweighted(hidden_states, self.eps)

    return forward


def _l2_clip_forward(upstream):
    """The key projection's eager fp32 chain (cast, norm, division, clamp, two multiplies, cast) as one fused
    Triton kernel with our own backward on CUDA; CPU and the parity tests keep upstream's chain."""

    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if not (supports_fused_l2_clip(hidden_states) and is_kernel_fused("l2_clip")):
            return upstream(self, hidden_states)
        return fused_l2_clip(hidden_states, self.threshold)

    return forward


def _scaled_l2_clip_forward(upstream):
    """The query and relative-bias norms' chain as above, after the learned per-head scale."""

    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor | None = None) -> torch.Tensor:
        if not (supports_fused_l2_clip(hidden_states) and is_kernel_fused("l2_clip")):
            return upstream(self, hidden_states, position_ids)
        return fused_scaled_l2_clip(hidden_states, self.scale, self.threshold)

    return forward


def _swiglu_forward(upstream):
    """The experts' softcapped SwiGLU chain (cast, two softcaps, a sigmoid, three multiplies, cast) as one fused
    Triton kernel with our own backward on CUDA; CPU and the parity tests keep upstream's chain."""

    @functools.wraps(upstream)
    def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if not (supports_fused_softcapped_swiglu(gate) and is_kernel_fused("softcapped_swiglu")):
            return upstream(self, gate, up)
        return fused_softcapped_swiglu(gate, up, self.gate_softcap.softcap, self.up_softcap.softcap)

    return forward


def _gated_output_projection_forward(upstream):
    """The output projection's eager fp32 gate (cast, sigmoid, cast, multiply, cast) as one fused Triton kernel pair
    with our own backward on CUDA; CPU and the parity tests keep upstream's chain."""

    @functools.wraps(upstream)
    def forward(self, attn_output: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        if not (supports_fused_gated_output(attn_output) and is_kernel_fused("gated_output")):
            return upstream(self, attn_output, hidden_states)
        return self.linear(fused_gated_output(attn_output, self.gate_proj(hidden_states)))

    return forward


def _decoder_residual(self, block_residual: torch.Tensor, block_states: torch.Tensor, hidden_states: torch.Tensor):
    """The decoder layer's fp32 residual: the post-attention conv output and the block residual summed in fp32, one
    fused launch on CUDA and the eager two casts and add elsewhere. A block boundary keeps only the cast and stores
    the input as the next block state."""
    if self.is_block_boundary:
        block_states = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
        return block_states, hidden_states.float()
    if supports_fused_residual_add(hidden_states) and is_kernel_fused("residual_add"):
        return block_states, fused_residual_add(block_residual, hidden_states)
    return block_states, block_residual.float() + hidden_states.float()


def _decoder_residual_return(residual: torch.Tensor, hidden_states: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """The closing ``(residual + post-mlp conv output).to(dtype)`` summed in fp32: one fused launch on CUDA, the eager
    add and cast elsewhere."""
    if supports_fused_residual_add(hidden_states) and is_kernel_fused("residual_add"):
        return fused_residual_downcast(residual, hidden_states, dtype)
    return (residual + hidden_states).to(dtype)


def _sliding_decoder_forward(
    self,
    hidden_states,
    block_states,
    attention_mask=None,
    relative_distance=None,
    conv_mask=None,
    cache=None,
    **kwargs,
):
    """Inkling 2's sliding decoder layer with the residual casts fused; everything else is upstream's forward."""
    dtype = hidden_states.dtype
    block_residual = hidden_states
    if self.attention_input is not None:
        hidden_states = self.attention_input(block_states, hidden_states)[0]

    hidden_states, _ = self.self_attn(
        hidden_states=self.input_layernorm(hidden_states).to(dtype),
        attention_mask=attention_mask,
        relative_distance=relative_distance,
        conv_mask=conv_mask,
        cache=cache,
        **kwargs,
    )
    hidden_states = self.post_attention_convolution(hidden_states, cache=cache, conv_mask=conv_mask, **kwargs)

    block_states, residual = _decoder_residual(self, block_residual, block_states, hidden_states)
    hidden_states = self.mlp_input(block_states, residual)[0]
    hidden_states = self.mlp(self.post_attention_layernorm(hidden_states).to(dtype))
    hidden_states = self.post_mlp_convolution(hidden_states, cache=cache, conv_mask=conv_mask, **kwargs)
    return _decoder_residual_return(residual, hidden_states, dtype)


def _full_decoder_forward(
    self,
    hidden_states,
    block_states,
    attention_mask=None,
    relative_distance=None,
    conv_mask=None,
    cache=None,
    **kwargs,
):
    """Inkling 2's full decoder layer with the residual casts fused; everything else is upstream's forward."""
    dtype = hidden_states.dtype
    block_residual = hidden_states
    if self.attention_input is None:
        query_hidden_states = key_hidden_states = value_hidden_states = hidden_states
    else:
        query_hidden_states, key_hidden_states, value_hidden_states = self.attention_input(block_states, hidden_states)

    hidden_states, _ = self.self_attn(
        hidden_states=self.q_input_layernorm(query_hidden_states).to(dtype),
        key_hidden_states=self.k_input_layernorm(key_hidden_states).to(dtype),
        value_hidden_states=self.v_input_layernorm(value_hidden_states).to(dtype),
        attention_mask=attention_mask,
        relative_distance=relative_distance,
        conv_mask=conv_mask,
        cache=cache,
        **kwargs,
    )
    hidden_states = self.post_attention_convolution(hidden_states, cache=cache, conv_mask=conv_mask, **kwargs)

    block_states, residual = _decoder_residual(self, block_residual, block_states, hidden_states)
    hidden_states = self.mlp_input(block_states, residual)[0]
    hidden_states = self.mlp(self.post_attention_layernorm(hidden_states).to(dtype))
    hidden_states = self.post_mlp_convolution(hidden_states, cache=cache, conv_mask=conv_mask, **kwargs)
    return _decoder_residual_return(residual, hidden_states, dtype)


def _sliding_loop_decoder_forward(
    self,
    hidden_states,
    block_states,
    messages=None,
    attention_mask=None,
    relative_distance=None,
    conv_mask=None,
    cache=None,
    cache_offset=0,
    **kwargs,
):
    """Inkling-2-Mini's looped sliding decoder layer with the residual casts fused; everything else is upstream's
    forward."""
    dtype = hidden_states.dtype
    block_residual = hidden_states
    hidden_states = self.attention_input(block_states, hidden_states)[0]

    if messages is None:
        query_hidden_states = key_hidden_states = value_hidden_states = self.input_layernorm(hidden_states)
    else:
        query_message, key_message, value_message, mlp_message = messages.unbind(-2)
        query_hidden_states = self.input_layernorm(self.q_message_gate(hidden_states, query_message))
        key_hidden_states = self.input_layernorm(self.k_message_gate(hidden_states, key_message))
        value_hidden_states = self.input_layernorm(self.v_message_gate(hidden_states, value_message))

    hidden_states, _ = self.self_attn(
        hidden_states=query_hidden_states.to(dtype),
        key_hidden_states=key_hidden_states.to(dtype),
        value_hidden_states=value_hidden_states.to(dtype),
        attention_mask=attention_mask,
        relative_distance=relative_distance,
        conv_mask=conv_mask,
        cache=cache,
        cache_offset=cache_offset,
        **kwargs,
    )
    hidden_states = self.post_attention_convolution(
        hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
    )

    block_states, residual = _decoder_residual(self, block_residual, block_states, hidden_states)
    hidden_states = self.mlp_input(block_states, residual)[0]
    if messages is not None:
        hidden_states = self.mlp_message_gate(hidden_states, mlp_message)
    hidden_states = self.mlp(self.post_attention_layernorm(hidden_states).to(dtype))
    hidden_states = self.post_mlp_convolution(
        hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
    )
    return _decoder_residual_return(residual, hidden_states, dtype)


def _full_loop_decoder_forward(
    self,
    hidden_states,
    block_states,
    messages=None,
    attention_mask=None,
    relative_distance=None,
    conv_mask=None,
    cache=None,
    cache_offset=0,
    **kwargs,
):
    """Inkling-2-Mini's looped full decoder layer with the residual casts fused; everything else is upstream's
    forward."""
    dtype = hidden_states.dtype
    block_residual = hidden_states
    query_hidden_states, key_hidden_states, value_hidden_states = self.attention_input(block_states, hidden_states)

    if messages is not None:
        query_message, key_message, value_message, mlp_message = messages.unbind(-2)
        query_hidden_states = self.q_message_gate(query_hidden_states, query_message)
        key_hidden_states = self.k_message_gate(key_hidden_states, key_message)
        value_hidden_states = self.v_message_gate(value_hidden_states, value_message)

    hidden_states, _ = self.self_attn(
        hidden_states=self.q_input_layernorm(query_hidden_states).to(dtype),
        key_hidden_states=self.k_input_layernorm(key_hidden_states).to(dtype),
        value_hidden_states=self.v_input_layernorm(value_hidden_states).to(dtype),
        attention_mask=attention_mask,
        relative_distance=relative_distance,
        conv_mask=conv_mask,
        cache=cache,
        cache_offset=cache_offset,
        **kwargs,
    )
    hidden_states = self.post_attention_convolution(
        hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
    )

    block_states, residual = _decoder_residual(self, block_residual, block_states, hidden_states)
    hidden_states = self.mlp_input(block_states, residual)[0]
    if messages is not None:
        hidden_states = self.mlp_message_gate(hidden_states, mlp_message)
    hidden_states = self.mlp(self.post_attention_layernorm(hidden_states).to(dtype))
    hidden_states = self.post_mlp_convolution(
        hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
    )
    return _decoder_residual_return(residual, hidden_states, dtype)


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


@functools.cache
def _warn_eager_residual_read(name: str, refusal: str) -> None:
    logger.warning(f"Inkling 2's {name} read runs the eager chain on CUDA, as the fused kernel refuses it: {refusal}.")


def _fuses_residual_read(
    name: FusedKernel, block_states: torch.Tensor, partial_block_states: torch.Tensor, query: torch.Tensor
) -> bool:
    """Whether a residual read takes the fused kernel; a CUDA read the kernel's tiles refuse warns once per reason, so
    the eager chain never stands in for it unseen."""
    if not is_kernel_fused(name):
        return False
    if supports_fused_block_attention_residual(block_states, partial_block_states, query):
        return True
    if block_states.is_cuda:
        refusal = _shape_message(block_states, partial_block_states, query)
        _warn_eager_residual_read(name, str(refusal))
    return False


# The reads whose one-program kernel failed to build, which keep the eager chain for the rest of the run.
_failed_reads: set[str] = set()


def _fused_few_query_read(
    name: FusedKernel, block_states: torch.Tensor, partial_block_states: torch.Tensor, query: torch.Tensor
) -> torch.Tensor | None:
    """The one-program-per-token read of ``[..., queries, hidden]`` when ``HALO_INKLING2_ONE_QUERY_READ`` is on and the
    kernel takes these tensors; ``None`` keeps the eager chain. A CUDA read it cannot take, or a kernel that fails to
    build or launch, warns once with the reason before the eager chain stands in, and a failed kernel is not retried."""
    if not (one_query_read_enabled() and is_kernel_fused(name)) or name in _failed_reads:
        return None
    if not supports_fused_block_residual_read(block_states, partial_block_states, query):
        if block_states.is_cuda:
            _warn_eager_residual_read(name, str(read_shape_message(block_states, partial_block_states, query)))
        return None
    try:
        return fused_block_residual_read(block_states, partial_block_states, query)
    except KERNEL_FAILURE as error:
        _failed_reads.add(name)
        _warn_eager_residual_read(name, f"the kernel failed to build or launch ({type(error).__name__}: {error})")
        return None


def _warm_few_query_reads(device: torch.device, x_dtype: torch.dtype, hidden: int, num_queries: int) -> None:
    """Compile the one-program kernels at one width and query count; one that cannot build leaves its read on the eager
    chain for the run, with the warning of :func:`_fused_few_query_read`."""
    name = "block_residual"
    try:
        warm_fused_block_residual_read_kernels(device, x_dtype, hidden, num_queries)
    except KERNEL_FAILURE as error:
        _failed_reads.add(name)
        _warn_eager_residual_read(name, f"the kernel failed to build or launch ({type(error).__name__}: {error})")


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its block states, as two matmuls and a softmax over the blocks. Under SDPA the
    memory-efficient kernel's backward holds a gradient tile of a whole query block per position, three times this peak
    at Inkling-2-Small's width; upstream's attention interface runs the eager attention for this family, the same two
    matmuls. On CUDA the whole chain (cat, fp32 cast, unweighted norm, both matmuls and the block softmax) is one launch
    per position with its own analytic backward; CPU and any shape the fused kernel's tiles do not hold keep the eager
    chain. With ``HALO_INKLING2_ONE_QUERY_READ`` on, a one-query read takes the one-program-per-token kernel of
    ``halo/kernels/block_residual_read.py``, whose closed-form backward reads each position's states twice. The
    three-query reads keep their own kernel."""
    if self.query.dim() == 1:
        read = _fused_few_query_read("block_residual", block_states, partial_block_states, self.query)
        if read is not None:
            return read.unbind(-2)
    if _fuses_residual_read("block_residual", block_states, partial_block_states, self.query):
        return fused_block_attention_residual(block_states, partial_block_states, self.query)
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = self.query.float().view(-1, hidden_size)
    # [..., blocks, queries], normalized over the blocks
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return (weights.transpose(-1, -2) @ stacked_states).unbind(-2)


def _gate_projection(linear: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """``linear`` through its own call, which FSDP2's unshard hooks and a PEFT adapter wrap, on input at its weight's
    dtype: fp32 where the run keeps the pin (fp32 masters), the run dtype where it casts it, which upstream's fp32
    input would not meet."""
    return linear(inputs.to(linear.weight.dtype)).float()


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``. Upstream runs the two gate projections on fp32
    inputs against the weights it pins to fp32, which the run dtype casts. On CUDA the two norms, their concatenation
    and the cast into the projection's dtype are one fused launch per row; CPU keeps upstream's chain."""
    hidden_states, message = hidden_states.float(), message.float()
    if supports_fused_gate_input(hidden_states) and is_kernel_fused("gate_input"):
        gate_hidden_states = fused_message_gate_input(
            hidden_states, message, self.norm.eps, self.down_proj.weight.dtype
        )
    else:
        gate_hidden_states = torch.cat([self.norm(hidden_states), self.norm(message)], dim=-1)
        gate_hidden_states = gate_hidden_states.to(self.down_proj.weight.dtype)
    gate_hidden_states = self.down_proj(gate_hidden_states).float()
    forget_gate = torch.tanh(_gate_projection(self.forget_gate_proj, gate_hidden_states))
    message_gate = torch.tanh(_gate_projection(self.message_gate_proj, gate_hidden_states))
    if supports_fused_gate_lerp(hidden_states) and is_kernel_fused("gate_lerp"):
        return fused_gate_lerp(forget_gate, message_gate, hidden_states, message)
    return (1 - forget_gate) * hidden_states + message_gate * message


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages: a looped layer's four queries (query, key, value, MLP) attend over the previous
    pass's block states, as :func:`_block_attention_residual_forward`. Upstream hands them to the attention interface,
    which under ``inkling2_relative_flex`` would run the toolkit kernel on a call that has no heads. The read stays on
    the eager chain: the one-program kernel ran it at 0.43x to 0.62x of eager on an H200."""
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = self.query[loop_layer_idx].float()
    # [..., blocks, 4], normalized over the blocks -> [..., 4, hidden]
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked_states


def _message_read_forward(self, block_states, partial_block_states, loop_layer_idx):
    """:func:`_message_attention_residual_forward`, or under the shared read the pass's normed stack, which each looped
    layer forms its own messages from inside its checkpoint (see ``inkling2_message_read``)."""
    if shares_the_read(self, block_states):
        return shared_message_read(self, block_states, partial_block_states)
    return _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx)


def _linking_text_model_init(upstream):
    """Inkling-2-Mini's text model with each looped layer linked to its message module once the model is built."""

    @functools.wraps(upstream)
    def __init__(self, *args, **kwargs):
        upstream(self, *args, **kwargs)
        link_message_layers(self)

    __init__._links_message_layers = True
    return __init__


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``, which the model builds
    as two dense int64 ``[q_len, q_len]`` matrices held through the decoder loop (16 GiB at 32,768 tokens) while
    ``inkling2_relative_flex`` reads only their shape. Here it is a zero-stride view of that shape, and the eager bias
    rebuilds the values for its own layer."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)

    return get_relative_distance


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, the ``[batch, heads, q_len, rel_extent]`` logits in place of the dense
    ``[batch, heads, q_len, kv_len]`` bias the eager path adds."""

    def forward(self, hidden_states, relative_distance, position_ids):
        # A KV-cache decode step has fewer queries than keys and runs the eager attention.
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        relative_states = self.norm(relative_states, position_ids)
        # relative_states: [batch, q_len, num_heads, d_rel] -> [batch, num_heads, q_len, rel_extent]
        return (relative_states @ self.proj).transpose(1, 2)

    return forward


_DECODER_BODIES = {
    "Inkling2SlidingDecoderLayer": _sliding_decoder_forward,
    "Inkling2LoopSlidingDecoderLayer": _sliding_decoder_forward,
    "Inkling2FullDecoderLayer": _full_decoder_forward,
    "Inkling2LoopFullDecoderLayer": _full_decoder_forward,
    "Inkling2LoopSlidingLoopDecoderLayer": _sliding_loop_decoder_forward,
    "Inkling2LoopFullLoopDecoderLayer": _full_loop_decoder_forward,
}


def _decoder_layer_forward(upstream):
    """Sets what the layer's patched modules read for this call: whether the relative logits stay compact, and on each
    short convolution the ``position_ids`` of a full-sequence forward (None under a KV cache). Set per layer call, so
    a gradient-checkpoint recompute, which calls the layer again, sets it too, as does each pass of a looped layer.
    The body is the layer's forward with the residual casts fused, dispatched on the class; an unknown class falls back
    to upstream's un-fused forward."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        attention = self.self_attn
        attention.relative_position_bias.emits_compact_logits = (
            attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        )
        positions = kwargs.get("position_ids") if kwargs.get("cache") is None else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        try:
            args, kwargs = form_messages_in_call(self, args, kwargs)
            body = _DECODER_BODIES.get(type(self).__name__, lambda self, *a, **k: upstream(self, *a, **k))
            return body(self, *args, **kwargs)
        finally:
            for convolution in convolutions:
                convolution.document_positions = None

    return forward


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    if getattr(position_ids, ONE_DOCUMENT_ATTR, False):
        return ()
    cache = getattr(position_ids, _CROSSING_TAPS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _CROSSING_TAPS_ATTR, cache)
    if kernel_size not in cache:
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        taps = []
        for lag in range(1, kernel_size):
            tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
            if tokens.numel():
                taps.append((lag, tokens))
        cache[kernel_size] = tuple(taps)
    return cache[kernel_size]


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    positions = getattr(convolution, "document_positions", None)
    if hidden_states.shape[0] != 1 or positions is None or positions.dim() != 2 or positions.shape[0] != 1:
        return ()
    return crossing_taps(positions, convolution.conv_kernel_size)


def _convolution_positions(convolution, hidden_states: torch.Tensor) -> torch.Tensor:
    """One document position per token of a one-row call: the row's ``position_ids``, or its own index on a row that
    packs no documents, which reads as one document."""
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2 or positions.shape[0] != 1:
        return torch.arange(hidden_states.shape[1], device=hidden_states.device)
    return positions[0]


def _short_convolution_forward(upstream):
    """On a packed row, the upstream convolution less the taps that reach into the previous document, or the fused
    kernel from the mask to the residual where it runs; a row holding one document runs the upstream forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        if cache is None and kwargs.get("seq_idx") is None and is_kernel_fused("short_convolution"):
            # The kernel reads the weight by lag, upstream's conv1d stores it by window slot, so one flip serves the
            # call and torch carries the parameter's gradient back through it.
            weight = torch.flip(self.conv1d.weight.squeeze(1), (-1,))
            if supports_fused_short_convolution(hidden_states, weight):
                return fused_short_convolution(
                    hidden_states,
                    weight,
                    _convolution_positions(self, hidden_states),
                    None if conv_mask is None else conv_mask[0],
                    scale=1.0 / math.sqrt(self.conv_kernel_size + 1),
                )
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        weight = self.conv1d.weight.squeeze(1)
        out = inkling2_modeling.causal_conv1d_fn(context, weight, self.conv1d.bias)
        # Output t sums weight[:, K - 1 - lag] * x[t - lag]; remove the terms whose source token is another document's.
        for lag, tokens in taps:
            leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(input_dtype)

    return forward


def _dynamic_short_convolution_forward(upstream):
    """On a packed row, the upstream convolution with each tap's weight zeroed where it reaches into the previous
    document, or the fused kernel that builds the per-token weight plane on the way; a row holding one document runs
    the upstream forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        plane = None
        if cache is None and kwargs.get("seq_idx") is None and is_kernel_fused("dynamic_short_convolution"):
            # ``static_weight`` is stored by lag and the projection writes its taps by lag too, so the kernel reads
            # both planes as they are laid out. The eager chain below reuses the plane rather than projecting again.
            plane = (
                self.weight_proj(dynamic_input)
                .float()
                .view(hidden_states.shape[0], hidden_states.shape[1], self.num_heads, self.conv_kernel_size)
            )
            if supports_fused_dynamic_short_convolution(hidden_states, self.static_weight.t(), plane[0]):
                return fused_dynamic_short_convolution(
                    hidden_states,
                    self.static_weight.t(),
                    plane[0],
                    _convolution_positions(self, hidden_states),
                    None if conv_mask is None else conv_mask[0],
                    scale=1.0 / math.sqrt(2 * self.conv_kernel_size + 1),
                )
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        if plane is None:
            plane = self.weight_proj(dynamic_input).float().view(batch_size, seq_len, self.num_heads, kernel_size)
        dynamic_weights = plane.unsqueeze(3)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        # The tap at lag l reads the token l back, which is in this token's document only while l <= its position.
        positions = self.document_positions[0]
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        weights = weights * reach[None, :, None, None, :]

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    router = cls("TopKRouter")
    if router.forward is _router_forward:
        return
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
        "rms_norm": cls("RMSNorm").forward,
        "unweighted_rms_norm": cls("UnweightedRMSNorm").forward,
        "l2_clip": cls("L2Clip").forward,
        "scaled_l2_clip": cls("ScaledL2Clip").forward,
        "softcapped_swiglu": cls("SoftcappedSwiGLU").forward,
        "gated_output_projection": cls("GatedOutputProjection").forward,
    }
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(upstream["rms_norm"], ("self", "hidden_states"), "_rms_norm_forward")
    verify_upstream_parameters(
        upstream["unweighted_rms_norm"], ("self", "hidden_states"), "_unweighted_rms_norm_forward"
    )
    verify_upstream_parameters(upstream["l2_clip"], ("self", "hidden_states"), "_l2_clip_forward")
    verify_upstream_parameters(
        upstream["scaled_l2_clip"], ("self", "hidden_states", "position_ids"), "_scaled_l2_clip_forward"
    )
    verify_upstream_parameters(upstream["softcapped_swiglu"], ("self", "gate", "up"), "_swiglu_forward")
    verify_upstream_parameters(
        upstream["gated_output_projection"],
        ("self", "attn_output", "hidden_states"),
        "_gated_output_projection_forward",
    )
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    patch_layer_forward(router, _router_forward)
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    patch_layer_forward(
        cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"])
    )
    patch_layer_forward(cls("ShortConvolution"), _short_convolution_forward(upstream["short_convolution"]))
    patch_layer_forward(
        cls("DynamicShortConvolution"), _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
    )
    patch_layer_forward(cls("RMSNorm"), _rms_norm_forward(upstream["rms_norm"]))
    patch_layer_forward(cls("UnweightedRMSNorm"), _unweighted_rms_norm_forward(upstream["unweighted_rms_norm"]))
    patch_layer_forward(cls("L2Clip"), _l2_clip_forward(upstream["l2_clip"]))
    patch_layer_forward(cls("ScaledL2Clip"), _scaled_l2_clip_forward(upstream["scaled_l2_clip"]))
    patch_layer_forward(cls("SoftcappedSwiGLU"), _swiglu_forward(upstream["softcapped_swiglu"]))
    patch_layer_forward(
        cls("GatedOutputProjection"),
        _gated_output_projection_forward(upstream["gated_output_projection"]),
    )
    for name in decoder_layers:
        layer = cls(name)
        patch_layer_forward(layer, _decoder_layer_forward(layer.forward))


_NORM_CLASSES = (inkling2_modeling.Inkling2RMSNorm, inkling2_loop_modeling.Inkling2LoopRMSNorm)


def _rms_norm_layouts(model) -> set[tuple]:
    """``(device, x dtype, weight dtype, hidden, eps)`` of each weighted norm of ``model``; the unweighted norm shares
    the weighted one's hidden width, so warming the weighted kernel warms the same ``BLOCK`` the unweighted one takes."""
    return {
        (module.weight.device, model.dtype, module.weight.dtype, module.weight.numel(), float(module.variance_epsilon))
        for module in model.modules()
        if isinstance(module, _NORM_CLASSES)
    }


_CLIP_CLASSES = (inkling2_modeling.Inkling2ScaledL2Clip, inkling2_loop_modeling.Inkling2LoopScaledL2Clip)
_LOG_SCALED_CLASSES = (inkling2_modeling.Inkling2LogScaledL2Clip, inkling2_loop_modeling.Inkling2LoopLogScaledL2Clip)


def _l2_clip_layouts(model) -> set[tuple]:
    """``(device, x dtype, scale dtype, dim, threshold)`` of each clip of ``model``. A scaled clip reads the run
    dtype; its LogScaled parent hands its inner unscaled clip an fp32 tensor, so that clip compiles at fp32 too."""
    scaled = {
        (module.scale.device, model.dtype, module.scale.dtype, module.scale.shape[-1], float(module.threshold))
        for module in model.modules()
        if isinstance(module, _CLIP_CLASSES)
    }
    inner = {
        (module.scale.device, torch.float32, torch.float32, module.scale.shape[-1], float(module.l2_clip.threshold))
        for module in model.modules()
        if isinstance(module, _LOG_SCALED_CLASSES)
    }
    return scaled | inner


_SWIGLU_CLASSES = (inkling2_modeling.Inkling2Experts, inkling2_loop_modeling.Inkling2LoopExperts)


def _swiglu_layouts(model) -> set[tuple]:
    """``(device, x dtype, intermediate width, gate softcap, up softcap)`` of each expert stack's activation."""
    return {
        (
            module.gate_up_proj.device,
            model.dtype,
            module.intermediate_dim,
            float(module.act_fn.gate_softcap.softcap),
            float(module.act_fn.up_softcap.softcap),
        )
        for module in model.modules()
        if isinstance(module, _SWIGLU_CLASSES)
    }


def _gate_lerp_layouts(model) -> set[tuple]:
    return {
        (module.forget_gate_proj.weight.device, torch.float32, module.message_gate_proj.out_features)
        for module in model.modules()
        if isinstance(module, inkling2_loop_modeling.Inkling2LoopMessageGate)
    }


def _gate_input_layouts(model) -> set[tuple]:
    """``(device, x dtype, out dtype, hidden, eps)`` of each message gate's fused input: the gate reads its two halves
    at fp32 whatever the run dtype, and writes them at the projection's dtype, which is where upstream's cast narrows.
    The projection reads the two halves back to back, so its input width is twice the gate's."""
    return {
        (
            module.down_proj.weight.device,
            torch.float32,
            module.down_proj.weight.dtype,
            module.down_proj.weight.shape[-1] // 2,
            float(module.norm.eps),
        )
        for module in model.modules()
        if isinstance(module, inkling2_loop_modeling.Inkling2LoopMessageGate)
    }


_DECODER_LAYER_CLASSES = (
    inkling2_modeling.Inkling2SlidingDecoderLayer,
    inkling2_modeling.Inkling2FullDecoderLayer,
    inkling2_loop_modeling.Inkling2LoopSlidingDecoderLayer,
    inkling2_loop_modeling.Inkling2LoopFullDecoderLayer,
    inkling2_loop_modeling.Inkling2LoopSlidingLoopDecoderLayer,
    inkling2_loop_modeling.Inkling2LoopFullLoopDecoderLayer,
)
_GATED_OUTPUT_CLASSES = (
    inkling2_modeling.Inkling2GatedOutputProjection,
    inkling2_loop_modeling.Inkling2LoopGatedOutputProjection,
)


def _gated_output_layouts(model) -> set[tuple]:
    """``(device, x dtype, width)`` of each gated output projection; the gate and the gated attention output share the
    attention width ``num_heads * head_dim``, the output linear's input width."""
    return {
        (module.gate_proj.weight.device, model.dtype, module.linear.weight.shape[-1])
        for module in model.modules()
        if isinstance(module, _GATED_OUTPUT_CLASSES)
    }


def _residual_add_layouts(model) -> set[tuple]:
    """``(device, x dtype, width)`` of each decoder layer's residual adds, both ``hidden_size`` wide."""
    return {
        (module.post_attention_layernorm.weight.device, model.dtype, module.post_attention_layernorm.weight.numel())
        for module in model.modules()
        if isinstance(module, _DECODER_LAYER_CLASSES)
    }


def _block_attention_residual_layouts(model) -> set[tuple]:
    """``(device, x dtype, hidden, finished blocks, num_queries)`` of each block attention residual. The finished-block
    count and the query count are runtime arguments to the fused kernel, so one block count and one query count per width
    compile every layer's launch; one and three queries are the sliding and full decoders' inputs, both under the
    four-query tile."""
    return {
        (module.query.device, model.dtype, module.query.shape[-1], 1, module.query.numel() // module.query.shape[-1])
        for module in model.modules()
        if isinstance(module, inkling2_modeling.Inkling2BlockAttentionResidual)
    }


_BLOCK_RESIDUAL_CLASSES = (
    inkling2_modeling.Inkling2BlockAttentionResidual,
    inkling2_loop_modeling.Inkling2LoopBlockAttentionResidual,
)


def _block_residual_read_layouts(model) -> set[tuple]:
    """``(device, x dtype, hidden, num_queries)`` of each read ``HALO_INKLING2_ONE_QUERY_READ`` sends to the one-program
    kernel: a one-query block residual. Empty with the switch off (``HALO_INKLING2_ONE_QUERY_READ=0``)."""
    if not one_query_read_enabled():
        return set()
    layouts = set()
    for module in model.modules():
        if isinstance(module, _BLOCK_RESIDUAL_CLASSES) and module.query.dim() == 1:
            layouts.add((module.query.device, model.dtype, module.query.shape[-1], 1))
    return layouts


_ATTENTION_CLASSES = (
    inkling2_modeling.Inkling2SlidingAttention,
    inkling2_modeling.Inkling2FullAttention,
    inkling2_loop_modeling.Inkling2LoopSlidingAttention,
    inkling2_loop_modeling.Inkling2LoopFullAttention,
)


def _sink_rescale_layouts(model) -> set[tuple]:
    """``(device, x dtype, head width)`` of each attention layer's sink rescale."""
    return {
        (module.sink_proj.weight.device, model.dtype, module.head_dim)
        for module in model.modules()
        if isinstance(module, _ATTENTION_CLASSES)
    }


_CONVOLUTION_CLASSES = (
    inkling2_modeling.Inkling2ShortConvolution,
    inkling2_loop_modeling.Inkling2LoopShortConvolution,
)
_DYNAMIC_CONVOLUTION_CLASSES = (
    inkling2_modeling.Inkling2DynamicShortConvolution,
    inkling2_loop_modeling.Inkling2LoopDynamicShortConvolution,
)


def _short_convolution_layouts(model) -> set[tuple]:
    """``(device, x dtype, width, window)`` of each short convolution, its width the depthwise weight's channels."""
    return {
        (module.conv1d.weight.device, model.dtype, module.conv1d.weight.shape[0], module.conv_kernel_size)
        for module in model.modules()
        if isinstance(module, _CONVOLUTION_CLASSES)
    }


def _dynamic_short_convolution_layouts(model) -> set[tuple]:
    """``(device, x dtype, width, heads, window)`` of each dynamic short convolution; the width is the key/value width
    its static plane spans, and the per-token plane carries a tap per head."""
    return {
        (
            module.static_weight.device,
            model.dtype,
            module.static_weight.shape[1],
            module.num_heads,
            module.conv_kernel_size,
        )
        for module in model.modules()
        if isinstance(module, _DYNAMIC_CONVOLUTION_CLASSES)
    }


def _warm_inkling2_kernels(model) -> None:
    if not torch.cuda.is_available():
        return
    for layouts, warm in (
        (_rms_norm_layouts, warm_fused_rms_norm_kernels),
        (_l2_clip_layouts, warm_fused_l2_clip_kernels),
        (_swiglu_layouts, warm_fused_softcapped_swiglu_kernels),
        (_gate_lerp_layouts, warm_fused_gate_lerp_kernels),
        (_gate_input_layouts, warm_fused_gate_input_kernels),
        (_gated_output_layouts, warm_fused_gated_output_kernels),
        (_residual_add_layouts, warm_fused_residual_add_kernels),
        (_block_attention_residual_layouts, warm_fused_block_attention_residual_kernels),
        (_block_residual_read_layouts, _warm_few_query_reads),
        (_sink_rescale_layouts, warm_fused_sink_rescale_kernels),
        (_short_convolution_layouts, warm_fused_short_convolution_kernels),
        (_dynamic_short_convolution_layouts, warm_fused_dynamic_short_convolution_kernels),
    ):
        for device, *args in sorted(layouts(model), key=str):
            if device.type == "cuda":
                warm(device, *args)


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once; a misspelled ``HALO_UNFUSED_KERNELS`` raises here."""
    resolve_unfused_kernels()
    register_kernel_warmup(_warm_inkling2_kernels)
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    if message_residual.forward is not _message_read_forward:
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
    )
    patch_text_model(inkling2_modeling.Inkling2TextModel)
    text_model = inkling2_loop_modeling.Inkling2LoopTextModel
    patch_text_model(text_model)
    if not getattr(text_model.__init__, "_links_message_layers", False):
        text_model.__init__ = _linking_text_model_init(text_model.__init__)
    if message_residual.forward is not _message_read_forward:
        patch_layer_forward(message_residual, _message_read_forward)
        patch_layer_forward(message_gate, _message_gate_forward)
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)
