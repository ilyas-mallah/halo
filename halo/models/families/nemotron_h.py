"""Toolkit patches for upstream Nemotron-H and its Radio vision tower: the Mamba scan on a Triton kernel, split per
document, and the two values no serving engine reads the way upstream's trainer does. Idempotent; a moved upstream
signature fails loud. The composite's head accessors, which change no forward, are set at import."""

import functools
import itertools
import logging
from collections.abc import Callable
from types import ModuleType
from typing import NamedTuple, cast

import peft.tuners.tuners_utils as peft_tuners_utils
import torch
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
import transformers.models.nemotron_h_omni.modeling_nemotron_h_omni as omni_modeling
import transformers.models.radio.modeling_radio as radio_modeling
from torch import nn
from transformers.integrations.accelerate import force_accelerate_hooks

from halo.kernels.mamba2_conv import causal_conv1d_silu
from halo.kernels.mamba2_gated_norm import gated_group_rms_norm
from halo.kernels.mamba2_triton import mamba2_scan, warm_mamba2_scan
from halo.models.attention.tensor_memo import TensorMemo
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.row_documents import row_documents
from halo.models.upstream.conversion_overrides import NEMOTRON_H_COMPOSITE_CLASS
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)


class _RowBoundaries(NamedTuple):
    """Where the documents of a batch of rows start, as the scan's offsets into the ``batch * length`` tokens, on the
    device and as the host copy the scan reads its chunk grid from."""

    documents: int
    cu_seqlens: torch.Tensor
    cu_seqlens_cpu: torch.Tensor


def _resolve_row_boundaries(seq_idx: torch.Tensor) -> _RowBoundaries:
    batch, length = seq_idx.shape
    documents = row_documents(seq_idx, None, batch, length, seq_idx.device)
    cu_seqlens_cpu = torch.tensor([0, *itertools.accumulate(d.stop - d.start for d in documents)])
    return _RowBoundaries(len(documents), cu_seqlens_cpu.to(seq_idx.device), cu_seqlens_cpu)


# Every Mamba layer of a forward and its recompute read one host copy of the row's boundaries.
_row_boundaries = cast(Callable[[torch.Tensor], _RowBoundaries], TensorMemo(_resolve_row_boundaries))


@functools.wraps(nemotron_modeling.mamba2_chunk_scan)
def _document_chunk_scan(
    hidden_states,
    dt,
    A,
    B,
    C,
    chunk_size,
    D,
    dt_bias,
    initial_states,
    dt_softplus,
    dt_limit,
    return_final_states,
    seq_idx=None,
    **_kwargs,
):
    """Autocast off, as it would run the scan's fp32 decay and state in bf16. A row of one document takes no offsets."""
    with torch.autocast(hidden_states.device.type, enabled=False):
        boundaries = None if seq_idx is None else _row_boundaries(seq_idx)
        packed = boundaries if boundaries is not None and boundaries.documents > hidden_states.shape[0] else None
        if packed is not None and (initial_states is not None or return_final_states):
            raise ValueError(
                "A row holding several documents has no one state to carry through a cache; seq_idx marks "
                "training rows, which take none."
            )
        output, final_state = mamba2_scan(
            hidden_states,
            dt,
            A,
            B,
            C,
            D=D,
            dt_bias=dt_bias,
            dt_softplus=dt_softplus,
            dt_limit=dt_limit,
            initial_states=initial_states,
            return_final_states=return_final_states,
            cu_seqlens=packed.cu_seqlens if packed is not None else None,
            cu_seqlens_cpu=packed.cu_seqlens_cpu if packed is not None else None,
        )
    return (output, final_state) if return_final_states else output


def _no_fused_scan(*_args, **_kwargs) -> None:
    """The mixer's own path, so the fused kernel a later ``mamba-ssm`` install would select cannot read ``in_proj`` and
    ``out_proj`` past their adapters, or refuse ``seq_idx``."""
    return None


@force_accelerate_hooks("conv1d")
def _mixer_forward_without_cache(self, hidden_states, attention_mask, **kwargs):
    """Upstream's forward with no cache, its skip add, silu gate and group RMSNorm one kernel pair in place of the dozen
    eager ops: the scan returns its output without the ``D`` skip, and the epilogue adds it."""
    batch, length, _ = hidden_states.shape
    dtype = hidden_states.dtype
    projected = self.in_proj(nemotron_modeling.apply_mask_to_padding_states(hidden_states, attention_mask))
    gate, conv_input, dt = projected.split([self.intermediate_size, self.conv_dim, self.num_heads], dim=-1)
    if self.activation != "silu":
        raise ValueError(f"The fused conv computes silu, not {self.activation!r}")
    conv_output = causal_conv1d_silu(
        conv_input, self.conv1d.weight.squeeze(1), self.conv1d.bias, kwargs.get("seq_idx")
    )
    conv_output = nemotron_modeling.apply_mask_to_padding_states(conv_output, attention_mask)
    group_width = self.n_groups * self.ssm_state_size
    x, B, C = torch.split(conv_output, [self.intermediate_size, group_width, group_width], dim=-1)
    x = x.view(batch, length, self.num_heads, self.head_dim)
    scan_output = nemotron_modeling.mamba2_chunk_scan(
        x,
        dt,
        -torch.exp(self.A_log.float()),
        B.view(batch, length, self.n_groups, self.ssm_state_size),
        C.view(batch, length, self.n_groups, self.ssm_state_size),
        chunk_size=self.chunk_size,
        D=None,
        z=None,
        return_final_states=False,
        dt_bias=self.dt_bias,
        dt_softplus=True,
        initial_states=None,
        dt_limit=self.time_step_limit,
        **kwargs,
    )
    normed = gated_group_rms_norm(
        scan_output,
        gate,
        self.norm.weight,
        self.norm.variance_epsilon,
        self.norm.group_size,
        dtype,
        skip_input=x,
        skip_scale=self.D,
        head_dim=self.head_dim,
    )
    return self.out_proj(normed)


def _patch_mamba_mixer() -> None:
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    original_init, original_forward = mixer_cls.__init__, mixer_cls.forward

    @functools.wraps(original_init)
    def __init__(self, config, *args, **kwargs):
        original_init(self, config, *args, **kwargs)
        # Upstream clamps at ``time_step_min``; both engines apply (0, inf) whether a release declares it or not.
        self.time_step_limit = tuple(config.time_step_limit)

    @functools.wraps(original_forward)
    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        if not isinstance(self.conv1d, nn.Conv1d):
            raise TypeError(
                f"Nemotron-H's Mamba mixer reads conv1d.weight directly, so the {type(self.conv1d).__name__} on it "
                f"would be bypassed. Leave conv1d out of lora_target_modules; in_proj and out_proj take adapters."
            )
        if cache is not None or not hidden_states.is_cuda:
            return original_forward(self, hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
        return _mixer_forward_without_cache(self, hidden_states, attention_mask, **kwargs)

    mixer_cls.__init__ = __init__
    patch_layer_forward(mixer_cls, forward)


def _warm_mamba_mixers(model: nn.Module) -> None:
    layouts = set()
    for module in model.modules():
        if isinstance(module, nemotron_modeling.NemotronHMamba2Mixer):
            weight = module.in_proj.weight
            if weight.is_cuda:
                shape = (module.num_heads, module.head_dim, module.n_groups, module.ssm_state_size)
                layouts.add((weight.device, torch.bfloat16, *shape))
                if weight.dtype in (torch.float16, torch.float32):
                    layouts.add((weight.device, weight.dtype, *shape))
    for layout in sorted(layouts, key=str):
        warm_mamba2_scan(*layout)


def _require_peft_mamba_target_check():
    check = getattr(peft_tuners_utils, "_check_lora_target_modules_mamba", None)
    if check is None:
        raise RuntimeError(
            "peft.tuners.tuners_utils defines no _check_lora_target_modules_mamba in this peft release, but the "
            "toolkit's replacement (apply_nemotron_h_patches) wraps it to let LoRA on Nemotron-H's out_proj past "
            "PEFT's Mamba target check: re-derive it on this release's target check."
        )
    return check


def _patch_peft_mamba_target_check(stock_check) -> None:
    """PEFT refuses LoRA on ``out_proj`` of every Mamba model type, as a fused scan reads its weight past the adapter;
    with that scan pinned off (:func:`_no_fused_scan`) the mixer calls it as a module. ``conv1d`` stays refused."""

    @functools.wraps(stock_check)
    def check(peft_config, model, target_name):
        if target_name == "out_proj" and getattr(getattr(model, "config", None), "model_type", None) == "nemotron_h":
            return
        stock_check(peft_config, model, target_name)

    peft_tuners_utils._check_lora_target_modules_mamba = check


def _patch_radio_layer_scale() -> None:
    """The release stores no ``lambda1`` and neither engine reads one, so a trained value would serve as 1.0. A buffer,
    since an eager load of a checkpoint carrying it would turn a frozen parameter trainable again."""
    scale_cls = radio_modeling.RadioLayerScale
    original_init = scale_cls.__init__

    @functools.wraps(original_init)
    def __init__(self, config):
        original_init(self, config)
        self.register_buffer("lambda1", self._parameters.pop("lambda1").data)

    scale_cls.__init__ = __init__


def _composite_output_embeddings(self) -> nn.Module:
    return self.language_model.get_output_embeddings()


def _set_composite_output_embeddings(self, new_embeddings: nn.Module) -> None:
    self.language_model.set_output_embeddings(new_embeddings)


def set_composite_head_accessors(module: ModuleType) -> None:
    """On the composite ``module`` defines, transformers' or the release's own file an export carries. Upstream's
    accessors look for ``lm_head`` on the composite, which holds it under ``language_model``: a reader would find no
    head, and a resize would grow the embedding alone."""
    composite = getattr(module, NEMOTRON_H_COMPOSITE_CLASS, None)
    if isinstance(composite, type):
        composite.get_output_embeddings = _composite_output_embeddings
        composite.set_output_embeddings = _set_composite_output_embeddings


# At import, as a tool resizing a checkpoint takes no family patch.
set_composite_head_accessors(omni_modeling)


def apply_nemotron_h_patches() -> None:
    if nemotron_modeling.mamba2_chunk_scan is _document_chunk_scan:
        return
    patch = "apply_nemotron_h_patches"
    verify_upstream_parameters(
        nemotron_modeling.mamba2_chunk_scan,
        (
            "hidden_states",
            "dt",
            "A",
            "B",
            "C",
            "chunk_size",
            "D",
            "dt_bias",
            "initial_states",
            "dt_softplus",
            "dt_limit",
            "return_final_states",
            "kwargs",
        ),
        patch,
    )
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    verify_upstream_parameters(mixer_cls.__init__, ("self", "config", "layer_idx", "initialize_mixer_weights"), patch)
    verify_upstream_parameters(
        mixer_cls.forward, ("self", "hidden_states", "cache", "attention_mask", "kwargs"), patch
    )
    verify_upstream_parameters(radio_modeling.RadioLayerScale.__init__, ("self", "config"), patch)
    peft_mamba_check = _require_peft_mamba_target_check()
    verify_upstream_parameters(peft_mamba_check, ("peft_config", "model", "target_name"), patch)
    nemotron_modeling.mamba2_chunk_scan = _document_chunk_scan
    nemotron_modeling.mamba2_split_conv1d_scan_combined = _no_fused_scan
    _patch_mamba_mixer()
    register_kernel_warmup(_warm_mamba_mixers)
    _patch_radio_layer_scale()
    _patch_peft_mamba_target_check(peft_mamba_check)
    if is_global_main_process():
        logger.info(
            "Patched Nemotron-H's Mamba scan onto Triton, its time-step limit, Radio's lambda1, and PEFT's "
            "Mamba target check to admit out_proj"
        )
