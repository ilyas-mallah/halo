"""Toolkit patches for upstream Nemotron-H and its Radio vision tower: the Mamba scan on a fused Triton kernel, split per
document, and the two values no serving engine reads the way upstream's trainer does. Idempotent; a moved upstream
signature fails loud. The composite's head accessors, which change no forward, are set at import."""

import contextlib
import functools
import itertools
import logging
from collections.abc import Callable, Sequence
from types import ModuleType
from typing import NamedTuple, Protocol, cast

import peft.tuners.tuners_utils as peft_tuners_utils
import torch
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
import transformers.models.nemotron_h_omni.modeling_nemotron_h_omni as omni_modeling
import transformers.models.radio.modeling_radio as radio_modeling
from torch import nn
from transformers.integrations.accelerate import force_accelerate_hooks
from transformers.modeling_outputs import MoeModelOutputWithPast

from halo.kernels.mamba2_mixer import MixerShape, mamba2_mixer
from halo.kernels.mamba2_scan import mamba2_scan, scan_layout
from halo.models.attention.tensor_memo import TensorMemo
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.row_documents import row_documents
from halo.models.upstream.conversion_overrides import NEMOTRON_H_COMPOSITE_CLASS
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)


class _RowBoundaries(NamedTuple):
    """Where the documents of a batch of rows start, as the scan's offsets into the ``batch * length`` tokens, on the
    device and as the host copy the scan builds its chunk table from."""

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
    """Upstream's forward with no cache: the in projection, the fused mixer (conv, time step, scan and gated norm in one
    autograd function) and the out projection. Each document of a packed row starts from a zero state."""
    if self.activation != "silu":
        raise ValueError(f"The fused conv computes silu, not {self.activation!r}")
    if self.norm.group_size != self.intermediate_size // self.n_groups:
        raise ValueError("The fused norm takes one scan group's heads as a norm group")
    batch, length, _ = hidden_states.shape
    projected = self.in_proj(nemotron_modeling.apply_mask_to_padding_states(hidden_states, attention_mask))
    seq_idx = kwargs.get("seq_idx")
    boundaries = None if seq_idx is None else _row_boundaries(seq_idx)
    packed = boundaries if boundaries is not None and boundaries.documents > batch else None
    layout = scan_layout(
        batch,
        length,
        None if packed is None else packed.cu_seqlens,
        None if packed is None else packed.cu_seqlens_cpu,
        projected.device,
    )
    shape = MixerShape(
        self.num_heads,
        self.head_dim,
        self.n_groups,
        self.ssm_state_size,
        self.norm.variance_epsilon,
        length,
    )
    with torch.autocast(projected.device.type, enabled=False):
        normed = mamba2_mixer(
            projected,
            self.conv1d.weight.squeeze(1),
            self.conv1d.bias,
            self.dt_bias,
            -torch.exp(self.A_log.float()),
            self.D,
            self.norm.weight,
            shape,
            self.time_step_limit,
            seq_idx,
            layout,
            attention_mask,
            self.keep_scan_intermediates,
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
        # The checkpointing plan can trade kept scan intermediates for recompute.
        self.keep_scan_intermediates = True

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


class RowGroupSchedule(Protocol):
    """What :func:`forward_row_groups` asks of the caller that runs its row groups beside each other."""

    def begin(self, hidden: list[torch.Tensor]) -> list[torch.Tensor]: ...

    def prepare_layer(self, layer: nn.Module) -> None: ...

    def lane(self, index: int) -> contextlib.AbstractContextManager: ...

    def end(self, hidden: list[torch.Tensor]) -> list[torch.Tensor]: ...


def forward_row_groups(
    backbone: nn.Module,
    row_counts: Sequence[int],
    schedule: RowGroupSchedule,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    layer_kwargs: dict | None = None,
) -> MoeModelOutputWithPast:
    """``NemotronHModel.forward`` with the rows cut into groups of ``row_counts`` whose layers run interleaved: group 0's
    layer ``i``, then group 1's, and so on, each inside ``schedule.lane``. Rows never meet before the head, so the hidden
    state is the one a single batch gives, up to kernel summation order. No cache; ``layer_kwargs`` (flags and numbers,
    nothing cut by row) reach every layer as the stock forward passes them."""
    embeds = backbone.embeddings(input_ids)
    if position_ids is None:
        position_ids = torch.arange(embeds.shape[1], device=embeds.device).unsqueeze(0)
    bounds = list(itertools.accumulate(row_counts, initial=0))
    rows = [slice(start, stop) for start, stop in itertools.pairwise(bounds)]
    hidden = [embeds[group] for group in rows]
    masks = []
    for group, part in zip(rows, hidden, strict=True):
        mask_kwargs = {
            "config": backbone.config,
            "inputs_embeds": part,
            "attention_mask": None if attention_mask is None else attention_mask[group],
            "cache": None,
            "position_ids": position_ids,
        }
        masks.append(
            {
                "full_attention": nemotron_modeling.create_causal_mask(**mask_kwargs),
                "linear_attention": nemotron_modeling.create_recurrent_attention_mask(**mask_kwargs),
            }
        )
    hidden = schedule.begin(hidden)
    for layer in backbone.layers:
        schedule.prepare_layer(layer)
        for index, part in enumerate(hidden):
            with schedule.lane(index):
                hidden[index] = layer(
                    part,
                    attention_mask=masks[index].get(layer.block_type),
                    position_ids=position_ids,
                    cache=None,
                    use_cache=False,
                    **(layer_kwargs or {}),
                )
    hidden = schedule.end(hidden)
    return MoeModelOutputWithPast(last_hidden_state=backbone.norm_f(torch.cat(hidden)), cache=None)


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
    # Each feeds the block's residual add alone: the last projection of the Mamba, attention and dense MLP mixers, and
    # the MoE shared expert's.
    nemotron_modeling.NemotronHBlock.UNREAD_RECOMPUTE_OUTPUTS = (
        "mixer.out_proj",
        "mixer.o_proj",
        "mixer.down_proj",
        "mixer.shared_experts.down_proj",
    )
    _patch_radio_layer_scale()
    _patch_peft_mamba_target_check(peft_mamba_check)
    if is_global_main_process():
        logger.info(
            "Patched Nemotron-H's Mamba scan onto the Triton scan, its time-step limit, Radio's lambda1, and PEFT's "
            "Mamba target check to admit out_proj"
        )
