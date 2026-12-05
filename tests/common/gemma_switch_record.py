"""The record of a Gemma 4 tree with every lever switch unset: the tiny composite's graph digest, the family patch
result, the rotary function, the optimizer's launch width per capability and the head request the dispatch makes.
It imports nothing a lever branch adds, so the same file runs on gemma-short-input and on the integration tree."""

import copy
import hashlib
import os
from unittest.mock import patch

import torch
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling

from halo.model_loading.liger import dispatch
from halo.model_loading.liger.applier import LigerApplier
from halo.model_loading.liger.multimodal_head import LIGER_WRAPPER_HEAD_ATTR
from halo.model_loading.model_preparation import apply_family_patches
from halo.optimizers import adamw_bf16
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES, tiny_family_model

SWITCHES = (
    "HALO_LIGER_FUSED_HEAD",
    "HALO_GEMMA_ADAMW_HOPPER",
    "HALO_GEMMA4_FUSED_QKV",
    "HALO_GEMMA_KH1",
    "HALO_EMBED_GATHER_HOIST",
    "HALO_GEMMA4_FUSED_CHAINS",
    "HALO_EP_SHARED_OVERLAP",
    "HALO_SFT_SKIP_PLANE_METRICS",
    "HALO_ROUTE_SORT_NARROW_KEYS",
    "HALO_EP_PLACEMENT_WARMUP",
    "HALO_GEMMA_DEFERRED_WGRAD",
    "HALO_EP_PLACEMENT_PROBE",
    "HALO_CUDA_MAX_CONNECTIONS",
)
CAPABILITIES = ((8, 0), (9, 0), (10, 0), (10, 3), (12, 0))


def _digest(lines: list[str]) -> str:
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def tiny_gemma_model():
    torch.manual_seed(0)
    return tiny_family_model(TINY_MOE_VLM_FAMILIES["gemma4"], overrides={"final_logit_softcapping": 30.0}).to(
        torch.bfloat16
    )


def _graph(model) -> dict:
    modules = [f"{name}|{type(m).__module__}.{type(m).__qualname__}" for name, m in model.named_modules()]
    params = [f"{name}|{tuple(p.shape)}|{p.dtype}|{p.requires_grad}" for name, p in model.named_parameters()]
    return {
        "modules": len(modules),
        "modules_sha": _digest(modules),
        "parameters": len(params),
        "parameters_sha": _digest(params),
    }


def _launch_widths() -> dict:
    widths = {}
    for capability in CAPABILITIES:
        adamw_bf16._tensors_per_launch.cache_clear()
        with patch.object(torch.cuda, "get_device_capability", lambda device=None, found=capability: found):
            widths[f"{capability[0]}.{capability[1]}"] = adamw_bf16._tensors_per_launch(torch.device("cuda", 0))
    adamw_bf16._tensors_per_launch.cache_clear()
    return widths


class _Recorder(LigerApplier):
    def __init__(self, spec):
        super().__init__(spec)
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return []


def _head_request() -> dict:
    """What the dispatch asks of Liger for a Gemma 4 composite when no config or environment asks for the head."""
    recorder = _Recorder(dispatch._TOOLKIT_LIGER_APPLIERS["gemma4_text"].spec)
    config = copy.deepcopy(tiny_gemma_model().config)
    with patch.dict(dispatch._TOOLKIT_LIGER_APPLIERS, {"gemma4_text": recorder}):
        applied = dispatch.apply_liger_kernel(config, {})
    assert recorder.calls == [applied]
    return {
        "flags": [[key, repr(value)] for key, value in sorted(applied.items())],
        "head_attr": repr(getattr(config, LIGER_WRAPPER_HEAD_ATTR, None)),
    }


def switch_off_record() -> dict:
    """The graph, family patch result, rotary function, optimizer widths and head request with every switch unset."""
    with patch.dict(os.environ):
        for name in SWITCHES:
            os.environ.pop(name, None)
        model = tiny_gemma_model()
        patched = apply_family_patches(model.config, "sdpa")
        rotary = gemma4_modeling.apply_rotary_pos_emb
        return {
            "graph": _graph(model),
            "family_patches": repr(patched),
            "rotary": f"{rotary.__module__}.{rotary.__qualname__}",
            "launch_width": _launch_widths(),
            "head_request": _head_request(),
        }
