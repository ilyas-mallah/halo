"""Inkling 2's fused softcapped SwiGLU: the patch reaches both modeling modules (Inkling 2 and Mini's looped copy),
keeps the eager forward on CPU bit-identical to upstream, and gates the fused kernel to CUDA. The Triton kernel's own
forward and both gradients against upstream are proven under Triton's interpreter on CPU
(``tests/cpu/kernels/test_inkling2_softcapped_swiglu.py``) and on GPU (``tests/gpu/kernels/test_inkling2_softcapped_swiglu.py``)."""

import importlib.util
from pathlib import Path

import pytest
import torch
import transformers.models.inkling2.configuration_inkling2 as inkling2_config
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.configuration_inkling2_loop as inkling2_loop_config
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels.softcapped_swiglu import supports_fused_softcapped_swiglu
from halo.models.families import inkling2 as family
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

_MODULES = [
    (inkling2_modeling, inkling2_config, "Inkling2", "inkling2_text", "Inkling2TextConfig"),
    (inkling2_loop_modeling, inkling2_loop_config, "Inkling2Loop", "inkling2_loop_text", "Inkling2LoopTextConfig"),
]
_IDS = ["inkling2", "inkling2_loop"]


def _pristine(module):
    spec = importlib.util.find_spec(module.__name__)
    pristine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pristine)
    return pristine


def _eager(gate: torch.Tensor, up: torch.Tensor, gate_softcap: float, up_softcap: float) -> torch.Tensor:
    input_dtype = gate.dtype
    gate, up = gate.float(), up.float()
    return (
        torch.tanh(gate / gate_softcap) * gate_softcap * torch.sigmoid(gate) * torch.tanh(up / up_softcap) * up_softcap
    ).to(input_dtype)


@pytest.mark.parametrize(("modeling", "config", "prefix"), [(m, c, p) for m, c, p, _t, _tc in _MODULES], ids=_IDS)
def test_the_patch_reaches_both_swiglus_of_each_module(modeling, config, prefix):
    apply_inkling2_patches()
    pristine = _pristine(modeling)
    patched = getattr(modeling, prefix + "SoftcappedSwiGLU").forward
    assert Path(patched.__code__.co_filename) == Path(family.__file__)
    assert patched.__wrapped__.__qualname__ == getattr(pristine, prefix + "SoftcappedSwiGLU").forward.__qualname__


def test_supports_fused_softcapped_swiglu_holds_cuda_only():
    assert not supports_fused_softcapped_swiglu(torch.zeros(1, 8))
    assert not supports_fused_softcapped_swiglu(torch.zeros(1, 8, dtype=torch.bfloat16))


@pytest.mark.parametrize(
    ("modeling", "config", "prefix", "tiny", "text_config"),
    [(m, c, p, t, tc) for m, c, p, t, tc in _MODULES],
    ids=_IDS,
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_the_eager_fallback_is_bitwise(modeling, config, prefix, tiny, text_config, dtype):
    apply_inkling2_patches()
    pristine = _pristine(modeling)
    upstream = getattr(pristine, prefix + "SoftcappedSwiGLU").forward
    module = getattr(modeling, prefix + "SoftcappedSwiGLU")(getattr(config, text_config)())
    for spread in (0.5, 8.0):
        gen = torch.Generator().manual_seed(3)
        gate = (torch.randn(2, 7, 64, generator=gen) * spread).to(dtype)
        up = (torch.randn(2, 7, 64, generator=gen) * spread).to(dtype)
        assert torch.equal(module(gate, up), upstream(module, gate, up))


@pytest.mark.parametrize(("modeling", "config", "prefix", "tiny", "text_config"), _MODULES, ids=_IDS)
def test_a_training_step_dispatches_every_swiglu_to_the_fused_kernel(
    modeling, config, prefix, tiny, text_config, monkeypatch
):
    apply_inkling2_patches()
    model = tiny_family_model(TINY_MOE_FAMILIES[tiny])

    swiglus = {
        name: module for name, module in model.named_modules() if type(module).__name__ == prefix + "SoftcappedSwiGLU"
    }
    assert swiglus, "the tiny model has no softcapped SwiGLU"

    monkeypatch.setattr(family, "supports_fused_softcapped_swiglu", lambda x: True)
    monkeypatch.setattr(family, "fused_softcapped_swiglu", _eager)
    reached: dict[str, int] = dict.fromkeys(swiglus, 0)
    for name, module in swiglus.items():
        forward = module.forward
        module.forward = lambda *args, _name=name, _forward=forward, **kwargs: (
            reached.__setitem__(_name, reached[_name] + 1),
            _forward(*args, **kwargs),
        )[1]

    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    ids = torch.randint(3, 500, (1, 40))
    model(input_ids=ids, labels=ids).loss.backward()
    assert all(count > 0 for count in reached.values()), reached


def test_apply_is_idempotent():
    apply_inkling2_patches()
    installed = inkling2_modeling.Inkling2SoftcappedSwiGLU.forward
    apply_inkling2_patches()
    assert inkling2_modeling.Inkling2SoftcappedSwiGLU.forward is installed


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
