"""Inkling 2's fused L2 clip: the patch reaches both modeling modules (Inkling 2 and Mini's looped copy), keeps the
eager forward on CPU bit-identical to upstream, and gates the fused kernel to CUDA. The live path is the loader's order
(family patches, then Liger, then the model is built) and a training step: every L2 clip of the built model must
dispatch to the fused kernel, while Liger overrides the weighted norm, which is what dropped the RMS-norm lever. The
Triton kernel's own forward and backward against upstream are proven on GPU (``tests/gpu/kernels/test_inkling2_l2_clip.py``) and under
Triton's interpreter on CPU (``tests/cpu/kernels/test_inkling2_l2_clip.py``)."""

import importlib.util
from pathlib import Path

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels.l2_clip import supports_fused_l2_clip
from halo.model_loading.liger.dispatch import apply_liger_kernel
from halo.models.families import inkling2 as family
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

_HIDDEN = 32
_THRESHOLD = 8.0
_MODULES = [
    (inkling2_modeling, "Inkling2", "inkling2_text"),
    (inkling2_loop_modeling, "Inkling2Loop", "inkling2_loop_text"),
]
_IDS = ["inkling2", "inkling2_loop"]


def _pristine(module):
    """A second execution of the modeling module: patching replaces the imported class's forward process-wide, so
    an earlier test in the session may have installed ours."""
    spec = importlib.util.find_spec(module.__name__)
    pristine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pristine)
    return pristine


def _code_file(module) -> str:
    """The file of the forward a built instance runs: Liger's instance binding when there is one, else the
    class's. The patch's wrappers carry upstream's name and module through ``functools.wraps``, so only the code
    object tells which one a class runs."""
    bound = module.__dict__.get("forward")
    return Path((bound.func if bound is not None else module.forward).__code__.co_filename).name


@pytest.mark.parametrize(("modeling", "prefix"), [(m, p) for m, p, _ in _MODULES], ids=_IDS)
def test_the_patch_reaches_both_clips_of_each_module(modeling, prefix):
    apply_inkling2_patches()
    pristine = _pristine(modeling)
    for name in ("L2Clip", "ScaledL2Clip"):
        patched = getattr(modeling, prefix + name).forward
        assert Path(patched.__code__.co_filename) == Path(family.__file__)
        assert patched.__wrapped__.__qualname__ == getattr(pristine, prefix + name).forward.__qualname__


def test_supports_fused_l2_clip_holds_cuda_only():
    assert not supports_fused_l2_clip(torch.zeros(1, 8))
    assert not supports_fused_l2_clip(torch.zeros(1, 8, dtype=torch.bfloat16))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_the_unscaled_eager_fallback_is_bitwise(dtype):
    pristine = _pristine(inkling2_modeling)
    upstream = pristine.Inkling2L2Clip.forward
    module = inkling2_modeling.Inkling2L2Clip(_THRESHOLD)
    for spread in (0.1, 10.0):
        x = (torch.randn(2, 7, 4, _HIDDEN, generator=torch.Generator().manual_seed(3)) * spread).to(dtype)
        assert torch.equal(module(x), upstream(module, x))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_the_scaled_eager_fallback_is_bitwise(dtype):
    pristine = _pristine(inkling2_loop_modeling)
    upstream = pristine.Inkling2LoopScaledL2Clip.forward
    module = inkling2_loop_modeling.Inkling2LoopScaledL2Clip(4, _HIDDEN, _THRESHOLD)
    with torch.no_grad():
        module.scale.copy_(torch.randn(4, _HIDDEN, generator=torch.Generator().manual_seed(4)))
    module = module.to(dtype)
    for spread in (0.1, 10.0):
        x = (torch.randn(3, 5, 4, _HIDDEN, generator=torch.Generator().manual_seed(5)) * spread).to(dtype)
        assert torch.equal(module(x), upstream(module, x))


@pytest.mark.parametrize(("modeling", "prefix", "tiny"), _MODULES, ids=_IDS)
@pytest.mark.parametrize("liger", [True, False], ids=["liger", "no_liger"])
def test_a_training_step_dispatches_every_clip_to_the_fused_kernel(modeling, prefix, tiny, liger, monkeypatch):
    """The loader's order on the competition row's family: Liger is on by default and runs after the family patches,
    then the model is built. A training step reaches the fused dispatch from every clip; the weighted norm is Liger's."""
    monkeypatch.setattr(modeling, prefix + "RMSNorm", getattr(modeling, prefix + "RMSNorm"))
    apply_inkling2_patches()
    config = tiny_family_model(TINY_MOE_FAMILIES[tiny]).config
    if liger:
        applied = apply_liger_kernel(config, {"fused_linear_cross_entropy": False})
        assert applied["rms_norm"] is True
    model = tiny_family_model(TINY_MOE_FAMILIES[tiny])

    clips = {
        name: module
        for name, module in model.named_modules()
        if type(module).__name__ in (prefix + "L2Clip", prefix + "ScaledL2Clip")
    }
    assert clips, "the tiny model has no L2 clip"
    for name, module in clips.items():
        assert _code_file(module) == Path(family.__file__).name, name
    # Liger binds its native norm on every built weighted norm; without Liger the family patch stays.
    norms = [module for module in model.modules() if type(module).__name__ == prefix + "RMSNorm"]
    expected = "fused_modules.py" if liger else Path(family.__file__).name
    assert norms and all(_code_file(module) == expected for module in norms)

    # The fused kernel needs CUDA; recorders in its place show a training step reaches it from every clip.
    monkeypatch.setattr(family, "supports_fused_l2_clip", lambda x: True)
    monkeypatch.setattr(family, "fused_l2_clip", lambda x, threshold: x)
    monkeypatch.setattr(family, "fused_scaled_l2_clip", lambda x, scale, threshold: x)
    reached: dict[str, int] = dict.fromkeys(clips, 0)
    for name, module in clips.items():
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
    installed = inkling2_modeling.Inkling2L2Clip.forward
    apply_inkling2_patches()
    assert inkling2_modeling.Inkling2L2Clip.forward is installed


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
