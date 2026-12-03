"""Inkling-2-Mini's fused gate lerp: the patch reaches the loop module's message gate, keeps the eager mix on CPU
bit-identical to upstream, and gates the fused kernel to CUDA. A training step dispatches every message gate to the
fused kernel. The Triton kernel's own forward and four gradients against upstream are proven on GPU
(``tests/gpu/kernels/test_inkling2_gate_lerp.py``) and under Triton's interpreter on CPU
(``tests/cpu/kernels/test_inkling2_gate_lerp.py``)."""

import importlib.util
from pathlib import Path

import pytest
import torch
import transformers.models.inkling2_loop.configuration_inkling2_loop as inkling2_loop_config
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels.gate_lerp import supports_fused_gate_lerp
from halo.models.families import inkling2 as family
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

_HIDDEN = 64


def _pristine(module):
    spec = importlib.util.find_spec(module.__name__)
    pristine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pristine)
    return pristine


def _eager(forget: torch.Tensor, gain: torch.Tensor, hidden: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    return (1.0 - forget) * hidden + gain * message


def test_the_patch_reaches_the_message_gate():
    apply_inkling2_patches()
    patched = inkling2_loop_modeling.Inkling2LoopMessageGate.forward
    assert Path(patched.__code__.co_filename) == Path(family.__file__)
    assert patched.__qualname__ == "_message_gate_forward"


def test_supports_fused_gate_lerp_holds_cuda_only():
    assert not supports_fused_gate_lerp(torch.zeros(1, 8))
    assert not supports_fused_gate_lerp(torch.zeros(1, 8, dtype=torch.bfloat16))


def test_the_eager_fallback_is_bitwise():
    apply_inkling2_patches()
    pristine = _pristine(inkling2_loop_modeling)
    upstream = pristine.Inkling2LoopMessageGate.forward
    config = inkling2_loop_config.Inkling2LoopTextConfig(hidden_size=_HIDDEN, loop_gate_rank=8)
    module = inkling2_loop_modeling.Inkling2LoopMessageGate(config)
    gen = torch.Generator().manual_seed(3)
    hidden = torch.randn(2, 5, _HIDDEN, generator=gen)
    message = torch.randn(2, 5, _HIDDEN, generator=gen)
    assert torch.equal(module(hidden, message), upstream(module, hidden, message))


def test_a_training_step_dispatches_every_message_gate_to_the_fused_kernel(monkeypatch):
    apply_inkling2_patches()
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])

    gates = {
        name: module
        for name, module in model.named_modules()
        if type(module).__name__ == "Inkling2LoopMessageGate"
    }
    assert gates, "the tiny loop model has no message gate"

    monkeypatch.setattr(family, "supports_fused_gate_lerp", lambda x: True)
    monkeypatch.setattr(family, "fused_gate_lerp", _eager)
    reached: dict[str, int] = dict.fromkeys(gates, 0)
    for name, module in gates.items():
        forward = module.forward
        module.forward = lambda *args, _name=name, _forward=forward, **kwargs: (
            reached.__setitem__(_name, reached[_name] + 1), _forward(*args, **kwargs)
        )[1]

    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    ids = torch.randint(3, 500, (1, 40))
    model(input_ids=ids, labels=ids).loss.backward()
    assert all(count > 0 for count in reached.values()), reached


def test_apply_is_idempotent():
    apply_inkling2_patches()
    installed = inkling2_loop_modeling.Inkling2LoopMessageGate.forward
    apply_inkling2_patches()
    assert inkling2_loop_modeling.Inkling2LoopMessageGate.forward is installed


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
