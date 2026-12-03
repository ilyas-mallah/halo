"""The Inkling 2 fusion stack in the loader's order (family patches, Liger, then the model is built): one training step
of each family's tiny model must reach every fused kernel (L2 clip, softcapped SwiGLU, and the gate mix on Mini) while
Liger keeps the weighted norm. Each kernel's own numerics are proven in its kernel test."""

import pytest
import torch

from halo.model_loading.liger.dispatch import apply_liger_kernel
from halo.models.families import inkling2 as family
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

_SUPPORTS = ("supports_fused_l2_clip", "supports_fused_softcapped_swiglu", "supports_fused_gate_lerp")


def _eager_swiglu(gate, up, gate_softcap, up_softcap):
    gate, up = gate.float(), up.float()
    out = (
        torch.tanh(gate / gate_softcap) * gate_softcap * torch.sigmoid(gate) * torch.tanh(up / up_softcap) * up_softcap
    )
    return out.to(gate.dtype)


def _eager_gate_lerp(forget, gain, hidden, message):
    return (1.0 - forget) * hidden + gain * message


@pytest.mark.parametrize(
    ("tiny", "expected"),
    [("inkling2_text", {"l2", "swiglu"}), ("inkling2_loop_text", {"l2", "swiglu", "gate"})],
)
def test_a_training_step_reaches_every_fused_kernel_under_liger(tiny, expected, monkeypatch):
    apply_inkling2_patches()
    config = tiny_family_model(TINY_MOE_FAMILIES[tiny]).config
    assert apply_liger_kernel(config)["rms_norm"] is True
    model = tiny_family_model(TINY_MOE_FAMILIES[tiny])

    reached = dict.fromkeys(("l2", "swiglu", "gate"), 0)

    def recorder(key, eager):
        def run(*args, **kwargs):
            reached[key] += 1
            return eager(*args, **kwargs)

        return run

    for name in _SUPPORTS:
        monkeypatch.setattr(family, name, lambda x: True)
    monkeypatch.setattr(family, "fused_l2_clip", recorder("l2", lambda x, threshold: x))
    monkeypatch.setattr(family, "fused_scaled_l2_clip", lambda x, scale, threshold: x)
    monkeypatch.setattr(family, "fused_softcapped_swiglu", recorder("swiglu", _eager_swiglu))
    monkeypatch.setattr(family, "fused_gate_lerp", recorder("gate", _eager_gate_lerp))

    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    ids = torch.randint(3, 500, (1, 40))
    model(input_ids=ids, labels=ids).loss.backward()
    assert {key for key, count in reached.items() if count} == expected, reached


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
