"""When Gemma 4's decoder layer runs its chains on ``halo/kernels/rms_norm_add.py`` and what the patched forward
computes: the knob, the reasons a call falls back to upstream's own forward, the layer's wiring against upstream's
arithmetic with the kernels running under the interpreter, and the load-time warm-up's layouts.

The chains' own numbers, their launch geometry and their sm90 lowering live in
``tests/cpu/kernels/test_gemma4_fused_chains.py``.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling

from halo.models.families import gemma4
from halo.models.families.gemma4 import (
    apply_gemma4_patches,
    fused_chain_layouts,
    is_fused_chain_fusable,
    uses_fused_chains,
    warm_fused_chains,
)
from tests.common.gemma4_fused_chains import tiny_layer, upstream_layer_forward
from tests.common.repo import probe_findings

KNOB = "HALO_GEMMA4_FUSED_CHAINS"
_MARKER = "GEMMA4_FUSED_CHAIN_FINDINGS:"


@pytest.fixture(autouse=True)
def _installed(monkeypatch):
    """The knob is off unless a launch sets it, so these cases turn it on for themselves, probes included."""
    monkeypatch.setenv(KNOB, "1")
    apply_gemma4_patches()


class _States:
    """The attributes the fusable check reads of a hidden state plane, so the reasons about the plane itself are
    testable on a machine without a GPU."""

    def __init__(self, dtype: torch.dtype = torch.float32, shape=(2, 32), is_cuda: bool = True, contiguous=True):
        self.dtype, self.shape = dtype, torch.Size(shape)
        self.is_cuda, self._contiguous = is_cuda, contiguous

    def numel(self) -> int:
        return self.shape.numel()

    def is_contiguous(self) -> bool:
        return self._contiguous


def test_the_knob_is_off_by_default_and_read_per_call(monkeypatch):
    monkeypatch.delenv(KNOB, raising=False)
    assert not uses_fused_chains()
    for value, expected in (("1", True), ("0", False), ("true", True), ("off", False)):
        monkeypatch.setenv(KNOB, value)
        assert uses_fused_chains() is expected


def _hooked(layer) -> None:
    layer.post_attention_layernorm.register_forward_hook(lambda *_: None)


def _backward_hooked(layer) -> None:
    layer.pre_feedforward_layernorm.register_full_backward_hook(lambda *_: None)


def _weightless(layer) -> None:
    layer.post_feedforward_layernorm.with_scale = False


def _other_eps(layer) -> None:
    layer.post_feedforward_layernorm_2.eps = 1e-5


def _narrow_weight(layer) -> None:
    layer.post_attention_layernorm.weight = nn.Parameter(torch.ones(3))


def _scaling_router_norm(layer) -> None:
    layer.router.norm.with_scale = True


@pytest.mark.parametrize(
    ("mutate", "states", "reason"),
    [
        (lambda layer: None, _States(is_cuda=False), "off CUDA, empty or misshapen input"),
        (lambda layer: None, _States(shape=(0, 32)), "off CUDA, empty or misshapen input"),
        (lambda layer: None, _States(dtype=torch.float64), "hidden states in torch.float64 (bf16, fp16 or fp32)"),
        (lambda layer: None, _States(shape=(2, 8)), "hidden states of shape (2, 8), not contiguous rows of 32"),
        (lambda layer: None, _States(contiguous=False), "not contiguous rows of 32"),
        (_hooked, _States(), "a forward or backward hook on Gemma4RMSNorm"),
        (_backward_hooked, _States(), "a forward or backward hook on Gemma4RMSNorm"),
        (_weightless, _States(), "a weightless Gemma4RMSNorm in the chain"),
        (_other_eps, _States(), "a norm eps of 1e-05 where the layer's is 1e-06"),
        (_narrow_weight, _States(), "a norm weight of 3 where the hidden size is 32"),
        (_scaling_router_norm, _States(), "a router norm that scales"),
    ],
    ids=[
        "not-cuda",
        "empty-plane",
        "float64",
        "narrow-plane",
        "strided-plane",
        "hook",
        "backward-hook",
        "weightless-norm",
        "other-eps",
        "narrow-weight",
        "scaling-router-norm",
    ],
)
def test_every_unservable_call_names_its_reason(mutate, states, reason):
    """A layer the knob would take but that cannot run the kernels logs its reason once, so the fallback is never
    silently an eager layer in a run that meant to measure the kernels."""
    layer = tiny_layer()
    mutate(layer)
    assert reason in gemma4._unfusable_reason(layer, states)


def test_a_servable_layer_has_no_reason():
    assert gemma4._unfusable_reason(tiny_layer(), _States()) is None


def test_a_weight_this_rank_holds_a_shard_of_falls_back(monkeypatch):
    monkeypatch.setattr(gemma4, "kernel_weight", lambda *_: None)
    assert "a weight this rank holds only a shard of" in gemma4._unfusable_reason(tiny_layer(), _States())


def test_a_layer_that_can_run_is_fused_only_with_the_knob_on(monkeypatch):
    layer = tiny_layer()
    monkeypatch.setattr(gemma4, "_unfusable_reason", lambda *_: None)
    monkeypatch.setenv(KNOB, "0")
    assert not is_fused_chain_fusable(layer, _States())
    monkeypatch.setenv(KNOB, "1")
    assert is_fused_chain_fusable(layer, _States())


def test_the_knob_off_runs_upstreams_forward(monkeypatch):
    """Off the knob the layer is upstream's, exactly: the same arithmetic, so the two outputs are equal bit for bit,
    and none of the kernels is entered."""
    layer = tiny_layer(moe=True, ple=8)
    hidden = torch.randn(2, 5, layer.hidden_size, generator=torch.Generator().manual_seed(0))
    per_layer_input = torch.randn(2, 5, 8, generator=torch.Generator().manual_seed(1))
    entered = []
    monkeypatch.setattr(gemma4, "norm_add", lambda *args, **kwargs: entered.append("single"))
    monkeypatch.setattr(gemma4, "norm_dual_add", lambda *args, **kwargs: entered.append("dual"))
    monkeypatch.setattr(gemma4, "router_split", lambda *args, **kwargs: entered.append("router"))
    monkeypatch.setenv(KNOB, "0")
    with torch.no_grad():
        off_knob = layer(hidden, per_layer_input)
        upstream = upstream_layer_forward()(layer, hidden, per_layer_input)
    assert entered == []
    assert torch.equal(off_knob, upstream)


def test_install_is_idempotent_and_leaves_the_same_wrappers():
    """Two marked levels: the class's checkpoint wrapper and the fused forward under it, which is upstream's own
    function wrapped. A second install adds none, so the checkpointing wrapper stays the outermost one."""
    forward = gemma4_modeling.Gemma4TextDecoderLayer.forward
    apply_gemma4_patches()
    assert gemma4_modeling.Gemma4TextDecoderLayer.forward is forward
    marked = 0
    current = forward
    while getattr(current, "_halo_fused_chains", False):
        marked += 1
        current = current.__wrapped__
    assert marked == 2, "the checkpoint wrapper and the fused forward, and nothing else"
    assert current is not None and current.__name__ == "forward"


class _MovedForward(gemma4_modeling.Gemma4TextDecoderLayer):
    def forward(self, hidden_states, per_layer_input=None, shared_kv_states=None, extra=None):
        """The layer of a release that takes another input."""


def test_a_moved_upstream_signature_fails_install(monkeypatch):
    monkeypatch.setattr(gemma4_modeling, "Gemma4TextDecoderLayer", _MovedForward)
    with pytest.raises(RuntimeError, match="takes \\("):
        apply_gemma4_patches()


def test_the_warm_up_layout_is_the_layers_plane(monkeypatch):
    layer = tiny_layer(moe=False, ple=0)
    model = nn.Module()
    model.add_module("layer", layer)
    assert fused_chain_layouts(model) == {(layer.post_attention_layernorm.weight.device, torch.float32, 32, 1e-6)}


def test_the_warm_up_compiles_each_layout_for_its_own_dtype(monkeypatch):
    calls = []
    monkeypatch.setattr(gemma4, "warm_rms_norm_add_kernels", lambda *args: calls.append(args))
    monkeypatch.setattr(
        gemma4, "fused_chain_layouts", lambda *_: {(torch.device("cuda", 0), torch.bfloat16, 2048, 1e-6)}
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    warm_fused_chains(nn.Module())
    assert calls == [(torch.device("cuda", 0), torch.bfloat16, torch.bfloat16, 2048, 1e-6)]


def test_the_warm_up_compiles_nothing_off_cuda_or_off_the_knob(monkeypatch):
    calls = []
    monkeypatch.setattr(gemma4, "warm_rms_norm_add_kernels", lambda *args: calls.append(args))
    monkeypatch.setattr(
        gemma4, "fused_chain_layouts", lambda *_: {(torch.device("cuda", 0), torch.bfloat16, 2048, 1e-6)}
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    warm_fused_chains(nn.Module())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setenv(KNOB, "0")
    warm_fused_chains(nn.Module())
    assert calls == []


@pytest.mark.parametrize("ple", [0, 8])
@pytest.mark.parametrize("moe", [True, False])
def test_the_layer_matches_upstream_forward_and_backward(moe, ple):
    """The whole decoder layer, mixture of experts and per layer embeddings included, against upstream's forward with
    the kernels running under the interpreter: output, the gradient into the layer and every parameter's gradient."""
    probe = (
        "import os\n"
        'os.environ["TRITON_INTERPRET"] = "1"\n'
        "from tests.common.gemma4_fused_chains import layer_forward_findings\n"
        f"print({_MARKER!r} + layer_forward_findings({moe}, {ple}))\n"
    )
    assert probe_findings(probe, _MARKER) == []


def test_the_layer_comparison_catches_a_mis_wired_chain():
    """A chain that dropped the residual it adds would pass a comparison that could not fail."""
    probe = (
        "import os\n"
        'os.environ["TRITON_INTERPRET"] = "1"\n'
        "from tests.common.gemma4_fused_chains import layer_control_findings\n"
        f"print({_MARKER!r} + layer_control_findings())\n"
    )
    assert probe_findings(probe, _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
