"""The levers stacked on the Gemma entry (KH1, the embedding gather hoist, the fused norm and add chain and the dense MLP overlap)
are each behind a switch that is off unless a launch sets it, and with all four off the model load leaves transformers'
Gemma 4 layer, the kernel warm-up registry, the module graph, the logits and the allocator conf
as they were. The load's own entry point runs in a fresh interpreter because a patch replaces a class's forward for
every instance in the process.
"""

import ast
import os
import types

import pytest
import torch

from halo.distributed.fsdp import EMBEDDING_GATHER_HOIST
from halo.env import ALLOCATOR_CONF_NAMES, ALLOCATOR_GUARD_ENV, apply_expandable_segments
from halo.models.families import gemma4
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from tests.common.repo import REPO_ROOT, probe_findings

SWITCHES = (
    ALLOCATOR_GUARD_ENV,
    EMBEDDING_GATHER_HOIST,
    "HALO_GEMMA4_FUSED_CHAINS",
    "HALO_EP_SHARED_OVERLAP",
    "HALO_CUDA_MAX_CONNECTIONS",
)
_MARKER = "GEMMA4_R4_OFF_FINDINGS:"

_PROBE = f"""
import os
for name in {SWITCHES!r}:
    os.environ.pop(name, None)
for name in {tuple(ALLOCATOR_CONF_NAMES)!r}:
    os.environ.pop(name, None)
connections = os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS")
import torch
from transformers import AutoModelForCausalLM
from transformers.models.gemma4 import Gemma4TextConfig, modeling_gemma4
from halo.models.kernel_warmups import _warmups
from halo.model_loading.model_preparation import apply_family_patches

findings = []
layer = modeling_gemma4.Gemma4TextDecoderLayer
forward = layer.forward
warmups = list(_warmups)
if "PYTORCH_CUDA_ALLOC_CONF" in os.environ:
    findings.append("importing halo wrote an allocator conf")
if os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS") != connections:
    findings.append("importing halo wrote the CUDA connection count")

def build():
    config = Gemma4TextConfig(
        hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, global_head_dim=8, vocab_size=256, max_position_embeddings=512, pad_token_id=0, sliding_window=16,
        enable_moe_block=True, num_experts=4, top_k_experts=2, moe_intermediate_size=64, moe_balancing="none",
        fp32_experts=False, eos_token_id=1, bos_token_id=1,
    )
    return config, AutoModelForCausalLM.from_config(config).train()

def graph(model):
    return [(name, type(module).__name__) for name, module in model.named_modules()], sorted(model.state_dict())

torch.manual_seed(0)
config, before = build()
ids = torch.randint(1, 250, (2, 5))
mask = torch.ones_like(ids)
logits_before = before(input_ids=ids, attention_mask=mask).logits

apply_family_patches(config, None)

if layer.forward is not forward:
    findings.append("the layer's forward changed")
if _warmups != warmups:
    findings.append("a kernel warm-up was registered")
for name in ("_halo_fused_chains", "_halo_gemma4_dense_mlp_overlap"):
    if hasattr(layer, name) or hasattr(layer.forward, name):
        findings.append(f"the layer carries {{name}}")

torch.manual_seed(0)
_, after = build()
if graph(before) != graph(after):
    findings.append("the module graph differs")
after.load_state_dict(before.state_dict())
if not torch.equal(logits_before, after(input_ids=ids, attention_mask=mask).logits):
    findings.append("the logits differ")
print({_MARKER!r} + "|".join(findings))
"""


def test_with_every_switch_off_the_load_changes_nothing():
    assert probe_findings(_PROBE, _MARKER) == []


def test_every_switch_defaults_off(monkeypatch):
    for name in SWITCHES:
        monkeypatch.delenv(name, raising=False)
    assert not gemma4.uses_fused_chains()
    assert not gemma4.uses_dense_mlp_overlap()


def test_the_allocator_guard_writes_nothing_with_its_switch_off(monkeypatch):
    for name in (*ALLOCATOR_CONF_NAMES, ALLOCATOR_GUARD_ENV):
        monkeypatch.delenv(name, raising=False)
    assert apply_expandable_segments() is False
    assert not any(name in os.environ for name in ALLOCATOR_CONF_NAMES)


def test_the_hoist_installs_no_hook_with_its_switch_off(monkeypatch):
    monkeypatch.delenv(EMBEDDING_GATHER_HOIST, raising=False)
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.1)
    trainer = types.SimpleNamespace(model=torch.nn.Linear(1, 1), optimizer=optimizer)
    DistributedTrainerMixin._install_embedding_gather_hoist(trainer)
    assert len(optimizer._optimizer_step_post_hooks) == 0


def test_the_model_load_reaches_the_gemma_levers_through_one_entry_point():
    """``model_preparation`` calls the family entry point and neither lever's installer, so no call site can install a
    lever without asking its switch."""
    tree = ast.parse((REPO_ROOT / "halo/model_loading/model_preparation.py").read_text(encoding="utf-8"))
    called = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id.startswith("apply_gemma4")
    }
    assert called == {"apply_gemma4_family_patches"}


def test_the_family_entry_point_asks_each_switch(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(gemma4, "apply_gemma4_dense_mlp_overlap", lambda: calls.append("overlap"))
    monkeypatch.setattr(gemma4, "apply_gemma4_patches", lambda: calls.append("fused"))
    for name in SWITCHES:
        monkeypatch.delenv(name, raising=False)
    gemma4.apply_gemma4_family_patches()
    assert calls == []
    monkeypatch.setenv("HALO_EP_SHARED_OVERLAP", "1")
    gemma4.apply_gemma4_family_patches()
    assert calls == ["overlap"]
    monkeypatch.setenv("HALO_GEMMA4_FUSED_CHAINS", "1")
    calls.clear()
    gemma4.apply_gemma4_family_patches()
    assert calls == ["overlap", "fused"]
    monkeypatch.delenv("HALO_EP_SHARED_OVERLAP")
    calls.clear()
    gemma4.apply_gemma4_family_patches()
    assert calls == ["fused"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
