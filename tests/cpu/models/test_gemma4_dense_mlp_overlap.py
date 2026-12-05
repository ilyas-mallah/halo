#!/usr/bin/env python
"""Gemma 4's dense MLP overlap: off it installs nothing, on it is bit identical to transformers' serial forward on CPU
(forward and gradients), and its side stream protocol is the order the EP layer's shared expert path uses.

The equivalence runs in a fresh interpreter that takes its reference before the class is patched: a patch replaces the
class's forward for every instance, so a reference taken after it would be the patched forward compared with itself.
"""

import contextlib

import pytest
import torch

from halo.models.families import gemma4
from tests.common.repo import probe_findings

_MARKER = "GEMMA4_DENSE_OVERLAP_FINDINGS:"

_PROBE = f"""
import os
os.environ["HALO_EP_SHARED_OVERLAP"] = "1"
import torch
from transformers import AutoModelForCausalLM
from transformers.models.gemma4 import Gemma4TextConfig, modeling_gemma4
import halo.models.families.gemma4 as patch

def build():
    config = Gemma4TextConfig(
        hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, global_head_dim=8, vocab_size=256, max_position_embeddings=512, pad_token_id=0, sliding_window=16,
        enable_moe_block=True, num_experts=4, top_k_experts=2, moe_intermediate_size=64, moe_balancing="none",
        fp32_experts=False, eos_token_id=1, bos_token_id=1,
    )
    return AutoModelForCausalLM.from_config(config).train()

findings = []
torch.manual_seed(0)
ref = build()
state = ref.state_dict()
pat = build()
pat.load_state_dict(state)
ids = torch.randint(1, 250, (2, 5))
mask = torch.ones_like(ids)
layer = modeling_gemma4.Gemma4TextDecoderLayer
pristine = layer.forward

# The reference is taken before the class is patched.
ref_out = ref(input_ids=ids, attention_mask=mask).logits
target = torch.randn_like(ref_out)
ref_out.backward(target)
ref_grads = {{name: param.grad for name, param in ref.named_parameters()}}

patch.apply_gemma4_dense_mlp_overlap()
if layer.forward is pristine:
    findings.append("the patch left the layer's forward as it was")
once = layer.forward
patch.apply_gemma4_dense_mlp_overlap()
if layer.forward is not once:
    findings.append("a second apply wrapped the forward again")

pat_out = pat(input_ids=ids, attention_mask=mask).logits
if not torch.equal(ref_out, pat_out):
    findings.append("patched forward diverged from transformers' serial forward")
pat_out.backward(target)
for name, grad in ref_grads.items():
    other = dict(pat.named_parameters())[name].grad
    if (grad is None) != (other is None):
        findings.append(f"gradient presence differs at {{name}}")
    elif grad is not None and not torch.equal(grad, other):
        findings.append(f"gradient diverged at {{name}}")

# Control: a perturbed weight must make the same comparison fail, so it is not vacuous.
with torch.no_grad():
    next(pat.parameters()).add_(1.0)
if torch.equal(ref_out, pat(input_ids=ids, attention_mask=mask).logits):
    findings.append("the comparison cannot fail: a perturbed weight gave the same logits")
print({_MARKER!r} + "|".join(findings))
"""


def test_overlap_forward_and_gradients_match_serial():
    assert probe_findings(_PROBE, _MARKER) == []


class _Stream:
    """A stream that writes every call it takes into the shared log."""

    log: list[str] = []

    def __init__(self, name: str = "side", device=None):
        self.name = name

    def wait_stream(self, other) -> None:
        self.log.append(f"{self.name}.wait({other.name})")


class _Tensor:
    is_cuda = True

    class device:
        index = 0

    def record_stream(self, stream) -> None:
        _Stream.log.append(f"record({stream.name})")


def test_the_side_stream_protocol_orders_the_legs(monkeypatch):
    """Dense leg after the side stream waited for the current one and inside the side context, routed leg outside it,
    the current stream waiting for the side stream after both, and the dense output kept alive for the current one."""
    _Stream.log = log = []
    current = _Stream("current")

    @contextlib.contextmanager
    def stream(side):
        log.append(f"enter({side.name})")
        yield
        log.append(f"exit({side.name})")

    monkeypatch.setenv(gemma4.DENSE_MLP_OVERLAP_ENV, "1")
    monkeypatch.setattr(gemma4, "_side_streams", {})
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: _Stream("side"))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: current)
    monkeypatch.setattr(torch.cuda, "stream", stream)
    dense = _Tensor()
    dense_out, routed_out = gemma4.run_legs(
        dense, lambda: (log.append("dense"), dense)[1], lambda: (log.append("routed"), "routed")[1]
    )
    assert dense_out is dense
    assert routed_out == "routed"
    assert log == [
        "side.wait(current)",
        "enter(side)",
        "dense",
        "exit(side)",
        "routed",
        "current.wait(side)",
        "record(current)",
    ]


def test_with_the_switch_off_the_legs_run_in_upstreams_order_on_one_stream(monkeypatch):
    monkeypatch.delenv(gemma4.DENSE_MLP_OVERLAP_ENV, raising=False)
    calls = []
    assert gemma4.run_legs(_Tensor(), lambda: calls.append("dense") or 1, lambda: calls.append("routed") or 2) == (
        1,
        2,
    )
    assert calls == ["dense", "routed"]
    assert not gemma4.uses_dense_mlp_overlap()


def test_the_switch_is_read_per_call(monkeypatch):
    for value, expected in (("1", True), ("0", False), ("true", True), ("off", False)):
        monkeypatch.setenv(gemma4.DENSE_MLP_OVERLAP_ENV, value)
        assert gemma4.uses_dense_mlp_overlap() is expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
