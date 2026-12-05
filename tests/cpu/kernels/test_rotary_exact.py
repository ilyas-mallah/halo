#!/usr/bin/env python
"""The exact rotary kernel and its Gemma 4 dispatcher on CPU: the Triton interpreter runs the kernel itself against
upstream's ``apply_rotary_pos_emb`` (bit equal, forward and backward), the kernel compiles for Hopper and Blackwell with
no contracted multiply and add, and the dispatcher falls back wherever the kernel was not proven. In a fresh process for
the interpreted runs, since ``TRITON_INTERPRET`` is read at kernel definition."""

import re

import pytest
import torch
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import rotary_exact as kernel
from halo.models.families import gemma4_attention
from tests.common.repo import probe_findings

_MARKER = "ROTARY_EXACT_MISMATCHES:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.rotary_exact_reference import (
    blindness_findings,
    matmul_global_attention_mismatches,
    rotary_mismatches,
)
findings = (
    rotary_mismatches("cpu", subnormals=False)
    + matmul_global_attention_mismatches("cpu")
    + blindness_findings("cpu")
)
print({_MARKER!r} + "|".join(findings))
"""
_ATTENTION_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from halo.models.families import gemma4_attention as module
from tests.common.rotary_exact_reference import attention_mismatches

module.apply_gemma4_attention_patches()
calls = []
real = module.rotary_exact
module.rotary_exact = lambda *args: (calls.append(1), real(*args))[1]


def toggle(flag):
    os.environ[module.FUSED_QKV_ENV] = "1" if flag else "0"


findings = []
for implementation in ("sdpa", "eager"):
    calls.clear()
    findings += attention_mismatches("cpu", toggle, implementation)
    if len(calls) != 4:
        findings.append(f"{{implementation}}: the kernel ran {{len(calls)}} times where 2 layers rotate a query and a key each")
print({_MARKER!r} + "|".join(findings))
"""
_TARGETS = tuple(GPUTarget("cuda", arch, 32) for arch in (90, 100))
_FLOAT_OP = re.compile(r"^\s*(?:@%p\d+\s+)?((?:fma|mul|add|sub|neg|cvt|selp)\.[\w.]+)\s", re.M)


def test_kernel_matches_upstream_bit_for_bit_interpreted():
    """Forward and the gradient of ``x``: both Gemma 4 head dims, odd head counts, batch broadcast and per batch
    tables, dense, sliced and transposed planes, a gradient whose head dimension is the strided one (a matmul
    attention's key gradient, which the repo's global matmul attention returns), and zeros of both signs, infinities,
    NaNs and extremes."""
    assert probe_findings(_PROBE, _MARKER) == []


def test_attention_module_matches_with_the_switch_on_interpreted():
    """``Gemma4TextAttention`` of a sliding and a proportional full layer, output, input and every parameter gradient."""
    assert probe_findings(_ATTENTION_PROBE, _MARKER) == []


@pytest.mark.parametrize("target", _TARGETS, ids=lambda t: f"sm{t.arch}")
@pytest.mark.parametrize("backward", [False, True], ids=["forward", "backward"])
def test_compiled_kernel_contracts_no_multiply_into_an_add(target, backward):
    """An FMA of a product and the add after it would skip the product's rounding, the one thing the kernel keeps."""
    signature = {
        "x_ptr": "*bf16",
        "cos_ptr": "*bf16",
        "sin_ptr": "*bf16",
        "out_ptr": "*bf16",
        **dict.fromkeys(
            (
                "num_heads",
                "seq_len",
                "stride_xb",
                "stride_xs",
                "stride_xh",
                "stride_ob",
                "stride_os",
                "stride_oh",
                "stride_cb",
                "stride_cs",
            ),
            "i32",
        ),
        **dict.fromkeys(("HALF", "BLOCK", "HEADS_PER_PROGRAM", "BACKWARD"), "constexpr"),
    }
    source = ASTSource(
        fn=kernel._rotary_kernel,
        signature=signature,
        constexprs={"HALF": 128, "BLOCK": 128, "HEADS_PER_PROGRAM": 8, "BACKWARD": backward},
    )
    asm = triton.compile(source, target=target, options={"num_warps": 4}).asm
    assert f'ttg.target = "cuda:{target.arch}"' in asm["ttgir"], f"not compiled for sm_{target.arch}"
    ops = {op.split(".")[0] for op in _FLOAT_OP.findall(asm["ptx"])}
    assert "mul" in ops and "add" in ops, f"the rounded products and their add are gone: {sorted(ops)}"
    assert "fma" not in ops, f"a multiply and an add contracted into an fma: {sorted(ops)}"
    assert "tt.dot" not in asm["ttgir"]


def test_the_plan_runs_bf16_and_names_why_it_does_not_run_anything_else():
    bf16 = torch.bfloat16
    plan = kernel.rotary_plan(bf16, 8192, 16, 256, bf16, bf16)
    assert plan.fused and (plan.half, plan.block) == (128, 128)
    assert kernel.rotary_plan(bf16, 8192, 16, 512, bf16, bf16).block == 256
    assert not kernel.rotary_plan(torch.float32, 8, 4, 256, torch.float32, torch.float32).fused
    assert not kernel.rotary_plan(torch.float16, 8, 4, 256, torch.float16, torch.float16).fused
    assert not kernel.rotary_plan(bf16, 8, 4, 256, torch.float32, bf16).fused
    assert not kernel.rotary_plan(bf16, 8, 4, 255, bf16, bf16).fused
    assert not kernel.rotary_plan(bf16, 8, 4, 4096, bf16, bf16).fused
    assert not kernel.rotary_plan(bf16, 0, 4, 256, bf16, bf16).fused


@pytest.mark.parametrize(
    ("heads", "head_dim", "expected"), [(16, 256, 8), (16, 512, 8), (2, 512, 2), (1, 256, 1), (16, 64, 8), (16, 4, 8)]
)
def test_a_program_takes_at_most_eight_heads(heads, head_dim, expected):
    bf16 = torch.bfloat16
    assert kernel.rotary_plan(bf16, 1024, heads, head_dim, bf16, bf16).heads_per_program == expected


def _planes(dtype=torch.bfloat16, batch=2, seq=4, heads=3, head_dim=16):
    return (
        torch.zeros(batch, seq, heads, head_dim, dtype=dtype),
        torch.zeros(batch, seq, head_dim, dtype=dtype),
        torch.zeros(batch, seq, head_dim, dtype=dtype),
    )


def test_nothing_off_cuda_is_fusable_outside_the_interpreter():
    x, cos, sin = _planes()
    assert kernel.unfusable_reason(x, cos, sin, 2) == "a plane off CUDA"


@pytest.fixture
def pretend_cuda(monkeypatch):
    monkeypatch.setattr(kernel, "_interpreting", lambda: True)


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ("dim1", "unsqueeze_dim 1"),
        ("fp32", "only bf16"),
        ("odd_dim", "not even"),
        ("table_grad", "tables that take a gradient"),
        ("table_batch", "do not broadcast"),
        ("table_length", "another length"),
        ("strided_last", "last dimension is strided"),
        ("three_dim_plane", "planes that are not"),
    ],
)
def test_every_unproven_call_names_its_reason(pretend_cuda, change, expected):
    x, cos, sin = _planes()
    unsqueeze_dim = 2
    if change == "dim1":
        unsqueeze_dim = 1
    elif change == "fp32":
        x, cos, sin = _planes(torch.float32)
    elif change == "odd_dim":
        x, cos, sin = _planes(head_dim=15)
    elif change == "table_grad":
        cos.requires_grad_(True)
    elif change == "table_batch":
        cos, sin = cos.repeat(3, 1, 1), sin.repeat(3, 1, 1)
    elif change == "table_length":
        cos, sin = cos[:, :3], sin[:, :3]
    elif change == "strided_last":
        x = torch.zeros(2, 4, 3, 32, dtype=torch.bfloat16)[..., ::2]
    elif change == "three_dim_plane":
        x = x[0]
    assert expected in (kernel.unfusable_reason(x, cos, sin, unsqueeze_dim) or "")


def test_a_proven_call_has_no_reason(pretend_cuda):
    x, cos, sin = _planes()
    assert kernel.unfusable_reason(x, cos, sin, 2) is None
    assert kernel.unfusable_reason(x, cos[:1], sin[:1], 2) is None


@pytest.fixture
def restore_rotary():
    original = gemma4_modeling.apply_rotary_pos_emb
    yield
    gemma4_modeling.apply_rotary_pos_emb = original


@pytest.fixture
def spies(monkeypatch, restore_rotary):
    """The patch installed over a spy standing for upstream, and a spy standing for the kernel."""
    calls = {"upstream": 0, "kernel": 0}

    def upstream(x, cos, sin, unsqueeze_dim=1):
        calls["upstream"] += 1
        return x

    monkeypatch.setattr(gemma4_modeling, "apply_rotary_pos_emb", upstream)
    monkeypatch.setattr(gemma4_attention, "rotary_exact", lambda x, cos, sin: calls.__setitem__("kernel", 1) or x)
    gemma4_attention.apply_gemma4_attention_patches()
    return calls


def test_the_patch_is_installed_once_and_keeps_upstreams_name(spies):
    patched = gemma4_modeling.apply_rotary_pos_emb
    assert getattr(patched, gemma4_attention._PATCHED_ATTR)
    gemma4_attention.apply_gemma4_attention_patches()
    assert gemma4_modeling.apply_rotary_pos_emb is patched
    assert patched.__name__ == "upstream"


def test_the_switch_is_off_by_default_and_every_call_is_upstreams(monkeypatch, spies, pretend_cuda):
    monkeypatch.delenv(gemma4_attention.FUSED_QKV_ENV, raising=False)
    x, cos, sin = _planes()
    gemma4_modeling.apply_rotary_pos_emb(x, cos, sin, unsqueeze_dim=2)
    assert spies == {"upstream": 1, "kernel": 0}


def test_the_switch_on_takes_the_kernel_for_a_proven_call(monkeypatch, spies, pretend_cuda):
    monkeypatch.setenv(gemma4_attention.FUSED_QKV_ENV, "1")
    x, cos, sin = _planes()
    gemma4_modeling.apply_rotary_pos_emb(x, cos, sin, unsqueeze_dim=2)
    assert spies == {"upstream": 0, "kernel": 1}


def test_the_switch_on_hands_an_unproven_call_to_upstream(monkeypatch, spies, pretend_cuda):
    monkeypatch.setenv(gemma4_attention.FUSED_QKV_ENV, "1")
    x, cos, sin = _planes(torch.float32)
    gemma4_modeling.apply_rotary_pos_emb(x, cos, sin, unsqueeze_dim=2)
    gemma4_modeling.apply_rotary_pos_emb(x[0], cos[0], sin[0], unsqueeze_dim=1)
    assert spies == {"upstream": 2, "kernel": 0}


def test_a_moved_upstream_signature_fails_at_load(monkeypatch, restore_rotary):
    def moved(x, cos, sin, dim=1):
        return x

    monkeypatch.setattr(gemma4_modeling, "apply_rotary_pos_emb", moved)
    with pytest.raises(RuntimeError, match="apply_gemma4_attention_patches"):
        gemma4_attention.apply_gemma4_attention_patches()
    assert gemma4_modeling.apply_rotary_pos_emb is moved


def test_the_warm_up_does_nothing_with_the_switch_off(monkeypatch):
    monkeypatch.delenv(gemma4_attention.FUSED_QKV_ENV, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    gemma4_attention.warm_exact_rotary(torch.nn.Linear(2, 2))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
