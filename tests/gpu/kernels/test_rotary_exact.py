#!/usr/bin/env python
"""The exact rotary kernel, compiled, equals upstream's ``apply_rotary_pos_emb`` bit for bit on CUDA, forward and the
gradient of ``x``, at both Gemma 4 head dims and at an 8,192 token plane. The CPU test runs the same comparison in
Triton's interpreter; this one adds the bf16 subnormals the interpreter widens wrongly and the compiled arithmetic."""

import torch
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling

from halo.kernels.rotary_exact import rotary_exact, unfusable_reason
from tests.common.harness import gpu_test_main, record_check
from tests.common.rotary_exact_reference import SHAPES, rotary_mismatches, tables

# (heads, head dim) of the layers a Gemma 4 26B-A4B rank rotates: 16 query heads of 256 and of 512, and the key heads.
_MODEL_PLANES = ((16, 256), (8, 256), (16, 512), (2, 512))
_SEQUENCES = (1024, 8192)


def test_matrix_matches_upstream():
    assert rotary_mismatches("cuda", subnormals=True) == []


def test_model_planes_match_upstream(seq: int):
    generator = torch.Generator(device="cuda").manual_seed(seq)
    upstream = gemma4_modeling.apply_rotary_pos_emb
    findings = []
    for heads, head_dim in _MODEL_PLANES:
        cos, sin = tables(1, seq, head_dim, per_batch=False, proportional=head_dim == 512, device="cuda")
        x = torch.randn(1, seq, heads, head_dim, device="cuda", generator=generator).bfloat16().requires_grad_()
        grad = torch.randn(1, heads, seq, head_dim, device="cuda", generator=generator).bfloat16().transpose(1, 2)
        assert unfusable_reason(x, cos, sin, 2) is None
        expected, got = upstream(x, cos, sin, unsqueeze_dim=2), rotary_exact(x, cos, sin)
        (expected_grad,) = torch.autograd.grad(expected, x, grad)
        (got_grad,) = torch.autograd.grad(got, x, grad)
        for name, a, b in (("forward", expected, got), ("backward", expected_grad, got_grad)):
            differing = int((a.view(torch.int16) != b.view(torch.int16)).sum())
            if differing:
                findings.append(f"{name} at {seq} tokens, {heads} heads of {head_dim}: {differing} elements differ")
    assert findings == []


@gpu_test_main(exact_world_size=1, prefix="rotary_exact", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "matrix_matches_upstream", test_matrix_matches_upstream)
    for seq in _SEQUENCES:
        record_check(
            checks, f"model_planes_match_upstream[{seq}]", lambda seq=seq: test_model_planes_match_upstream(seq)
        )
    return {"checks": checks, "metrics": {"matrix_shapes": len(SHAPES)}}


if __name__ == "__main__":
    run()
