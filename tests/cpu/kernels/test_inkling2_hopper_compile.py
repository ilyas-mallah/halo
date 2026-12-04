"""Compile Inkling 2's fused forward and backward kernels for Hopper without a CUDA device."""

import pytest
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.runtime import JITFunction

from halo.kernels import gate_lerp, l2_clip, rms_norm, softcapped_swiglu

_HOPPER = GPUTarget("cuda", 90, 32)
_DTYPES = ("*fp32", "*bf16")


def _compile(kernel: JITFunction, dtype: str, constexprs: dict[str, int | bool], overrides: dict[str, str]) -> None:
    signature = {
        arg: "constexpr" if arg in constexprs else overrides.get(arg, dtype if arg.endswith("_ptr") else "i32")
        for arg in kernel.arg_names
    }
    binary = triton.compile(ASTSource(fn=kernel, signature=signature, constexprs=constexprs), target=_HOPPER)
    assert binary.asm["cubin"]


@pytest.mark.parametrize("block", (8, 64, 128, 512))
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("scale", (None, *_DTYPES), ids=("unscaled", "fp32_scale", "bf16_scale"))
@pytest.mark.parametrize("kernel", (l2_clip._l2_clip_fwd_kernel, l2_clip._l2_clip_bwd_kernel), ids=("fwd", "bwd"))
def test_l2_clip_compiles_on_hopper(kernel, dtype, scale, block):
    overrides = {"scale_ptr": scale or dtype, "norm_ptr": "*fp32", "threshold": "fp32"}
    if scale is not None and kernel is l2_clip._l2_clip_bwd_kernel:
        overrides["h_grad_ptr"] = "*fp32"
    _compile(kernel, dtype, {"BLOCK": block, "HAS_SCALE": scale is not None}, overrides)


@pytest.mark.parametrize("block", (8, 16, 512))
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("weight", (None, *_DTYPES), ids=("unweighted", "fp32_weight", "bf16_weight"))
@pytest.mark.parametrize("kernel", (rms_norm._rms_norm_fwd_kernel, rms_norm._rms_norm_bwd_kernel), ids=("fwd", "bwd"))
def test_rms_norm_compiles_on_hopper(kernel, dtype, weight, block):
    overrides = {"weight_ptr": weight or dtype, "rstd_ptr": "*fp32", "eps": "fp32"}
    _compile(kernel, dtype, {"BLOCK": block, "HAS_WEIGHT": weight is not None}, overrides)


@pytest.mark.parametrize("block", (8, 16, 512))
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(
    "kernel", (gate_lerp._gate_lerp_fwd_kernel, gate_lerp._gate_lerp_bwd_kernel), ids=("fwd", "bwd")
)
def test_gate_lerp_compiles_on_hopper(kernel, dtype, block):
    _compile(kernel, dtype, {"BLOCK": block}, {})


@pytest.mark.parametrize("block", (8, 16, 512))
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(
    "kernel",
    (softcapped_swiglu._softcapped_swiglu_fwd_kernel, softcapped_swiglu._softcapped_swiglu_bwd_kernel),
    ids=("fwd", "bwd"),
)
def test_swiglu_compiles_on_hopper(kernel, dtype, block):
    _compile(kernel, dtype, {"BLOCK": block}, {"gate_softcap": "fp32", "up_softcap": "fp32"})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
