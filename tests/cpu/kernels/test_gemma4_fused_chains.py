"""Gemma 4's fused norm and add chains: the arithmetic against fp64 under the interpreter, the grid over rows, and the
sm90 lowering of each kernel.

The numbers run out of process with ``TRITON_INTERPRET=1``, because the interpreter is what makes the kernels
CPU-testable at all. The compile checks need no device: ``triton.compile`` against an sm90 target reports the
``ttgir`` the GPU would be handed, which has to carry neither a matrix product nor a tf32 conversion for the mean
square to stay an elementwise fp32 reduction.
"""

from __future__ import annotations

import pytest
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import rms_norm_add
from tests.common.gemma4_fused_chains import SHAPES
from tests.common.repo import probe_findings

_MARKER = "GEMMA4_FUSED_CHAIN_FINDINGS:"
_CHECKS = ("single_chain_findings", "dual_chain_findings", "router_split_findings")
_DTYPES = ("float32", "bfloat16", "float16")
_POINTERS = {"float32": "*fp32", "bfloat16": "*bf16", "float16": "*fp16"}
_TARGET = GPUTarget("cuda", 90, 32)
# Every kernel of the chains, the pointers that are not a plane's own dtype, and whether its ``scale_ptr`` is the
# optional fold the chains pass, which is ``None`` where a chain folds no layer scalar. The router's ``scale_ptr`` is
# the router's own scale vector and is always a tensor.
_KERNELS = (
    (
        rms_norm_add._single_fwd_kernel,
        {"rstd_ptr": "*fp32", "eps": "fp32", "scale_ptr": "*bf16"},
        True,
    ),
    (
        rms_norm_add._single_bwd_kernel,
        {"rstd_ptr": "*fp32", "scale_ptr": "*bf16"},
        True,
    ),
    (
        rms_norm_add._dual_fwd_kernel,
        {"rstd1_ptr": "*fp32", "rstd2_ptr": "*fp32", "rstd3_ptr": "*fp32", "eps": "fp32", "scale_ptr": "*bf16"},
        True,
    ),
    (
        rms_norm_add._dual_bwd_kernel,
        {"rstd1_ptr": "*fp32", "rstd2_ptr": "*fp32", "rstd3_ptr": "*fp32", "scale_ptr": "*bf16"},
        True,
    ),
    (
        rms_norm_add._router_split_fwd_kernel,
        {"rstd_ptr": "*fp32", "root_size": "fp32", "eps": "fp32", "scale_ptr": "*bf16"},
        False,
    ),
    (
        rms_norm_add._router_split_bwd_kernel,
        {"rstd_ptr": "*fp32", "root_size": "fp32", "scale_partials_ptr": "*fp32", "pre_partials_ptr": "*fp32"},
        False,
    ),
)


@pytest.mark.parametrize(("rows", "hidden"), SHAPES)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("check", _CHECKS)
def test_the_chains_match_the_eager_chain_at_fp64_tolerances(check, rows, hidden, dtype):
    """The fused chain against the modules it replaces and against an fp64 reference: output, every input gradient and
    every weight gradient. A chain that dropped a term has to miss the same bound by ``CONTROL_MARGIN``."""
    probe = (
        "import os\n"
        'os.environ["TRITON_INTERPRET"] = "1"\n'
        "import torch\n"
        f"from tests.common.gemma4_fused_chains import {check}\n"
        f"print({_MARKER!r} + {check}({rows}, {hidden}, torch.{dtype}))\n"
    )
    assert probe_findings(probe, _MARKER) == []


@pytest.mark.parametrize("scale_pointer", [True, False], ids=["scale-folded", "scale-absent"])
@pytest.mark.parametrize("dtype", _DTYPES)
def test_every_kernel_compiles_for_sm90_without_a_matrix_product(dtype, scale_pointer):
    """A tf32 tensor core dot is what a ``tl.sum`` over a short axis can lower to, and a kernel that took one would not
    hold the chain's arithmetic. A folded ``scale`` is a pointer, or the constexpr ``None`` a chain passes where it does
    not fold one, and both compile."""
    plane = _POINTERS[dtype]
    for kernel, overrides, optional_scale in _KERNELS:
        constexprs = {"HIDDEN": 300, "BLOCK": 512}
        if optional_scale and not scale_pointer:
            constexprs["scale_ptr"] = None
        signature = {}
        for name in kernel.arg_names:
            if name in constexprs:
                signature[name] = "constexpr"
            else:
                signature[name] = overrides.get(name, plane if name.endswith("_ptr") else "fp32")
        compiled = triton.compile(ASTSource(fn=kernel, signature=signature, constexprs=constexprs), target=_TARGET)
        asm = compiled.asm
        assert 'ttg.target = "cuda:90"' in asm["ttgir"], f"{kernel.__name__} not compiled for sm90"
        assert "tt.dot" not in asm["ttgir"], f"{kernel.__name__} lowers a matrix product"
        assert "tf32" not in asm["ttgir"], f"{kernel.__name__} lowers a tf32 conversion"
        assert "tf32" not in asm["ptx"], f"{kernel.__name__} carries a tf32 instruction in its ptx"


@pytest.mark.parametrize("rows", [5, 130])
def test_every_launch_covers_the_rows_in_one_grid(rows):
    """One program per row, forward and backward, on every chain. The Inkling block residual's first version ran a
    single program over all positions and measured seven times the stock time."""
    probe = (
        "import os\n"
        'os.environ["TRITON_INTERPRET"] = "1"\n'
        "from tests.common.gemma4_fused_chains import launch_grid_findings\n"
        f"print({_MARKER!r} + launch_grid_findings({rows}))\n"
    )
    assert probe_findings(probe, _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
