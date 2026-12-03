#!/usr/bin/env python
"""The Mamba-2 head backward compiles for the CUDA targets no CPU test runs on, with no GPU in the process. Triton 3.6
aborts on a scalar sum of a dot derived 1D tensor at sm_100, and the kernel carries a workaround for it."""

import pytest
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import mamba2_scan

_POINTERS = {
    **dict.fromkeys(("x_ptr", "b_ptr", "c_ptr", "states_ptr", "grads_ptr", "dx_ptr", "draw_ptr", "raw_ptr"), "bf16"),
    **dict.fromkeys(
        ("dt_ptr", "a_ptr", "d_ptr", "dy_ptr", "scores_ptr", "edges_ptr", "partial_ptr", "bias_ptr"), "fp32"
    ),
    **dict.fromkeys(("chunk_start", "chunk_len"), "i32"),
}
_CONSTEXPRS = {"SOFTPLUS": True, "RECOMPUTE": False, "BQ": mamba2_scan.CHUNK, "P": 64, "N": 128, "TILES": 2}


@pytest.mark.parametrize("recompute", [False, True], ids=["saved_scores", "recomputed_scores"])
@pytest.mark.parametrize("arch", [90, 100, 120])
def test_head_backward_compiles_for_each_target(arch, recompute):
    kernel = mamba2_scan._head_backward_kernel
    signature = {
        name: f"*{_POINTERS[name]}"
        if name in _POINTERS
        else "constexpr"
        if name in _CONSTEXPRS
        else "fp32"
        if name in ("low", "high")
        else "i32"
        for name in kernel.arg_names
    }
    attrs = {(kernel.arg_names.index(name),): [["tt.divisibility", 16]] for name in _POINTERS}
    source = ASTSource(
        fn=kernel, signature=signature, constexprs={**_CONSTEXPRS, "RECOMPUTE": recompute}, attrs=attrs
    )
    asm = triton.compile(source, target=GPUTarget("cuda", arch, 32), options={"num_warps": 8, "num_stages": 3}).asm
    # With a GPU visible, a compile that drops the target builds for that GPU instead of raising.
    assert f'ttg.target = "cuda:{arch}"' in asm["ttgir"], f"not compiled for sm_{arch}"
    assert asm["ptx"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
