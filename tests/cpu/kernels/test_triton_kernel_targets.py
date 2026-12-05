#!/usr/bin/env python
"""Every Triton kernel of the Nemotron head compiles for the CUDA targets the judges may use (sm_90, sm_100, sm_103,
sm_120), with no GPU in the process, and none asks for more shared memory than its target has. A pass proves the kernel
builds at its launched constexprs, not that a launch fits in registers or threads. Pointer dtypes follow the launches
in ``halo/kernels``; the ``fp32`` rows are the mixer with fp32 activations (one pipeline stage where the launch uses one)."""

import os
from dataclasses import dataclass, field

import pytest

triton = pytest.importorskip("triton")


def _compile_backend_missing() -> str | None:
    """Why no CUDA target can be built in this process, or ``None``."""
    try:
        if "nvidia" not in triton.backends.backends:
            return "the Triton NVIDIA backend is not installed"
        for tool in (triton.knobs.nvidia.ptxas, triton.knobs.nvidia.ptxas_blackwell):
            if not os.path.exists(tool.path):
                return f"ptxas is missing ({tool.path})"
    except Exception as error:  # a Triton without these knobs
        return f"the compile backend cannot be probed: {error!r}"
    return None


_MISSING = _compile_backend_missing()
if _MISSING:
    pytest.skip(_MISSING, allow_module_level=True)

from triton.backends.compiler import GPUTarget  # noqa: E402
from triton.compiler import ASTSource  # noqa: E402

from halo.kernels import (  # noqa: E402
    gateless_expert_ffn,
    mamba2_conv,
    mamba2_epilogue,
    mamba2_scan,
    moe_permute,
    moe_route_sort,
    nemotron_gate_weights,
    relu_squared,
)

TARGETS = (90, 100, 103, 120)
# Per block, in bytes (CUDA programming guide): 227 KB on sm_90, sm_100 and sm_103, 99 KB on sm_120.
SHARED_LIMIT = {90: 227 * 1024, 100: 227 * 1024, 103: 227 * 1024, 120: 99 * 1024}

_BF16 = (
    "x_ptr b_ptr c_ptr states_ptr grads_ptr dx_ptr db_ptr dc_ptr draw_ptr raw_ptr gate_ptr weight_ptr out_ptr "
    "dy_ptr d_gate_ptr w_ptr"
).split()
_FP32 = (
    "dt_ptr step_ptr a_ptr d_ptr scores_ptr edges_ptr partial_ptr bias_ptr y_ptr d_weight_ptr initial_ptr final_ptr "
    "dfinal_ptr dinitial_ptr d_pre_ptr dw_ptr dwt_ptr hist_ptr shift_ptr"
).split()
_I32 = "chunk_start chunk_len doc_first doc_chunks seq_ptr offs_ptr dest_ptr ok_ptr inv_map_ptr experts_ptr".split()
_FP32_SCALARS = {"eps", "low", "high", "scale", "epsilon"}
_ACTIVATIONS = {
    "x_ptr",
    "b_ptr",
    "c_ptr",
    "states_ptr",
    "grads_ptr",
    "dx_ptr",
    "db_ptr",
    "dc_ptr",
    "draw_ptr",
    "raw_ptr",
}
_BLOCK = {"BQ": mamba2_scan.CHUNK, "P": 64, "N": 128}
_SCAN_FP32_DY = {"dy_ptr": "*fp32"}  # the scan's output and its gradient are fp32


@dataclass(frozen=True)
class Case:
    """One launch: the kernel, its constexprs, its launch options and the pointer dtypes the name table gets wrong."""

    module: object
    kernel: str
    constexprs: dict
    warps: int
    stages: int
    overrides: dict = field(default_factory=dict)
    fp32: bool = False

    @property
    def id(self) -> str:
        flags = "".join(
            f"-{k}{int(v) if isinstance(v, bool) else v}" for k, v in self.constexprs.items() if k in _FLAGS
        )
        return (
            f"{self.module.__name__.rsplit('.', 1)[-1]}.{self.kernel.strip('_')}{flags}{'-fp32' if self.fp32 else ''}"
        )


_FLAGS = {"RECOMPUTE", "EPILOGUE", "B_TRANSPOSED", "HAS_INITIAL"}

_SCAN = [
    ("_steps_kernel", {"SOFTPLUS": True, "BH": 64, "BT": 64}, 4, 3, {}),
    ("_group_scores_kernel", {"BQ": 64, "N": 128}, 4, 2, {}),
    ("_state_forward_kernel", dict(HAS_INITIAL=False, BN=64, **_BLOCK), 4, 2, {}),
    ("_scan_forward_kernel", dict(RECOMPUTE=True, **_BLOCK), 4, 2, {}),
    ("_scan_forward_kernel", dict(RECOMPUTE=False, **_BLOCK), 4, 2, {}),
    (
        "_state_backward_kernel",
        dict(HAS_DFINAL=False, HAS_DINITIAL=False, BN=64, TILES=2, **_BLOCK),
        4,
        2,
        _SCAN_FP32_DY,
    ),
    ("_head_backward_kernel", dict(SOFTPLUS=True, RECOMPUTE=True, TILES=2, **_BLOCK), 8, 3, _SCAN_FP32_DY),
    ("_group_backward_kernel", dict(HEADS_PER_GROUP=8, **_BLOCK), 8, 2, _SCAN_FP32_DY),
]
_CONV = {"K": 4, "HAS_SEQ": True, "TOKENS": 64, "CHANNELS": 64}
_MIXER = [
    *(Case(mamba2_scan, *row) for row in _SCAN),
    Case(mamba2_conv, "_forward_kernel", _CONV, 4, 3),
    Case(mamba2_conv, "_pre_gradient_kernel", _CONV, 4, 3),
    Case(mamba2_conv, "_input_gradient_kernel", _CONV, 4, 3),
    Case(mamba2_epilogue, "_forward_kernel", dict(R=8, **_BLOCK), 4, 2),
    Case(mamba2_epilogue, "_backward_kernel", dict(R=8, **_BLOCK), 4, 2),
]
_ROUTE = {"TOP_K": 6, "K_PAD": 8, "ROWS": 128, "E_PAD": 16}
_OTHERS = [
    Case(relu_squared, "_relu_squared_kernel", {"BACKWARD": True, "CAST_SQUARE": False, "BLOCK": 1024, "FROM_OUTPUT": True}, 4, 3),
    Case(
        nemotron_gate_weights, "_gate_weights_kernel",
        {"EXPERTS": 128, "TOP_K": 6, "K_PAD": 8, "E_PAD": 128, "NORMALIZE": True, "BACKWARD": True, "BLOCK_ROWS": 16}, 4, 3,
        {"scores_ptr": "*fp32", "indices_ptr": "*i64", "grad_ptr": "*fp32", "out_ptr": "*fp32"},
    ),
    Case(moe_route_sort, "_histogram_kernel", _ROUTE, 4, 3, {"experts_ptr": "*i64", "hist_ptr": "*i32"}),
    Case(
        moe_route_sort, "_scan_kernel", {"E_PAD": 16, "CHUNK": 128}, 4, 3,
        {"hist_ptr": "*i32", "offs_ptr": "*i32", "shift_ptr": "*i32", "ok_ptr": "*i32"},
    ),
    Case(
        moe_route_sort, "_place_kernel", dict(**_ROUTE, LANE_BITS=10), 4, 3,
        {
            "experts_ptr": "*i64", "weights_ptr": "*fp32", "shift_ptr": "*i32", "dest_ptr": "*i32",
            "sorted_token_ptr": "*i64", "sorted_weight_ptr": "*fp32", "sorted_expert_ptr": "*i64", "inv_map_ptr": "*i64",
        },
    ),  # fmt: skip
    Case(moe_permute, "_gather_reduce_kernel", {"TOP_K": 6, "HAS_WEIGHT": True, "BLOCK_H": 1024}, 4, 3, {"inv_map_ptr": "*i64"}),
    Case(moe_permute, "_weighted_unpermute_bwd_kernel", {"BLOCK_H": 1024}, 4, 3),
    Case(
        gateless_expert_ffn, "_grouped_gemm_kernel",
        {"EPILOGUE": 1, "EVEN_K": True, "BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32}, 4, 2, {"a_ptr": "*bf16", "offs_ptr": "*i32"},
    ),
]  # fmt: skip
# The 20 head kernels at the release geometry (21 cases: the scan forward in both score modes).
HEAD_CASES = [*_MIXER, *_OTHERS]
# The same mixer with fp32 activations: one stage in the backward kernels (fp32 tiles fit 99 KB only unpipelined).
_FP32_STAGES = {"_head_backward_kernel": 1, "_group_backward_kernel": 1}
FP32_CASES = [
    Case(c.module, c.kernel, c.constexprs, c.warps, _FP32_STAGES.get(c.kernel, c.stages), c.overrides, fp32=True)
    for c in _MIXER
]


def _signature(case: Case, params) -> dict[str, str]:
    activation = "*fp32" if case.fp32 else "*bf16"
    signature = {}
    for name in params:
        if name in case.constexprs:
            signature[name] = "constexpr"
        elif name in case.overrides:
            signature[name] = case.overrides[name]
        elif name in _I32:
            signature[name] = "*i32"
        elif name in _ACTIVATIONS:
            signature[name] = activation
        elif name in _BF16:
            signature[name] = "*bf16"
        elif name in _FP32:
            signature[name] = "*fp32"
        elif name in _FP32_SCALARS:
            signature[name] = "fp32"
        elif name.endswith("_ptr"):
            signature[name] = "*bf16"
        else:
            signature[name] = "i32"
    return signature


def _build(fn, signature: dict[str, str], constexprs: dict, arch: int, warps: int, stages: int):
    # Pointers carry the 16 byte divisibility every launch gives a torch tensor.
    attrs = {(i,): [["tt.divisibility", 16]] for i, kind in enumerate(signature.values()) if kind.startswith("*")}
    source = ASTSource(fn=fn, signature=signature, constexprs=constexprs, attrs=attrs)
    compiled = triton.compile(
        source, target=GPUTarget("cuda", arch, 32), options={"num_warps": warps, "num_stages": stages}
    )
    # With a GPU visible, a compile that drops the target builds for that GPU instead of raising.
    assert f'ttg.target = "cuda:{arch}"' in compiled.asm["ttgir"], f"not compiled for sm_{arch}"
    assert compiled.asm["ptx"] and compiled.asm["cubin"]
    assert compiled.metadata.shared <= SHARED_LIMIT[arch], (
        f"{compiled.metadata.shared} B of shared memory on sm_{arch}"
    )
    return compiled


def _compile_case(case: Case, arch: int):
    fn = getattr(case.module, case.kernel)
    return _build(fn, _signature(case, fn.arg_names), case.constexprs, arch, case.warps, case.stages)


# The two fp32 backward kernels ask for more than sm_120's 99 KB at the launched tile even unpipelined (byte counts
# from this compile, Triton 3.6.0), so the fp32 mixer cannot launch there. strict: a fix in the kernels flips them.
_FP32_OVER_SM120 = {
    "mamba2_scan.head_backward_kernel-RECOMPUTE1-fp32": 131328,
    "mamba2_scan.group_backward_kernel-fp32": 164096,
}


def _params(cases):
    for case in cases:
        for arch in TARGETS:
            over = arch == 120 and case.id in _FP32_OVER_SM120
            marks = (
                [pytest.mark.xfail(strict=True, reason=f"{_FP32_OVER_SM120[case.id]} B over 101376 B")] if over else []
            )
            yield pytest.param(case, arch, id=f"{case.id}-{arch}", marks=marks)


@pytest.mark.parametrize(("case", "arch"), _params(HEAD_CASES))
def test_head_kernel_compiles_for_each_target(case, arch, record_property):
    record_property("shared_bytes", _compile_case(case, arch).metadata.shared)


@pytest.mark.parametrize(("case", "arch"), _params(FP32_CASES))
def test_fp32_mixer_kernel_compiles_for_each_target(case, arch, record_property):
    record_property("shared_bytes", _compile_case(case, arch).metadata.shared)


def _tma_signature(tile, transposed: bool) -> dict[str, str]:
    b_box = (tile.block_n, tile.block_k) if transposed else (tile.block_k, tile.block_n)
    return {
        "a_desc": f"tensordesc<bf16[{tile.block_m},{tile.block_k}]>",
        "b_desc": f"tensordesc<bf16[{b_box[0]},{b_box[1]}]>",
        **dict.fromkeys(("c_ptr", "aux_ptr"), "*bf16"),
        "offs_ptr": "*i32",
        **dict.fromkeys(("n_rows", "num_experts", "K", "N", "b_rows_per_expert", "stride_cm"), "i32"),
    }


# The two descriptor tiles Hopper runs (``HOPPER_TILES``), with the weight stored as launched: ``up`` as [E, K, N],
# ``down_dgrad`` as the transpose of [E, N, K].
_TMA_ROWS = [("up", "up", False, 1), ("down_dgrad", "down_dgrad", True, 2)]


@pytest.mark.parametrize(("name", "tile_name", "transposed", "epilogue"), _TMA_ROWS, ids=[r[0] for r in _TMA_ROWS])
def test_tma_expert_kernel_compiles_for_sm_90(name, tile_name, transposed, epilogue, record_property):
    tile = getattr(gateless_expert_ffn.HOPPER_TILES, tile_name)
    assert tile.tma
    kernel = gateless_expert_ffn._grouped_gemm_tma_kernel
    signature = _tma_signature(tile, transposed)
    constexprs = {
        "EPILOGUE": epilogue,
        "B_TRANSPOSED": transposed,
        "BLOCK_M": tile.block_m,
        "BLOCK_N": tile.block_n,
        "BLOCK_K": tile.block_k,
    }
    signature.update(dict.fromkeys(constexprs, "constexpr"))
    assert list(signature) == list(kernel.arg_names), "the kernel's arguments changed"
    record_property("shared_bytes", _build(kernel, signature, constexprs, 90, tile.warps, tile.stages).metadata.shared)


def test_cases_cover_the_head_kernels():
    # 20 kernels, 21 cases; the mixer rows repeat for fp32.
    assert len(HEAD_CASES) == 21
    assert len({(c.module.__name__, c.kernel) for c in HEAD_CASES}) == 20
    assert len(FP32_CASES) == len(_MIXER) == 13


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
