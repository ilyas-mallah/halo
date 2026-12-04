#!/usr/bin/env python
"""The ctypes binding's own guards: what it does without the library, the ABI the header states, the row major to
column major mapping it hands cuBLASLt, and the one refusal that must happen before any device pointer is touched."""

import ctypes
import re
import sys
from pathlib import Path

import pytest

from halo.kernels import cublaslt_gemm

# The CUDA 13 headers torch's wheel carries: the text every constant and every struct below is pinned against. Absent
# on a host without the wheel's nvidia packages, which the tests that read them skip.
_INCLUDE = (
    Path(sys.prefix)
    / "lib"
    / f"python{sys.version_info.major}.{sys.version_info.minor}"
    / "site-packages"
    / "nvidia"
    / "cu13"
    / "include"
)


def _header(name: str) -> str:
    path = _INCLUDE / name
    if not path.is_file():
        pytest.skip(f"{path} is not on this host, so the header text cannot pin the constants")
    return path.read_text(encoding="utf-8", errors="replace")


def _call(**overrides) -> cublaslt_gemm.GemmCall:
    fields = {"op_a": "N", "op_b": "T", "m": 64, "n": 32, "k": 16, "a": 1, "b": 2, "d": 3, "stream": 0}
    fields.update(overrides)
    return cublaslt_gemm.GemmCall(**fields)


def test_a_missing_library_is_a_typed_refusal_not_a_crash(monkeypatch):
    def missing():
        raise cublaslt_gemm.CublasLtMissing("libcublasLt is not on the loader path")

    monkeypatch.setattr(cublaslt_gemm, "_load", missing)
    cublaslt_gemm.reset()
    assert cublaslt_gemm.available() is False
    assert cublaslt_gemm.version() is None
    with pytest.raises(cublaslt_gemm.CublasLtMissing):
        cublaslt_gemm.enumerate_candidates(_call(), 1024 * 1024)


def test_a_failed_status_raises_so_the_caller_can_fall_back():
    with pytest.raises(cublaslt_gemm.CublasLtError, match="status 13"):
        cublaslt_gemm._check(13, "cublasLtMatmul")


def test_an_algorithm_of_the_wrong_width_is_refused_before_marshalling():
    cublaslt_gemm.reset()
    with pytest.raises(cublaslt_gemm.CublasLtError, match="8 words"):
        cublaslt_gemm.run(_call(), (1, 2, 3))


def test_the_algorithm_struct_is_the_eight_words_the_header_states():
    assert ctypes.sizeof(cublaslt_gemm._Algo) == 8 * ctypes.sizeof(ctypes.c_uint64)
    assert cublaslt_gemm.ALGO_WORDS == 8


def _field_offsets(struct: type[ctypes.Structure]) -> dict[str, int]:
    """The field offsets of a ``ctypes.Structure``, by field name. The stubs type each entry as a two or three element
    tuple, so the name is taken by index rather than unpacked. A Structure builds its fields at class creation, which
    is why the offsets are read here and never through a static attribute chain."""
    return {field[0]: getattr(struct, field[0]).offset for field in struct._fields_}


def test_the_heuristic_result_matches_the_cuda13_layout():
    """algo 8x8, workspace size_t, status int, waves float, four reserved ints: 96 bytes on this ABI. The offsets are
    read off ctypes' own field list, since a Structure's fields are created at class build time and a static read of
    ``_Heuristic.workspace_bytes`` would name nothing."""
    struct = cublaslt_gemm._Heuristic
    assert ctypes.sizeof(struct) == 96
    by_offset = {offset: name for name, offset in _field_offsets(struct).items()}
    assert by_offset[64] == "workspace_bytes"
    assert by_offset[72] == "state"


def test_a_candidate_carries_the_words_the_run_path_replays():
    candidate = cublaslt_gemm.Candidate(algo=(7, 0, 1, 0, 0, 0, 0, 0), workspace_bytes=0, waves=1.5)
    assert len(candidate.algo) == cublaslt_gemm.ALGO_WORDS
    assert candidate.waves == 1.5


def test_every_enum_the_binding_passes_is_the_number_the_headers_spell():
    """One line per constant, read out of cublasLt.h, cublas_api.h and library_types.h rather than trusted."""
    binding = _header("cublasLt.h")
    api = _header("cublas_api.h")
    types = _header("library_types.h")
    for name, value in (
        ("CUBLASLT_MATMUL_DESC_COMPUTE_TYPE", cublaslt_gemm._DESC_COMPUTE_TYPE),
        ("CUBLASLT_MATMUL_DESC_SCALE_TYPE", cublaslt_gemm._DESC_SCALE_TYPE),
        ("CUBLASLT_MATMUL_DESC_TRANSA", cublaslt_gemm._DESC_TRANSA),
        ("CUBLASLT_MATMUL_DESC_TRANSB", cublaslt_gemm._DESC_TRANSB),
        ("CUBLASLT_MATRIX_LAYOUT_TYPE", cublaslt_gemm._LAYOUT_TYPE),
        ("CUBLASLT_MATRIX_LAYOUT_ROWS", cublaslt_gemm._LAYOUT_ROWS),
        ("CUBLASLT_MATRIX_LAYOUT_COLS", cublaslt_gemm._LAYOUT_COLS),
        ("CUBLASLT_MATRIX_LAYOUT_LD", cublaslt_gemm._LAYOUT_LD),
        ("CUBLASLT_MATMUL_PREF_SEARCH_MODE", cublaslt_gemm._PREF_SEARCH_MODE),
        ("CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES", cublaslt_gemm._PREF_MAX_WORKSPACE_BYTES),
        ("CUBLASLT_SEARCH_BEST_FIT", cublaslt_gemm._SEARCH_BEST_FIT),
    ):
        assert re.search(rf"\b{name}\s*=\s*{value}\b", binding), f"{name} is not {value} in cublasLt.h"
    assert re.search(rf"\bCUBLAS_COMPUTE_32F\s*=\s*{cublaslt_gemm._COMPUTE_32F}\b", api)
    assert re.search(rf"\bCUDA_R_16BF\s*=\s*{cublaslt_gemm._DATATYPE['bfloat16']}\b", types)
    assert re.search(rf"\bCUDA_R_32F\s*=\s*{cublaslt_gemm._SCALE_32F}\b", types)


def test_the_scale_type_is_cuda_r_32f_not_the_operand_type():
    """The combination the cuBLAS guide lists for bf16 operands and 32F accumulation carries CUDA_R_32F alpha and beta.
    A bf16 scale type here is what a paid run had refused with CUBLAS_STATUS_INVALID_VALUE."""
    assert cublaslt_gemm._SCALE_32F == 0
    assert cublaslt_gemm._DATATYPE["bfloat16"] != cublaslt_gemm._SCALE_32F, "bf16 is a layout type, not a scale"


def test_the_two_structs_are_the_sizes_and_offsets_the_headers_spell():
    binding = _header("cublasLt.h")
    assert re.search(r"uint64_t data\[8\];\s*\}\s*cublasLtMatmulAlgo_t;", binding), "algo is eight words"
    # The header mentions the type in a doc comment and in the two prototypes before the struct itself, so the field
    # list is read backwards from the line that closes the definition.
    closed = binding.split("} cublasLtMatmulHeuristicResult_t;", 1)[0]
    result = closed.rsplit("typedef struct {", 1)[1]
    order = [line.strip() for line in result.splitlines() if line.strip().endswith(";")]
    assert order == [
        "cublasLtMatmulAlgo_t algo;",
        "size_t workspaceSize;",
        "cublasStatus_t state;",
        "float wavesCount;",
        "int reserved[4];",
    ], "the heuristic result's field order, which the offsets come from"
    word = ctypes.sizeof(ctypes.c_uint64)
    assert ctypes.sizeof(cublaslt_gemm._Algo) == 8 * word
    assert ctypes.sizeof(cublaslt_gemm._Heuristic) == 8 * word + 8 + 4 + 4 + 4 * 4
    assert set(_field_offsets(cublaslt_gemm._Heuristic).values()) == {
        0,
        8 * word,
        8 * word + 8,
        8 * word + 12,
        8 * word + 16,
    }


def test_the_layout_call_carries_the_extent_widths_the_header_declares():
    binding = _header("cublasLt.h")
    layout_call = re.search(r"cublasLtMatrixLayoutCreate\(([^;]*)\);", binding, re.S)
    assert layout_call is not None, "the layout constructor is declared in the header"
    declared = layout_call.group(1)
    assert re.search(r"uint64_t rows", declared) and re.search(r"uint64_t cols", declared)
    assert re.search(r"int64_t ld", declared), "a leading dimension is signed 64 bit"
    heuristic_call = re.search(r"cublasLtMatmulAlgoGetHeuristic\(([^;]*)\);", binding, re.S)
    assert heuristic_call is not None, "the heuristic is declared in the header"
    assert re.search(r"int requestedAlgoCount", heuristic_call.group(1)), (
        "the count is an int, at most the array's length"
    )


@pytest.mark.parametrize(("op_a", "op_b"), [("N", "N"), ("N", "T"), ("T", "N"), ("T", "T")])
@pytest.mark.parametrize(("m", "n", "k"), [(64, 32, 16), (1024, 2560, 4096), (8, 9728, 2560)])
def test_each_row_major_operand_is_the_column_major_view_of_its_own_buffer(op_a, op_b, m, n, k):
    """cuBLASLt is column major, so the call is D^T = op(B)^T op(A)^T with its operands swapped: each descriptor reads
    one buffer as its transpose, every element once and none out of range, which is what makes a planned launch the
    same GEMM the row major reference computes. The old row major description of A as ``m by k`` read past the buffer
    whenever k was under m."""
    placed = cublaslt_gemm.geometry(op_a, op_b, m, n, k)
    spans = {
        "first": (placed.first_dims[1] - 1) * placed.first_dims[2] + placed.first_dims[0],
        "second": (placed.second_dims[1] - 1) * placed.second_dims[2] + placed.second_dims[0],
        "out": (placed.out_dims[1] - 1) * placed.out_dims[2] + placed.out_dims[0],
    }
    assert spans == {"first": k * n, "second": m * k, "out": m * n}, "each descriptor spans its own buffer exactly"
    assert placed.out_dims == (n, m, n), "D is [m, n] row major, which is [n, m] with ld n column major"
    for rows, _, ld in (placed.first_dims, placed.second_dims, placed.out_dims):
        assert rows <= ld, "a column major layout needs a leading dimension at least its rows"


def test_the_run_pairing_puts_our_b_buffer_in_the_first_slot():
    """The pairing ``run`` hands the library, checked without a device: the buffer the first layout describes is our B
    operand and the one the second layout describes is our A operand. A swap of these two pointers launches without an
    error, on two buffers that both hold valid bf16, and writes the product of the wrong matrices, so it is pinned
    here rather than by a paid run."""
    call = cublaslt_gemm.GemmCall(op_a="N", op_b="T", m=64, n=32, k=16, a=0xA1, b=0xB2, d=0xD3, stream=0x5E)
    (first_pointer, first_dims), (second_pointer, second_dims) = cublaslt_gemm.operand_pairs(call)
    placed = cublaslt_gemm.geometry(call.op_a, call.op_b, call.m, call.n, call.k)
    assert first_pointer == call.b and first_dims == placed.first_dims, "matrixA receives our B buffer"
    assert second_pointer == call.a and second_dims == placed.second_dims, "matrixB receives our A buffer"
    assert first_dims == (call.k, call.n, call.k), "op_b T means our B buffer is [n, k] row major, so [k, n] here"
    assert second_dims == (call.k, call.m, call.k), "op_a N means our A buffer is [m, k] row major, so [k, m] here"


def test_the_two_transposes_come_from_the_operand_orders_the_caller_meant():
    for op_a in ("N", "T"):
        for op_b in ("N", "T"):
            placed = cublaslt_gemm.geometry(op_a, op_b, 64, 32, 16)
            assert placed.transa == cublaslt_gemm._OP[op_b], "cuBLASLt's A operand is our B"
            assert placed.transb == cublaslt_gemm._OP[op_a], "cuBLASLt's B operand is our A"


def test_a_geometry_with_a_non_positive_extent_or_a_bad_order_is_refused():
    with pytest.raises(ValueError, match="positive extents"):
        cublaslt_gemm.geometry("N", "T", 0, 32, 16)
    with pytest.raises(ValueError, match="N or T"):
        cublaslt_gemm.geometry("N", "X", 64, 32, 16)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
