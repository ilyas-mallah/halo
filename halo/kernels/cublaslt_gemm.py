"""cuBLASLt through ctypes: the heuristic's candidate algorithms for one GEMM shape, and a way to run a chosen one.
The build ships no compiled extension, so a plan is applied by calling the library the image already has."""

from __future__ import annotations

import ctypes
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)

ALGO_WORDS = 8
_CUBLAS_STATUS_SUCCESS = 0
# Every number below is read off the CUDA 13 headers the image ships (nvidia/cu13/include/library_types.h,
# cublas_api.h and cublasLt.h), and tests/cpu/kernels/test_cublaslt_gemm.py pins each one against that header text.
# cudaDataType_t: the layout types an operand may carry.
_DATATYPE = {"bfloat16": 14, "float16": 2, "float32": 0}
# The scale type of alpha and beta. It is not the operand type: the cuBLAS guide's supported combination list pairs
# CUBLAS_COMPUTE_32F with CUDA_R_32F for every Ctype, bf16 included, and asking for a bf16 scale type is what
# cublasLtMatmulAlgoGetHeuristic refused with CUBLAS_STATUS_INVALID_VALUE on the first paid run of the sweep.
_SCALE_32F = 0
_COMPUTE_32F = 68
_OP = {"N": 0, "T": 1}
_DESC_COMPUTE_TYPE = 0
_DESC_SCALE_TYPE = 1
_DESC_TRANSA = 3
_DESC_TRANSB = 4
# cublasLtMatrixLayoutAttributes_t: the readback a descriptor report asks for.
_LAYOUT_TYPE = 0
_LAYOUT_ROWS = 2
_LAYOUT_COLS = 3
_LAYOUT_LD = 4
_PREF_SEARCH_MODE = 0
_PREF_MAX_WORKSPACE_BYTES = 1
_SEARCH_BEST_FIT = 0
# The library name torch's own CUDA 13 build links, and the unversioned soname a host install carries.
_LIBRARY_NAMES = ("libcublasLt.so.13", "libcublasLt.so")


class CublasLtMissing(RuntimeError):
    """The library is not loadable in this process, so no plan can run."""


class CublasLtError(RuntimeError):
    """cuBLASLt refused a call. The run path turns this into the stock torch path."""


@dataclass(frozen=True)
class GemmCall:
    """One GEMM as the table keys it, with the device pointers a run needs. Operands are row major: A is
    ``[m, k]`` under N and ``[k, m]`` under T, B ``[k, n]`` under N and ``[n, k]`` under T, D always ``[m, n]``."""

    op_a: str
    op_b: str
    m: int
    n: int
    k: int
    a: int
    b: int
    d: int
    stream: int
    dtype: str = "bfloat16"


@dataclass(frozen=True)
class Candidate:
    """An algorithm the heuristic offers, in the order it offered them (fastest estimate first)."""

    algo: tuple[int, ...]
    workspace_bytes: int
    waves: float


class _Algo(ctypes.Structure):
    _fields_ = [("data", ctypes.c_uint64 * ALGO_WORDS)]


class _Heuristic(ctypes.Structure):
    _fields_ = [
        ("algo", _Algo),
        ("workspace_bytes", ctypes.c_size_t),
        ("state", ctypes.c_int32),
        ("waves", ctypes.c_float),
        ("reserved", ctypes.c_int32 * 4),
    ]


@dataclass(frozen=True)
class _Shape:
    """The descriptors one geometry needs: the operation, and A, B and C/D's layouts (C and D share a geometry and
    beta is zero, so one descriptor serves both)."""

    desc: int
    a: int
    b: int
    c: int


_handle: int | None = None
_library: ctypes.CDLL | None = None
_shapes: dict[tuple[str, str, int, int, int, str], _Shape] = {}


def _load() -> ctypes.CDLL:
    """The library, its prototypes bound once. A ctypes call is unchecked, so every argument type is set here."""
    global _library
    if _library is not None:
        return _library
    library: ctypes.CDLL | None = None
    for name in _LIBRARY_NAMES:
        try:
            library = ctypes.CDLL(name)
            break
        except OSError:
            continue
    if library is None:
        searched = ", ".join(_LIBRARY_NAMES)
        raise CublasLtMissing(f"libcublasLt is not on the loader path (looked for {searched})")
    layout = ctypes.c_void_p
    library.cublasLtCreate.argtypes = [ctypes.POINTER(layout)]
    library.cublasLtCreate.restype = ctypes.c_int32
    library.cublasLtDestroy.argtypes = [layout]
    library.cublasLtDestroy.restype = ctypes.c_int32
    library.cublasLtGetVersion.argtypes = []
    library.cublasLtGetVersion.restype = ctypes.c_size_t
    library.cublasLtMatmulDescCreate.argtypes = [ctypes.POINTER(layout), ctypes.c_int32, ctypes.c_int32]
    library.cublasLtMatmulDescCreate.restype = ctypes.c_int32
    library.cublasLtMatmulDescSetAttribute.argtypes = [layout, ctypes.c_int32, ctypes.c_void_p, ctypes.c_size_t]
    library.cublasLtMatmulDescSetAttribute.restype = ctypes.c_int32
    library.cublasLtMatmulDescGetAttribute.argtypes = [
        layout,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    library.cublasLtMatmulDescGetAttribute.restype = ctypes.c_int32
    library.cublasLtMatmulDescDestroy.argtypes = [layout]
    library.cublasLtMatmulDescDestroy.restype = ctypes.c_int32
    library.cublasLtMatrixLayoutCreate.argtypes = [
        ctypes.POINTER(layout),
        ctypes.c_int32,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int64,
    ]
    library.cublasLtMatrixLayoutCreate.restype = ctypes.c_int32
    library.cublasLtMatrixLayoutGetAttribute.argtypes = [
        layout,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    library.cublasLtMatrixLayoutGetAttribute.restype = ctypes.c_int32
    library.cublasLtMatrixLayoutDestroy.argtypes = [layout]
    library.cublasLtMatrixLayoutDestroy.restype = ctypes.c_int32
    library.cublasLtMatmulPreferenceCreate.argtypes = [ctypes.POINTER(layout)]
    library.cublasLtMatmulPreferenceCreate.restype = ctypes.c_int32
    library.cublasLtMatmulPreferenceSetAttribute.argtypes = [layout, ctypes.c_int32, ctypes.c_void_p, ctypes.c_size_t]
    library.cublasLtMatmulPreferenceSetAttribute.restype = ctypes.c_int32
    library.cublasLtMatmulPreferenceDestroy.argtypes = [layout]
    library.cublasLtMatmulPreferenceDestroy.restype = ctypes.c_int32
    library.cublasLtMatmulAlgoGetHeuristic.argtypes = [
        layout,
        layout,
        layout,
        layout,
        layout,
        layout,
        layout,
        ctypes.c_int32,
        ctypes.POINTER(_Heuristic),
        ctypes.POINTER(ctypes.c_int32),
    ]
    library.cublasLtMatmulAlgoGetHeuristic.restype = ctypes.c_int32
    library.cublasLtMatmul.argtypes = [
        layout,
        layout,
        ctypes.c_void_p,
        ctypes.c_void_p,
        layout,
        ctypes.c_void_p,
        layout,
        ctypes.c_void_p,
        ctypes.c_void_p,
        layout,
        ctypes.c_void_p,
        layout,
        ctypes.POINTER(_Algo),
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    library.cublasLtMatmul.restype = ctypes.c_int32
    _library = library
    return library


def _check(status: int, what: str) -> None:
    """cuBLASLt reports failure as a status; a plan that fails must reach the caller as a fallback, never as a
    wrong number."""
    if status != _CUBLAS_STATUS_SUCCESS:
        raise CublasLtError(f"cuBLASLt {what} returned status {status}")


def _session() -> int:
    """The process's cuBLASLt handle, created once."""
    global _handle
    if _handle is None:
        holder = ctypes.c_void_p()
        _check(_load().cublasLtCreate(ctypes.byref(holder)), "cublasLtCreate")
        _handle = int(holder.value or 0)
    return _handle


def available() -> bool:
    """Whether a plan can run here at all."""
    try:
        _session()
    except (CublasLtMissing, CublasLtError):
        return False
    return True


def version() -> int | None:
    """The library's version, part of a table's fingerprint, or None when it is not loadable."""
    try:
        return int(_load().cublasLtGetVersion())
    except CublasLtMissing:
        return None


@dataclass(frozen=True)
class Geometry:
    """The call cuBLASLt actually receives for one logical row major GEMM. cuBLASLt is column major, so the product is
    evaluated as ``D^T = op(B)^T op(A)^T``: its matrixA slot receives our B buffer and its matrixB slot our A buffer,
    each described by the column major view of its own row major buffer, and D is described the same way. The three
    tuples are ``rows, cols, ld``, named for the buffer they describe rather than for the slot they land in."""

    transa: int
    transb: int
    first_dims: tuple[int, int, int]
    second_dims: tuple[int, int, int]
    out_dims: tuple[int, int, int]


def geometry(op_a: str, op_b: str, m: int, n: int, k: int) -> Geometry:
    """The extents and transposes for a row major ``[m, k] @ [k, n]`` with these operand orders. A row major matrix of
    shape ``rows, cols`` is the column major matrix of shape ``cols, rows`` with ``ld`` its row stride, so describing it
    needs no copy and no stride arithmetic at the call site. Pure, so the mapping is pinned by a test instead of by a
    paid run."""
    if min(m, n, k) <= 0:
        raise ValueError(f"a GEMM has positive extents, got m={m} n={n} k={k}")
    for op in (op_a, op_b):
        if op not in _OP:
            raise ValueError(f"an operand order is N or T, got {op!r}")
    rows_a, cols_a = (m, k) if op_a == "N" else (k, m)
    rows_b, cols_b = (k, n) if op_b == "N" else (n, k)
    return Geometry(
        transa=_OP[op_b],
        transb=_OP[op_a],
        first_dims=(cols_b, rows_b, cols_b),
        second_dims=(cols_a, rows_a, cols_a),
        out_dims=(n, m, n),
    )


def operand_pairs(call: GemmCall) -> tuple[tuple[int, tuple[int, int, int]], tuple[int, tuple[int, int, int]]]:
    """The two pointers with the extents that describe each, in the order ``cublasLtMatmul`` takes them: its matrixA
    slot carries our B buffer and its matrixB slot our A buffer. Returned as data, with no pointer arithmetic, so a
    test pins which buffer each layout belongs to. A swap here is the worst kind of defect: both operands are valid
    bf16 device memory, so the launch succeeds and writes a plausible product of the wrong matrices."""
    placed = geometry(call.op_a, call.op_b, call.m, call.n, call.k)
    return ((call.b, placed.first_dims), (call.a, placed.second_dims))


def _shape(call: GemmCall) -> _Shape:
    """The descriptors for this geometry, built once: they carry the compute type, the two memory orders and the
    leading dimensions, which the extents and the training dtype already determine."""
    cache_key = (call.op_a, call.op_b, call.m, call.n, call.k, call.dtype)
    cached = _shapes.get(cache_key)
    if cached is not None:
        return cached
    library = _load()
    dtype = _DATATYPE[call.dtype]
    placed = geometry(call.op_a, call.op_b, call.m, call.n, call.k)
    holder = ctypes.c_void_p()
    _check(
        library.cublasLtMatmulDescCreate(ctypes.byref(holder), _COMPUTE_32F, _SCALE_32F),
        "cublasLtMatmulDescCreate",
    )
    desc = int(holder.value or 0)
    for attr, op in ((_DESC_TRANSA, placed.transa), (_DESC_TRANSB, placed.transb)):
        value = ctypes.c_int32(op)
        _check(
            library.cublasLtMatmulDescSetAttribute(desc, attr, ctypes.byref(value), ctypes.sizeof(value)),
            "cublasLtMatmulDescSetAttribute",
        )
    layouts = []
    for rows, cols, ld in (placed.first_dims, placed.second_dims, placed.out_dims):
        layout = ctypes.c_void_p()
        _check(
            library.cublasLtMatrixLayoutCreate(
                ctypes.byref(layout), dtype, ctypes.c_uint64(rows), ctypes.c_uint64(cols), ctypes.c_int64(ld)
            ),
            "cublasLtMatrixLayoutCreate",
        )
        layouts.append(int(layout.value or 0))
    shape = _Shape(desc=desc, a=layouts[0], b=layouts[1], c=layouts[2])
    _shapes[cache_key] = shape
    return shape


def _get_attribute(library: ctypes.CDLL, what: str, handle: int, attr: int, width: int) -> int:
    """One descriptor attribute, read back as the integer width the header declares for it."""
    buffer = ctypes.c_uint64(0) if width == 8 else ctypes.c_uint32(0)
    written = ctypes.c_size_t(0)
    if what == "matmul descriptor":
        getter = library.cublasLtMatmulDescGetAttribute
    else:
        getter = library.cublasLtMatrixLayoutGetAttribute
    _check(
        getter(ctypes.c_void_p(handle), attr, ctypes.byref(buffer), ctypes.sizeof(buffer), ctypes.byref(written)),
        f"{what} get attribute {attr}",
    )
    return int(buffer.value)


def descriptor_report(call: GemmCall) -> dict[str, int]:
    """What the library holds after the descriptors are built, read back through its own getters. The candidate pass
    prints this once for its first shape, so a refused heuristic comes with the descriptor it refused rather than a
    bare status word."""
    library = _load()
    shape = _shape(call)
    report = {
        "compute_type": _get_attribute(library, "matmul descriptor", shape.desc, _DESC_COMPUTE_TYPE, 4),
        "scale_type": _get_attribute(library, "matmul descriptor", shape.desc, _DESC_SCALE_TYPE, 4),
        "transa": _get_attribute(library, "matmul descriptor", shape.desc, _DESC_TRANSA, 4),
        "transb": _get_attribute(library, "matmul descriptor", shape.desc, _DESC_TRANSB, 4),
    }
    for name, handle in (("a", shape.a), ("b", shape.b), ("c", shape.c)):
        report[f"{name}_type"] = _get_attribute(library, "matrix layout", handle, _LAYOUT_TYPE, 4)
        report[f"{name}_rows"] = _get_attribute(library, "matrix layout", handle, _LAYOUT_ROWS, 8)
        report[f"{name}_cols"] = _get_attribute(library, "matrix layout", handle, _LAYOUT_COLS, 8)
        report[f"{name}_ld"] = _get_attribute(library, "matrix layout", handle, _LAYOUT_LD, 8)
    return report


def _preference(workspace_bytes: int) -> int:
    """A preference that asks the heuristic for the best fit it can find within a workspace."""
    holder = ctypes.c_void_p()
    library = _load()
    _check(library.cublasLtMatmulPreferenceCreate(ctypes.byref(holder)), "cublasLtMatmulPreferenceCreate")
    preference = int(holder.value or 0)
    for attr, value in (
        (_PREF_SEARCH_MODE, ctypes.c_int32(_SEARCH_BEST_FIT)),
        (_PREF_MAX_WORKSPACE_BYTES, ctypes.c_size_t(workspace_bytes)),
    ):
        _check(
            library.cublasLtMatmulPreferenceSetAttribute(preference, attr, ctypes.byref(value), ctypes.sizeof(value)),
            "cublasLtMatmulPreferenceSetAttribute",
        )
    return preference


def enumerate_candidates(call: GemmCall, workspace_bytes: int, limit: int = 8) -> list[Candidate]:
    """The heuristic's candidates for this shape and workspace, best estimate first, with the ones cuBLASLt
    reports as unusable dropped."""
    if limit <= 0:
        return []
    library = _load()
    handle = _session()
    shape = _shape(call)
    preference = _preference(workspace_bytes)
    results = (_Heuristic * limit)()
    found = ctypes.c_int32(0)
    try:
        _check(
            library.cublasLtMatmulAlgoGetHeuristic(
                handle,
                shape.desc,
                shape.a,
                shape.b,
                shape.c,
                shape.c,
                preference,
                limit,
                results,
                ctypes.byref(found),
            ),
            "cublasLtMatmulAlgoGetHeuristic",
        )
    finally:
        library.cublasLtMatmulPreferenceDestroy(preference)
    candidates = []
    for index in range(min(int(found.value), limit)):
        result = results[index]
        if result.state != _CUBLAS_STATUS_SUCCESS:
            continue
        candidates.append(
            Candidate(
                algo=tuple(int(word) for word in result.algo.data),
                workspace_bytes=int(result.workspace_bytes),
                waves=float(result.waves),
            )
        )
    return candidates


def run(call: GemmCall, algo: tuple[int, ...], workspace: int = 0, workspace_bytes: int = 0) -> None:
    """Run this shape with this algorithm, alpha 1, beta 0, into the caller's output. Raises
    :class:`CublasLtError` so the caller can fall back; the numbers are the same GEMM in another order."""
    if len(algo) != ALGO_WORDS:
        raise CublasLtError(f"an algorithm is {ALGO_WORDS} words, got {len(algo)}")
    library = _load()
    handle = _session()
    shape = _shape(call)
    alpha = ctypes.c_float(1.0)
    beta = ctypes.c_float(0.0)
    chosen = _Algo()
    for index, word in enumerate(algo):
        chosen.data[index] = int(word)
    (first, _), (second, _) = operand_pairs(call)
    _check(
        library.cublasLtMatmul(
            handle,
            shape.desc,
            ctypes.byref(alpha),
            ctypes.c_void_p(first),
            shape.a,
            ctypes.c_void_p(second),
            shape.b,
            ctypes.byref(beta),
            ctypes.c_void_p(call.d),
            shape.c,
            ctypes.c_void_p(call.d),
            shape.c,
            ctypes.byref(chosen),
            ctypes.c_void_p(workspace),
            workspace_bytes,
            ctypes.c_void_p(call.stream),
        ),
        "cublasLtMatmul",
    )


def reset() -> None:
    """Drop the handle and the cached descriptors, which a test or a device change needs."""
    global _handle, _library
    if _library is not None and _handle is not None:
        _library.cublasLtDestroy(ctypes.c_void_p(_handle))
    _handle = None
    _library = None
    _shapes.clear()
