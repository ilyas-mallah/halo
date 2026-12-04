"""cuBLASLt through ctypes: the heuristic's candidate algorithms for one GEMM shape, a way to run a chosen one, and the
configuration a chosen algorithm lets a caller override. Tensor scaled E4M3 operands run through the same calls.
The build ships no compiled extension, so a plan is applied by calling the library the image already has."""

from __future__ import annotations

import ctypes
import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

ALGO_WORDS = 8
_CUBLAS_STATUS_SUCCESS = 0
# Every number below is read off the CUDA 13 headers the image ships (nvidia/cu13/include/library_types.h,
# cublas_api.h and cublasLt.h), and tests/cpu/kernels/test_cublaslt_gemm.py pins each one against that header text.
# cudaDataType_t: the layout types an operand may carry.
_DATATYPE = {"bfloat16": 14, "float16": 2, "float32": 0, "float8_e4m3fn": 28}
# The operand types that carry a tensor scale on each side and accumulate in the fast FP8 mode.
_SCALED_DTYPES = frozenset({"float8_e4m3fn"})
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
# cublasLtMatmulDescAttributes_t for an FP8 product: device pointers to the two tensor scales, the scale layout, and
# the accumulation mode. The scale pointer attributes name cuBLASLt's own A and B slots, see ``scale_pairs``.
_DESC_A_SCALE_POINTER = 17
_DESC_B_SCALE_POINTER = 18
_DESC_FAST_ACCUM = 25
_DESC_A_SCALE_MODE = 31
_DESC_B_SCALE_MODE = 32
# cublasLtMatmulMatrixScale_t: one fp32 scalar for the whole tensor.
_SCALE_MODE_SCALAR_32F = 0
# cublasLtMatmulAlgoConfigAttributes_t and the C type the header gives each one's value.
_ALGO_CONFIG = {
    "id": (0, ctypes.c_int32),
    "tile": (1, ctypes.c_uint32),
    "splitk": (2, ctypes.c_int32),
    "reduction": (3, ctypes.c_uint32),
    "swizzle": (4, ctypes.c_uint32),
    "custom": (5, ctypes.c_uint32),
    "stages": (6, ctypes.c_uint32),
    "inner_shape": (7, ctypes.c_uint16),
    "cluster": (8, ctypes.c_uint16),
}
# cublasLtMatmulAlgoCapAttributes_t: the lists of tile and stage ids an algorithm accepts, and its split-K support.
_CAP_SPLITK_SUPPORT = 0
_CAP_TILE_IDS = 6
_CAP_STAGES_IDS = 13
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
    ``[m, k]`` under N and ``[k, m]`` under T, B ``[k, n]`` under N and ``[n, k]`` under T, D always ``[m, n]``.
    ``scale_a`` and ``scale_b`` are the device addresses of the fp32 tensor scales of A and B, required for FP8."""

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
    out_dtype: str | None = None
    scale_a: int = 0
    scale_b: int = 0

    @property
    def result_dtype(self) -> str:
        """The type D is written in: the operand type, except an FP8 product, which a caller asks for in bf16."""
        return self.dtype if self.out_dtype is None else self.out_dtype

    @property
    def scaled(self) -> bool:
        """Whether the operands carry tensor scales, which only a narrow type does."""
        return self.dtype in _SCALED_DTYPES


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
    # The scale addresses the descriptor holds, first slot then second: a launch sets them only when they differ, since
    # the allocator hands a step the same few addresses again.
    bound: list[int] = field(default_factory=lambda: [0, 0])


_handle: int | None = None
_library: ctypes.CDLL | None = None
_shapes: dict[tuple[str, str, int, int, int, str, str], _Shape] = {}
_launches: dict[tuple, Prepared] = {}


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
    library.cublasLtMatmulAlgoCheck.argtypes = [
        layout,
        layout,
        layout,
        layout,
        layout,
        layout,
        ctypes.POINTER(_Algo),
        ctypes.POINTER(_Heuristic),
    ]
    library.cublasLtMatmulAlgoCheck.restype = ctypes.c_int32
    library.cublasLtMatmulAlgoConfigSetAttribute.argtypes = [
        ctypes.POINTER(_Algo),
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    library.cublasLtMatmulAlgoConfigSetAttribute.restype = ctypes.c_int32
    library.cublasLtMatmulAlgoConfigGetAttribute.argtypes = [
        ctypes.POINTER(_Algo),
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    library.cublasLtMatmulAlgoConfigGetAttribute.restype = ctypes.c_int32
    library.cublasLtMatmulAlgoCapGetAttribute.argtypes = [
        ctypes.POINTER(_Algo),
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    library.cublasLtMatmulAlgoCapGetAttribute.restype = ctypes.c_int32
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


def scale_pairs(call: GemmCall) -> tuple[tuple[int, int], tuple[int, int]]:
    """The descriptor attribute and the device address of each tensor scale, in cuBLASLt's slot order. The slots are
    swapped against our operands (see :func:`operand_pairs`), so its A scale pointer takes the scale of our B buffer.
    Two tensor scales multiply, so a swap changes no result here; the order is pinned because a per row scale would."""
    return ((_DESC_A_SCALE_POINTER, call.scale_b), (_DESC_B_SCALE_POINTER, call.scale_a))


def _set_descriptor(
    library: ctypes.CDLL, desc: int, attr: int, value: ctypes.c_int32 | ctypes.c_int8 | ctypes.c_void_p
) -> None:
    _check(
        library.cublasLtMatmulDescSetAttribute(desc, attr, ctypes.byref(value), ctypes.sizeof(value)),
        "cublasLtMatmulDescSetAttribute",
    )


def _bind_scales(library: ctypes.CDLL, shape: _Shape, call: GemmCall) -> None:
    """Point the shared descriptor at this call's scales. A descriptor is built once per geometry and its scale
    addresses change with every call, so they are set again before each launch or heuristic."""
    if not call.scaled:
        return
    if not (call.scale_a and call.scale_b):
        raise CublasLtError("an FP8 GEMM needs the device addresses of both tensor scales")
    for attr, address in scale_pairs(call):
        _set_descriptor(library, shape.desc, attr, ctypes.c_void_p(address))
    shape.bound[0], shape.bound[1] = call.scale_b, call.scale_a


def _shape(call: GemmCall) -> _Shape:
    """The descriptors for this geometry, built once: they carry the compute type, the two memory orders and the
    leading dimensions, which the extents and the training dtype already determine."""
    cache_key = (call.op_a, call.op_b, call.m, call.n, call.k, call.dtype, call.result_dtype)
    cached = _shapes.get(cache_key)
    if cached is not None:
        return cached
    library = _load()
    operand_type, result_type = _DATATYPE[call.dtype], _DATATYPE[call.result_dtype]
    placed = geometry(call.op_a, call.op_b, call.m, call.n, call.k)
    holder = ctypes.c_void_p()
    _check(
        library.cublasLtMatmulDescCreate(ctypes.byref(holder), _COMPUTE_32F, _SCALE_32F),
        "cublasLtMatmulDescCreate",
    )
    desc = int(holder.value or 0)
    for attr, op in ((_DESC_TRANSA, placed.transa), (_DESC_TRANSB, placed.transb)):
        _set_descriptor(library, desc, attr, ctypes.c_int32(op))
    if call.scaled:
        _set_descriptor(library, desc, _DESC_A_SCALE_MODE, ctypes.c_int32(_SCALE_MODE_SCALAR_32F))
        _set_descriptor(library, desc, _DESC_B_SCALE_MODE, ctypes.c_int32(_SCALE_MODE_SCALAR_32F))
        _set_descriptor(library, desc, _DESC_FAST_ACCUM, ctypes.c_int8(1))
    layouts = []
    for rows, cols, ld, dtype in (
        (*placed.first_dims, operand_type),
        (*placed.second_dims, operand_type),
        (*placed.out_dims, result_type),
    ):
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
    buffer = {8: ctypes.c_uint64, 4: ctypes.c_uint32, 1: ctypes.c_uint8}[width](0)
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
    if call.scaled:
        for name, attr, width in (
            ("fast_accum", _DESC_FAST_ACCUM, 1),
            ("a_scale_mode", _DESC_A_SCALE_MODE, 4),
            ("b_scale_mode", _DESC_B_SCALE_MODE, 4),
        ):
            report[name] = _get_attribute(library, "matmul descriptor", shape.desc, attr, width)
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
    _bind_scales(library, shape, call)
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


def _algo_of(algo: tuple[int, ...]) -> _Algo:
    if len(algo) != ALGO_WORDS:
        raise CublasLtError(f"an algorithm is {ALGO_WORDS} words, got {len(algo)}")
    chosen = _Algo()
    for index, word in enumerate(algo):
        chosen.data[index] = int(word)
    return chosen


def _words(algo: _Algo) -> tuple[int, ...]:
    return tuple(int(word) for word in algo.data)


def algo_settings(algo: tuple[int, ...]) -> dict[str, int]:
    """The configuration an algorithm word carries: its id, tile, split-K depth, reduction scheme, CTA swizzle, custom
    option, stages, inner shape and cluster shape, each read through the library's own getter."""
    library = _load()
    chosen = _algo_of(algo)
    found = {}
    for name, (attr, ctype) in _ALGO_CONFIG.items():
        value, written = ctype(0), ctypes.c_size_t(0)
        _check(
            library.cublasLtMatmulAlgoConfigGetAttribute(
                ctypes.byref(chosen), attr, ctypes.byref(value), ctypes.sizeof(value), ctypes.byref(written)
            ),
            f"cublasLtMatmulAlgoConfigGetAttribute {name}",
        )
        found[name] = int(value.value)
    return found


def with_settings(algo: tuple[int, ...], **settings: int) -> tuple[int, ...]:
    """A copy of ``algo`` with the named configuration changed: ``tile``, ``splitk``, ``reduction``, ``swizzle``,
    ``custom``, ``stages``, ``inner_shape`` or ``cluster``. Whether the result runs on a shape is :func:`check`'s
    question, since the library accepts a value here that its kernel then refuses."""
    unknown = [name for name in settings if name == "id" or name not in _ALGO_CONFIG]
    if unknown:
        raise ValueError(f"an algorithm setting is one of {sorted(set(_ALGO_CONFIG) - {'id'})}, got {unknown}")
    library = _load()
    chosen = _algo_of(algo)
    for name, value in settings.items():
        attr, ctype = _ALGO_CONFIG[name]
        raw = ctype(int(value))
        _check(
            library.cublasLtMatmulAlgoConfigSetAttribute(
                ctypes.byref(chosen), attr, ctypes.byref(raw), ctypes.sizeof(raw)
            ),
            f"cublasLtMatmulAlgoConfigSetAttribute {name}",
        )
    return _words(chosen)


def algo_options(algo: tuple[int, ...]) -> dict[str, list[int]]:
    """The tile ids, stage ids and split-K support the library reports for this algorithm. A list is empty when the
    algorithm has no such choice."""
    library = _load()
    chosen = _algo_of(algo)
    options: dict[str, list[int]] = {}
    for name, cap in (("tile", _CAP_TILE_IDS), ("stages", _CAP_STAGES_IDS)):
        written = ctypes.c_size_t(0)
        _check(
            library.cublasLtMatmulAlgoCapGetAttribute(ctypes.byref(chosen), cap, None, 0, ctypes.byref(written)),
            f"cublasLtMatmulAlgoCapGetAttribute {name} size",
        )
        ids = (ctypes.c_uint32 * (int(written.value) // ctypes.sizeof(ctypes.c_uint32)))()
        if len(ids):
            _check(
                library.cublasLtMatmulAlgoCapGetAttribute(
                    ctypes.byref(chosen), cap, ids, ctypes.sizeof(ids), ctypes.byref(written)
                ),
                f"cublasLtMatmulAlgoCapGetAttribute {name}",
            )
        options[name] = [int(value) for value in ids]
    splitk, written = ctypes.c_int32(0), ctypes.c_size_t(0)
    _check(
        library.cublasLtMatmulAlgoCapGetAttribute(
            ctypes.byref(chosen),
            _CAP_SPLITK_SUPPORT,
            ctypes.byref(splitk),
            ctypes.sizeof(splitk),
            ctypes.byref(written),
        ),
        "cublasLtMatmulAlgoCapGetAttribute splitk",
    )
    options["splitk"] = [int(splitk.value)]
    return options


def check(call: GemmCall, algo: tuple[int, ...]) -> Candidate:
    """Ask the library whether this algorithm runs this shape, and what workspace and waves it then has. Raises
    :class:`CublasLtError` for a configuration the kernel refuses, so an override sweep can discard it."""
    library = _load()
    handle = _session()
    shape = _shape(call)
    _bind_scales(library, shape, call)
    chosen = _algo_of(algo)
    result = _Heuristic()
    _check(
        library.cublasLtMatmulAlgoCheck(
            handle, shape.desc, shape.a, shape.b, shape.c, shape.c, ctypes.byref(chosen), ctypes.byref(result)
        ),
        "cublasLtMatmulAlgoCheck",
    )
    return Candidate(algo=_words(chosen), workspace_bytes=int(result.workspace_bytes), waves=float(result.waves))


class Prepared:
    """One shape and algorithm's launch with everything that does not change per call already converted: the handle,
    descriptor and layouts, the algorithm struct, alpha and beta, and the reusable slots the tensor scales' addresses are
    written to. A call then costs two descriptor attribute sets for an FP8 product and one ``cublasLtMatmul``, which is
    what a step that issues hundreds of them has to afford."""

    def __init__(self, call: GemmCall, algo: tuple[int, ...]) -> None:
        self._algo = _algo_of(algo)
        library = _load()
        shape = _shape(call)
        self._matmul = library.cublasLtMatmul
        self._set_attribute = library.cublasLtMatmulDescSetAttribute
        self._handle = ctypes.c_void_p(_session())
        self._desc = ctypes.c_void_p(shape.desc)
        self._first_layout = ctypes.c_void_p(shape.a)
        self._second_layout = ctypes.c_void_p(shape.b)
        self._out_layout = ctypes.c_void_p(shape.c)
        self._algo_ref = ctypes.byref(self._algo)
        self._alpha, self._beta = ctypes.c_float(1.0), ctypes.c_float(0.0)
        self._alpha_ref, self._beta_ref = ctypes.byref(self._alpha), ctypes.byref(self._beta)
        self.scaled = call.scaled
        self._bound = shape.bound
        self._first_scale, self._second_scale = ctypes.c_void_p(), ctypes.c_void_p()
        self._first_scale_ref, self._second_scale_ref = (
            ctypes.byref(self._first_scale),
            ctypes.byref(self._second_scale),
        )
        self._pointer_size = ctypes.sizeof(ctypes.c_void_p)

    def launch(
        self,
        a: int,
        b: int,
        d: int,
        stream: int,
        workspace: int,
        workspace_bytes: int,
        scale_a: int = 0,
        scale_b: int = 0,
    ) -> None:
        """Run ``a @ b`` into ``d`` at alpha 1, beta 0. cuBLASLt's first slot carries our B buffer and its second our A
        (see :func:`operand_pairs`), so its scale pointers take ``scale_b`` and then ``scale_a``."""
        if self.scaled:
            if not (scale_a and scale_b):
                raise CublasLtError("an FP8 GEMM needs the device addresses of both tensor scales")
            bound = self._bound
            if bound[0] != scale_b or bound[1] != scale_a:
                self._first_scale.value, self._second_scale.value = scale_b, scale_a
                for attr, ref in (
                    (_DESC_A_SCALE_POINTER, self._first_scale_ref),
                    (_DESC_B_SCALE_POINTER, self._second_scale_ref),
                ):
                    status = self._set_attribute(self._desc, attr, ref, self._pointer_size)
                    if status != _CUBLAS_STATUS_SUCCESS:
                        _check(status, "cublasLtMatmulDescSetAttribute")
                bound[0], bound[1] = scale_b, scale_a
        status = self._matmul(
            self._handle,
            self._desc,
            self._alpha_ref,
            b,
            self._first_layout,
            a,
            self._second_layout,
            self._beta_ref,
            d,
            self._out_layout,
            d,
            self._out_layout,
            self._algo_ref,
            workspace,
            workspace_bytes,
            stream,
        )
        if status != _CUBLAS_STATUS_SUCCESS:
            _check(status, "cublasLtMatmul")


def prepare(call: GemmCall, algo: tuple[int, ...]) -> Prepared:
    """The launch of this shape's geometry with this algorithm, built once and kept: a router holds one per table entry.
    Only the geometry and the types matter, so the pointers in ``call`` are not read."""
    key = (call.op_a, call.op_b, call.m, call.n, call.k, call.dtype, call.result_dtype, tuple(algo))
    cached = _launches.get(key)
    if cached is None:
        cached = _launches[key] = Prepared(call, algo)
    return cached


def run(call: GemmCall, algo: tuple[int, ...], workspace: int = 0, workspace_bytes: int = 0) -> None:
    """Run this shape with this algorithm, alpha 1, beta 0, into the caller's output. Raises
    :class:`CublasLtError` so the caller can fall back; the numbers are the same GEMM in another order."""
    prepare(call, algo).launch(
        call.a, call.b, call.d, call.stream, workspace, workspace_bytes, call.scale_a, call.scale_b
    )


def reset() -> None:
    """Drop the handle and the cached descriptors, which a test or a device change needs."""
    global _handle, _library
    if _library is not None and _handle is not None:
        _library.cublasLtDestroy(ctypes.c_void_p(_handle))
    _handle = None
    _library = None
    _shapes.clear()
    _launches.clear()
