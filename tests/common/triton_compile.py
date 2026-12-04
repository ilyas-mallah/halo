"""The fused kernels' compile preflight: every Inkling 2 Triton kernel built through the CUDA frontend for sm90 on a
machine with no GPU. ``TRITON_INTERPRET=1`` runs the kernel's Python body, so it forgives what the compiler refuses,
first of all a jit helper's read of a plain module global, where the frontend stops with a CompilationError.
"""

import importlib

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

TARGET = GPUTarget("cuda", 90, 32)
_LEAKY = 1.0


@triton.jit
def _leaky_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr):
    cols = tl.arange(0, BLOCK)
    tl.store(out_ptr + cols, tl.load(x_ptr + cols) + _LEAKY)


# Module, kernel, every argument's type in order (``constexpr`` for a constexpr argument) and the constexpr values.
# The residual add is one kernel pair serving two sites: the fp32 output add (bf16 + bf16 -> fp32) and the closing
# downcast (fp32 + bf16 -> bf16), so it compiles at both pointer dtypes.
KERNELS = (
    (
        "halo.kernels.gated_output",
        "_gated_output_fwd_kernel",
        "*bf16 *bf16 *bf16 i32 constexpr",
        {"BLOCK": 512},
    ),
    (
        "halo.kernels.gated_output",
        "_gated_output_bwd_kernel",
        "*bf16 *bf16 *bf16 *bf16 *bf16 i32 constexpr",
        {"BLOCK": 512},
    ),
    ("halo.kernels.residual_add", "_residual_add_fwd_kernel", "*bf16 *bf16 *fp32 i32 constexpr", {"BLOCK": 512}),
    ("halo.kernels.residual_add", "_residual_add_fwd_kernel", "*fp32 *bf16 *bf16 i32 constexpr", {"BLOCK": 512}),
    ("halo.kernels.residual_add", "_residual_add_bwd_kernel", "*fp32 *bf16 *bf16 i32 constexpr", {"BLOCK": 512}),
    ("halo.kernels.residual_add", "_residual_add_bwd_kernel", "*bf16 *fp32 *bf16 i32 constexpr", {"BLOCK": 512}),
)


def _reason(exc: Exception) -> str:
    # The frontend wraps the cause of each enclosing kernel in a CompilationError; the innermost holds the site and the error.
    while exc.__cause__ is not None:
        exc = exc.__cause__
    site = str(exc).splitlines()[0].rstrip(":") if str(exc) else type(exc).__name__
    error = next((part for part in exc.args if isinstance(part, str) and "Error(" in part), "")
    return f"{site} ({error[:200]})" if error else site


def compile_findings(kernels=KERNELS) -> list[str]:
    """Empty when every kernel compiles to a CUDA binary for sm90; else why each one that does not was refused."""
    findings = []
    for module, kernel, types, constexprs in kernels:
        fn = getattr(importlib.import_module(module), kernel)
        try:
            triton.compile(
                ASTSource(fn, signature=dict(zip(fn.arg_names, types.split(), strict=True)), constexprs=constexprs),
                target=TARGET,
            )
        except Exception as exc:
            findings.append(f"{kernel} does not compile for sm90 ({_reason(exc)})")
    return findings


def control_findings() -> list[str]:
    """Empty when the frontend refuses the kernel that reads a plain module global, the read it refuses in the
    fused casts' kernel bodies; else a report that this Triton accepts it and the check above cannot catch it."""
    leaky = ("tests.common.triton_compile", "_leaky_kernel", "*fp32 *fp32 constexpr", {"BLOCK": 128})
    if compile_findings([leaky]):
        return []
    return ["the CUDA frontend accepted a jit body's read of a plain module global"]
