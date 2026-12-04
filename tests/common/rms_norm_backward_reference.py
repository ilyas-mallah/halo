"""Findings for ``halo/kernels/rms_norm_backward.py`` against Liger's own kernels, both under Triton's interpreter
(``TRITON_INTERPRET=1``, set before this imports): ``dx`` bit for bit in both dtypes, ``dw`` within one rounding step of
the weight dtype (the fp32 partials are summed in another order) in fp32 only, since the interpreter multiplies two bf16
values into garbage, which the weight gradient's bf16 product does. Liger's kernels are launched directly, one program
per SM as its wrapper does, so the block kernel is compared at row counts the interpreter can afford."""

import math

import numpy as np
import torch
import triton.language as tl
from liger_kernel.ops import rms_norm as liger
from triton.runtime.interpreter import TensorHandle

from halo.kernels import rms_norm_backward as ours

# Rows below, at and above one program's share, with a partial tile and a partial program.
ROWS = (1, 5, 37, 70, 131)
# A hidden width off a power of two, and a head width.
COLS = (160, 128)
DTYPES = (torch.bfloat16, torch.float32)
SM_COUNT = 4
EPS = 1e-6
# One rounding step of the weight dtype, relative to the element, plus the fp32 reassociation noise of a sum of a few
# hundred products, relative to the vector's largest element.
DW_RTOL = {torch.bfloat16: 2**-7, torch.float32: 2**-22}
DW_REASSOCIATION = 1e-5


# The interpreter passes a Python float through unwrapped, where Liger's kernel calls ``offset.to(...)`` on it: a
# compiled launch hands the kernel an fp32 scalar, built here as one.
OFFSET = tl.tensor(TensorHandle(np.array([0.0], dtype=np.float32), tl.float32), tl.float32)


def _settings(n_cols):
    block_size = ours.triton.next_power_of_2(n_cols)
    return block_size, 4 if block_size < 2048 else 8


def _liger_backward(dY, X, W, RSTD, block_kernel):
    n_rows, n_cols = dY.shape
    block_size, num_warps = _settings(n_cols)
    partials = torch.empty((SM_COUNT, n_cols), dtype=torch.float32)
    dX = dY.clone()
    head = (dY, dY.stride(0), dX, dX.stride(0), X, X.stride(0), ours.torch_to_triton_dtype[X.dtype], W, W.stride(0))
    tail = (RSTD, RSTD.stride(0), partials, partials.stride(0), n_rows, n_cols, OFFSET)
    if block_kernel:
        liger._block_rms_norm_backward_kernel[(SM_COUNT,)](
            *head,
            *tail,
            liger._CASTING_MODE_LLAMA,
            elementwise_affine=True,
            BLOCK_SIZE=block_size,
            BLOCK_ROW=16,
            num_warps=num_warps,
        )
    else:
        liger._rms_norm_backward_kernel[(SM_COUNT,)](
            *head,
            *tail,
            math.ceil(n_rows / SM_COUNT),
            liger._CASTING_MODE_LLAMA,
            elementwise_affine=True,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )
    return dX, partials.sum(dim=0).to(W.dtype)


def _our_backward(dY, X, W, RSTD, block_kernel, in_place, needs_dw):
    """The CPU stands in for a GPU of ``SM_COUNT`` SMs; ``row_mode`` forces the row kernel, and the block kernel's row
    floor drops to one row."""
    ours._supports_call = lambda *args: True
    ours._sm_count = lambda device: SM_COUNT
    ours._BLOCK_KERNEL_MIN_ROWS = 1
    buffer = dY.clone()
    block_size, num_warps = _settings(dY.shape[1])
    dX, dW = ours.rms_norm_backward(
        buffer,
        X,
        W,
        RSTD,
        OFFSET,
        ours._LLAMA_CASTING_MODE,
        block_size,
        num_warps,
        in_place,
        not block_kernel,
        needs_dw,
    )
    return dX, dW, buffer


def _dx_findings(tag, got, want):
    if not (torch.isfinite(got.float()).all() and torch.isfinite(want.float()).all()):
        return [f"{tag}: dx holds a non-finite value, so the comparison would pass vacuously"]
    if not torch.equal(got, want):
        return [f"{tag}: dx differs, max abs {(got.float() - want.float()).abs().max()}"]
    return []


def _dw_findings(tag, got, want, dtype):
    if not (torch.isfinite(got.float()).all() and torch.isfinite(want.float()).all()):
        return [f"{tag}: dw holds a non-finite value, so the comparison would pass vacuously"]
    gap = (got.float() - want.float()).abs()
    allowed = DW_RTOL[dtype] * want.float().abs() + DW_REASSOCIATION * want.float().abs().max()
    return [f"{tag}: dw is {gap.max()} off Liger's"] if (gap > allowed).any() else []


def control_findings():
    """Empty when both comparisons flag what they exist to flag: one bf16 ulp in one ``dx`` element, a doubled ``dw``,
    and a NaN in either."""
    findings = []
    dX = torch.randn(8, 16).to(torch.bfloat16)
    nudged = dX.clone()
    nudged[3, 5] = torch.nextafter(nudged[3, 5], torch.tensor(float("inf"), dtype=torch.bfloat16))
    nan = dX.clone()
    nan[0, 0] = float("nan")
    findings += [] if _dx_findings("control", nudged, dX) else ["dx comparison missed a one-ulp change"]
    findings += [] if _dx_findings("control", nan, nan) else ["dx comparison passed a NaN"]
    dW = torch.randn(16).to(torch.bfloat16)
    findings += (
        [] if _dw_findings("control", dW * 2, dW, torch.bfloat16) else ["dw comparison missed a doubled gradient"]
    )
    findings += (
        [] if _dw_findings("control", dW, dW * float("nan"), torch.bfloat16) else ["dw comparison passed a NaN"]
    )
    return findings


@np.errstate(all="ignore")  # the interpreter's bf16 emulation warns on lanes it then masks out
def mismatches():
    findings = []
    for dtype in DTYPES:
        for block_kernel in (False, True):
            for n_cols in COLS:
                for n_rows in ROWS:
                    generator = torch.Generator().manual_seed(n_rows * 1000 + n_cols)
                    X, dY = (torch.randn(n_rows, n_cols, generator=generator).to(dtype) for _ in range(2))
                    W = torch.randn(n_cols, generator=generator).to(dtype)
                    RSTD = torch.rsqrt(X.float().pow(2).mean(-1) + EPS)
                    want_dX, want_dW = _liger_backward(dY, X, W, RSTD, block_kernel)
                    for in_place in (True, False):
                        tag = f"{'block' if block_kernel else 'row'} {n_rows}x{n_cols} {dtype} in_place={in_place}"
                        dX, dW, buffer = _our_backward(dY, X, W, RSTD, block_kernel, in_place, True)
                        findings += _dx_findings(tag, dX, want_dX)
                        if (dX.data_ptr() == buffer.data_ptr()) != in_place:
                            findings.append(f"{tag}: dx {'is not' if in_place else 'is'} the incoming buffer")
                        if dtype == torch.float32:
                            findings += _dw_findings(tag, dW, want_dW, dtype)
                        elif dW.dtype != dtype or dW.shape != want_dW.shape:
                            findings.append(f"{tag}: dw is {dW.dtype}{tuple(dW.shape)}, not the weight's")
                    dX, dW, _ = _our_backward(dY, X, W, RSTD, block_kernel, True, False)
                    findings += _dx_findings(f"{n_rows}x{n_cols} {dtype} needs_dw=False", dX, want_dX)
                    if dW is not None:
                        findings.append(f"{n_rows}x{n_cols} {dtype}: needs_dw=False still returned a weight gradient")
    return findings
