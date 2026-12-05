"""The stack's Triton kernels at row counts off every block and program boundary, run under ``TRITON_INTERPRET=1``
(set before this imports) against torch: the casts' ragged tiles, the bf16 cross-entropy at one, a few and many rows
and at a vocabulary that is not a power of two or spans two blocks, and the fused add and norm forward at the hidden
points' row counts. Its backward kernel has a row loop the interpreter cannot run, so a card settles it."""

import numpy as np
import torch
import torch.nn.functional as F
import triton.language as tl
from triton.runtime.interpreter import TensorHandle

from halo.kernels import fused_add_rms_norm as add_norm
from halo.kernels.bf16_cross_entropy import bf16_cross_entropy_sum
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.lowp import fp8_cast
from halo.kernels.lowp.quantization import E4M3_MAX

ROWS = (1, 3, 16, 100, 336, 1000)
# One tile, a tile and a ragged tail, and the hidden width of the 4B model's projections' narrow side.
CAST_COLS = (128, 200, 1024)
# A vocabulary that is not a power of two, and one past a block of 32768.
VOCABS = (256, 1013, 33023)
# The interpreter's float to E4M3 conversion is not round to nearest: it lands up to 64 of 448 from the source.
FP8_ULP_SHARE = 0.16


def _cast_findings() -> list[str]:
    findings: list[str] = []
    fp8_cast.fused_casts = lambda x: True
    for rows in ROWS:
        for cols in CAST_COLS:
            generator = torch.Generator().manual_seed(rows * 1000 + cols)
            x = (torch.randn(rows, cols, generator=generator) * 3).to(torch.bfloat16)
            amax = fp8_cast.abs_max(x, torch.zeros(()))
            expected = x.float().abs().max()
            if amax != expected:
                findings.append(f"abs_max {rows}x{cols}: {amax.item()}, expected {expected.item()}")
            carried = torch.zeros(())
            row, transposed, deq = fp8_cast.cast(x, amax, carried=carried, extended=True)
            decoded = row.float() * deq
            if (decoded - x.float()).abs().max() > FP8_ULP_SHARE * expected:
                findings.append(f"cast {rows}x{cols}: a decoded element is more than one E4M3 step from its source")
            if not torch.equal(transposed.view(torch.uint8), row.t().contiguous().view(torch.uint8)):
                findings.append(f"cast {rows}x{cols}: the transposed copy is not the row major copy's transpose")
            if carried != expected.clamp_min(fp8_cast.AMAX_FLOOR):
                findings.append(f"cast {rows}x{cols}: carried abs-max {carried.item()}, expected {expected.item()}")
            if abs(deq.item() - expected.item() / E4M3_MAX) > 1e-6 * deq.item():
                findings.append(f"cast {rows}x{cols}: dequantization scale {deq.item()}")
            only = fp8_cast.cast_transposed(x, amax)
            if not torch.equal(only.view(torch.uint8), transposed.view(torch.uint8)):
                findings.append(f"cast_transposed {rows}x{cols}: differs from the pair's transposed copy")
    return findings


def _ce_case(rows: int, vocab: int, supervised: list[int]) -> list[str]:
    generator = torch.Generator().manual_seed(rows + vocab)
    logits = (torch.randn((rows, vocab), generator=generator) * 4).to(torch.bfloat16)
    targets = torch.full((rows,), LABEL_IGNORE_INDEX)
    targets[supervised] = torch.randint(0, vocab, (len(supervised),), generator=generator)
    num_items = max(len(supervised), 1)
    plane = logits.clone().requires_grad_(True)
    # The count is a device tensor, and a window with no label hands the op 0, which it clamps to 1.
    loss = bf16_cross_entropy_sum(plane, targets, torch.tensor(len(supervised)))
    (gradient,) = torch.autograd.grad(loss, plane)
    findings = []
    reference = F.cross_entropy(logits.float(), targets, ignore_index=LABEL_IGNORE_INDEX, reduction="sum") / num_items
    if not torch.isfinite(loss) or abs(loss.item() - reference.item()) > 1e-5 * max(1.0, abs(reference.item())):
        findings.append(f"ce {rows}x{vocab}: loss {loss.item()}, torch {reference.item()}")
    leaves = logits.float().clone().requires_grad_(True)
    (expected,) = torch.autograd.grad(
        F.cross_entropy(leaves, targets, ignore_index=LABEL_IGNORE_INDEX, reduction="sum") / num_items, leaves
    )
    if not torch.isfinite(gradient.float()).all() or not torch.allclose(
        gradient.float(), expected, rtol=2e-2, atol=1e-3 / num_items
    ):
        findings.append(
            f"ce {rows}x{vocab}: gradient plane differs from torch's, worst {(gradient.float() - expected).abs().max().item():.3e}"
        )
    return findings


def _cross_entropy_findings() -> list[str]:
    findings: list[str] = []
    for vocab in VOCABS:
        for rows in ROWS:
            if vocab > 1013 and rows > 16:
                continue
            findings += _ce_case(rows, vocab, list(range(1, rows, 2)) or [0])
    # One supervised token among many ignored rows, and none at all.
    findings += _ce_case(100, 256, [57])
    findings += _ce_case(3, 256, [])
    return findings


class _FloatsAsTensors:
    """A kernel whose launch passes a Python float where the kernel calls ``.to`` on it: a compiled launch hands it an
    fp32 scalar, which the interpreter only gets as one built here."""

    def __init__(self, kernel):
        self._kernel = kernel

    def __getitem__(self, grid):
        launch = self._kernel[grid]

        def run(*args, **kwargs):
            scalars = (
                tl.tensor(TensorHandle(np.array([value], dtype=np.float32), tl.float32), tl.float32)
                if isinstance(value, float)
                else value
                for value in args
            )
            return launch(*scalars, **kwargs)

        return run


def _add_norm_findings() -> list[str]:
    findings: list[str] = []
    # libdevice's rsqrt has no interpreter lowering; the language's is the same function.
    add_norm.rsqrt = lambda value: 1.0 / tl.sqrt_rn(value)
    add_norm._add_rms_norm_forward_kernel = _FloatsAsTensors(add_norm._add_rms_norm_forward_kernel)
    for rows in ROWS:
        for cols in (160, 2560):
            if cols > 160 and rows > 100:
                continue
            generator = torch.Generator().manual_seed(rows + cols)
            x, r, grad_s, grad_y = (torch.randn(rows, cols, generator=generator) for _ in range(4))
            w = torch.rand(cols, generator=generator) + 0.5
            s, y, rstd = add_norm._kernel_forward(x, r, w, 1e-6)
            s_ref, y_ref, rstd_ref = add_norm._reference_forward(x, r, w, 1e-6)
            for name, actual, expected in (("s", s, s_ref), ("y", y, y_ref), ("rstd", rstd, rstd_ref.flatten())):
                if not torch.allclose(actual, expected, rtol=1e-5, atol=1e-6):
                    findings.append(
                        f"add_norm forward {name} {rows}x{cols}: worst {(actual - expected).abs().max():.3e}"
                    )
    return findings


def interpreted_findings() -> list[str]:
    return _cast_findings() + _cross_entropy_findings() + _add_norm_findings()
