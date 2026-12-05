"""The stack's Triton kernels at the token counts of the hidden point matrix, run under ``TRITON_INTERPRET=1`` (set before
this imports): the bf16 cross-entropy with no label, one label and every label, against a count of its own and against
a larger one (the accumulation window's), the fused add and norm forward at ragged row counts, and the fused AdamW at
parameter sizes off every block, with a zero gradient. The add and norm backward's row loop and the real FP8 casts are
outside the interpreter: the GPU arm of the final pair job settles them."""

import torch
import torch.nn as nn

from halo.kernels import fused_add_rms_norm as add_norm
from halo.kernels.bf16_cross_entropy import bf16_cross_entropy_sum
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from tests.common.adamw_bf16_reference import adamw_bf16_step
from tests.common.shape_matrix_kernels import _FloatsAsTensors

ROWS = (1, 2, 3, 7, 15, 16, 17, 127, 128, 129, 1000)
VOCAB = 257
# Parameter sizes off a block, and the first one past it.
ADAM_SIZES = (1, 3, 17, 129, 1023, 4097)


def _cross_entropy_findings() -> list[str]:
    findings: list[str] = []
    for rows in ROWS:
        generator = torch.Generator().manual_seed(rows)
        logits = (torch.randn((rows, VOCAB), generator=generator) * 4).to(torch.bfloat16)
        for name, supervised in (("none", []), ("one", [rows - 1]), ("all", list(range(rows)))):
            targets = torch.full((rows,), LABEL_IGNORE_INDEX)
            targets[supervised] = torch.randint(0, VOCAB, (len(supervised),), generator=generator)
            for window in (len(supervised), len(supervised) + 5):
                plane = logits.clone().requires_grad_(True)
                loss = bf16_cross_entropy_sum(plane, targets, torch.tensor(window))
                (gradient,) = torch.autograd.grad(loss, plane)
                label = f"ce {rows} rows, {name} labels, window count {window}"
                if not bool(torch.isfinite(loss)) or not bool(torch.isfinite(gradient.float()).all()):
                    findings.append(f"{label}: loss {float(loss)} or its gradient is not finite")
                    continue
                if not supervised and (float(loss) != 0.0 or bool((gradient != 0).any())):
                    findings.append(f"{label}: an empty window must score 0 with a zero gradient, got {float(loss)}")
                    continue
                expected = torch.nn.functional.cross_entropy(
                    logits.float(), targets, ignore_index=LABEL_IGNORE_INDEX, reduction="sum"
                ) / max(window, 1)
                if abs(float(loss) - float(expected)) > 1e-5 * max(1.0, abs(float(expected))):
                    findings.append(f"{label}: loss {float(loss)}, torch {float(expected)}")
    return findings


def _add_norm_findings() -> list[str]:
    findings: list[str] = []
    add_norm.rsqrt = lambda value: 1.0 / add_norm.tl.sqrt_rn(value)
    add_norm._add_rms_norm_forward_kernel = _FloatsAsTensors(add_norm._add_rms_norm_forward_kernel)
    for rows in ROWS:
        for cols in (160, 2560):
            if cols > 160 and rows > 129:
                continue
            generator = torch.Generator().manual_seed(rows + cols)
            x, r = (torch.randn(rows, cols, generator=generator) for _ in range(2))
            w = torch.rand(cols, generator=generator) + 0.5
            s, y, rstd = add_norm._kernel_forward(x, r, w, 1e-6)
            s_ref, y_ref, rstd_ref = add_norm._reference_forward(x, r, w, 1e-6)
            for name, actual, expected in (("s", s, s_ref), ("y", y, y_ref), ("rstd", rstd, rstd_ref.flatten())):
                if not bool(torch.isfinite(actual).all()) or not torch.allclose(
                    actual, expected, rtol=1e-5, atol=1e-6
                ):
                    findings.append(f"add_norm forward {name} {rows}x{cols}: not finite or off torch")
    return findings


def _adam_findings() -> list[str]:
    findings: list[str] = []
    group = {"betas": (0.9, 0.999), "lr": 1e-3, "eps": 1e-8, "weight_decay": 0.0}
    for size in ADAM_SIZES:
        for fused in (True, False):
            for name, grad in (("zero", 0.0), ("unit", 1.0), ("tiny", 1e-30)):
                p = nn.Parameter(torch.linspace(-1, 1, size).to(torch.bfloat16))
                before = p.detach().clone()
                p.grad = torch.full_like(p, grad)
                state = {"step": 1, "exp_avg": torch.zeros_like(p), "exp_avg_sq": torch.zeros_like(p)}
                adamw_bf16_step(p, "w", state, group, fused=fused)
                label = f"adamw {size} elements, {name} gradient, {'fused' if fused else 'eager'}"
                values = (p.detach(), state["exp_avg"], state["exp_avg_sq"])
                if not all(bool(torch.isfinite(value.float()).all()) for value in values):
                    findings.append(f"{label}: a parameter or a moment is not finite")
                elif grad == 0.0 and not torch.equal(p.detach(), before):
                    findings.append(f"{label}: a zero gradient moved the parameter")
    return findings


def interpreted_findings() -> list[str]:
    return _cross_entropy_findings() + _add_norm_findings() + _adam_findings()
