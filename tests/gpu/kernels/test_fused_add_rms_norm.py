#!/usr/bin/env python
"""The fused residual add and RMSNorm backward (``halo/kernels/fused_add_rms_norm.py``) on the card: at odd row
counts and the hidden sizes in play, its gradients are no further from an fp64 differentiation than the torch
reference path's are, and a replay is bit identical."""

import torch

from halo.kernels.fused_add_rms_norm import _kernel_backward, _reference_backward
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

SEED = 42
EPS = 1e-6
ROWS = (1, 3, 100, 3000, 5000, 16384)
WIDTHS = (2560, 3072, 4096, 5120)
# The kernel's fp64 gap may exceed the reference's by this factor, plus an fp32 floor, relative to the largest element.
SLACK = 1.1
FLOOR = 1e-6


def _fp64_gradients(grad_s, grad_y, s, w):
    s64, w64 = s.double().requires_grad_(True), w.double().requires_grad_(True)
    y = w64 * s64 * torch.rsqrt(s64.pow(2).mean(-1, keepdim=True) + EPS)
    ds, dw = torch.autograd.grad(y, (s64, w64), grad_y.double())
    return grad_s.double() + ds, dw


def _gap(value, reference) -> float:
    return ((value.double() - reference).abs().max() / reference.abs().max()).item()


def _check_shapes(device) -> None:
    for width in WIDTHS:
        for rows in ROWS:
            tag = f"{rows}x{width}"
            grad_s, grad_y, s = (torch.randn(rows, width, device=device, dtype=torch.bfloat16) for _ in range(3))
            w = torch.randn(width, device=device, dtype=torch.bfloat16)
            rstd = torch.rsqrt(s.float().pow(2).mean(-1) + EPS)
            want_dx, want_dw = _fp64_gradients(grad_s, grad_y, s, w)
            got_dx, got_dw = _kernel_backward(grad_s, grad_y, s, w, rstd, True)
            ref_dx, ref_dw = _reference_backward(grad_s, grad_y, s, w, rstd.unsqueeze(-1), True)
            for what, got, ref, want in (("dx", got_dx, ref_dx, want_dx), ("dw", got_dw, ref_dw, want_dw)):
                assert _gap(got, want) <= SLACK * _gap(ref, want) + FLOOR, (
                    f"{tag}: {what} is {_gap(got, want):.3e} from fp64, the reference's is {_gap(ref, want):.3e}"
                )
            again_dx, again_dw = _kernel_backward(grad_s, grad_y, s, w, rstd, True)
            assert torch.equal(got_dx, again_dx) and torch.equal(got_dw, again_dw), f"{tag}: a replay differs"
            assert _kernel_backward(grad_s, grad_y, s, w, rstd, False)[1] is None, f"{tag}: needs_dw=False"
        log(f"  width {width}: {len(ROWS)} row counts within the reference's fp64 gap")


@gpu_test_main(min_world_size=1, prefix="test_fused_add_rms_norm")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    torch.cuda.set_device(ctx.device)
    torch.manual_seed(SEED)
    record_check(checks, "backward_matches_fp64_as_well_as_the_reference", lambda: _check_shapes(ctx.device))
    return {"checks": checks}


if __name__ == "__main__":
    run()
