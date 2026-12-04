#!/usr/bin/env python
"""Liger's RMSNorm backward on a schedule that fills the GPU (``halo/kernels/rms_norm_backward.py``), on the card.

``dx`` equals Liger's bit for bit at Qwen3-4B's widths, at odd row counts (one past 2**31 elements) and in three
dtypes; ``dw`` agrees within one rounding step and replays itself; a call the kernels do not take returns Liger's own
result; the bound ``LigerRMSNormFunction`` runs the kernels and matches the unbound one through autograd; and both
gradients are no further from an fp64 RMSNorm than Liger's are.
"""

import torch
from liger_kernel.ops import rms_norm as liger_rms_norm
from liger_kernel.ops.rms_norm import LigerRMSNormFunction
from liger_kernel.ops.utils import calculate_settings

from halo.kernels import rms_norm_backward as ours
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

SEED = 42
EPS = 1e-6
# Qwen3-4B: hidden 2560, head_dim 128 with 32 query and 8 key-value heads, here at 4096 tokens; the odd shapes leave a
# partial tile, a partial program, a width off a power of two and a row count of one.
SHAPES = [
    (4096, 2560),
    (4096 * 32, 128),
    (4096 * 8, 128),
    (1, 2560),
    (7, 2560),
    (4097, 2560),
    (100003, 2560),
    (32769, 128),
    (131073, 128),
    (65537, 192),
    (3001, 3072),
    (1025, 5120),
    (40000, 96),
    (9, 4096),
]
# Row counts and widths of the fp64 comparison: a single row, a partial tile, several programs, the 16,384 tokens of a
# step; the widths are the hidden sizes in play and the 128-wide head rows.
FP64_ROWS = (1, 3, 100, 3000, 5000, 16384)
FP64_WIDTHS = (128, 2560, 3072, 4096, 5120)
# The fp64 gap of ours may exceed Liger's by this factor, plus an fp32 floor, relative to the reference's largest element.
FP64_SLACK = 1.1
FP64_FLOOR = 1e-6
# 840000 x 2560 is 2.15e9 elements, past int32 indexing.
LARGE_SHAPE = (840000, 2560)
DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# One rounding step of the weight dtype, relative to the element, plus fp32 reassociation noise of a sum of rows,
# relative to the vector's largest element.
DW_RTOL = {torch.bfloat16: 2**-7, torch.float16: 2**-10, torch.float32: 2**-22}
DW_REASSOCIATION = 1e-5


def _backward(function, dY, X, W, RSTD, casting_mode=ours._LLAMA_CASTING_MODE, **kwargs):
    block_size, num_warps = calculate_settings(X.shape[-1])
    return function(dY.clone(), X, W, RSTD, 0.0, casting_mode, block_size, num_warps, True, None, **kwargs)


def _case(rows, cols, dtype, device):
    X = torch.randn(rows, cols, device=device, dtype=dtype)
    dY = torch.randn(rows, cols, device=device, dtype=dtype)
    W = torch.randn(cols, device=device, dtype=dtype)
    RSTD = torch.rsqrt(X.float().pow(2).mean(-1) + EPS)
    return dY, X, W, RSTD


def _check_shapes(device) -> None:
    liger = ours._liger_backward
    for dtype in DTYPES:
        for rows, cols in SHAPES:
            tag = f"{rows}x{cols} {dtype}"
            dY, X, W, RSTD = _case(rows, cols, dtype, device)
            want_dx, want_dw = _backward(liger, dY, X, W, RSTD)
            got_dx, got_dw = _backward(ours.rms_norm_backward, dY, X, W, RSTD)
            again_dx, again_dw = _backward(ours.rms_norm_backward, dY, X, W, RSTD)
            assert torch.equal(got_dx, want_dx), f"{tag}: dx differs from Liger's"
            assert torch.equal(got_dx, again_dx) and torch.equal(got_dw, again_dw), f"{tag}: a replay differs"
            gap = (got_dw.float() - want_dw.float()).abs()
            allowed = DW_RTOL[dtype] * want_dw.float().abs() + DW_REASSOCIATION * want_dw.float().abs().max()
            assert (gap <= allowed).all(), f"{tag}: dw is {gap.max().item():.3e} off Liger's"
            no_dx, no_dw = _backward(ours.rms_norm_backward, dY, X, W, RSTD, needs_dw=False)
            assert no_dw is None and torch.equal(no_dx, want_dx), f"{tag}: needs_dw=False"
        log(f"  {dtype}: {len(SHAPES)} shapes equal")
    dY, X, W, RSTD = _case(*LARGE_SHAPE, torch.bfloat16, device)
    want_dx, _ = _backward(liger, dY, X, W, RSTD)
    assert torch.equal(_backward(ours.rms_norm_backward, dY, X, W, RSTD)[0], want_dx), "int32-overflow shape differs"


def _fp64_gradients(dY, X, W):
    """RMSNorm ``w * x * rsqrt(mean(x**2) + eps)`` in fp64, differentiated by autograd."""
    x, w = X.double().requires_grad_(True), W.double().requires_grad_(True)
    y = w * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
    return torch.autograd.grad(y, (x, w), dY.double())


def _relative_gap(value, reference) -> float:
    return ((value.double() - reference).abs().max() / reference.abs().max()).item()


def _check_against_fp64(device) -> None:
    liger = ours._liger_backward
    for dtype in (torch.bfloat16, torch.float32):
        for cols in FP64_WIDTHS:
            for rows in FP64_ROWS:
                tag = f"{rows}x{cols} {dtype}"
                dY, X, W, RSTD = _case(rows, cols, dtype, device)
                want_dx, want_dw = _fp64_gradients(dY, X, W)
                ours_dx, ours_dw = _backward(ours.rms_norm_backward, dY, X, W, RSTD)
                liger_dx, liger_dw = _backward(liger, dY, X, W, RSTD)
                for what, got, theirs, want in (
                    ("dx", ours_dx, liger_dx, want_dx),
                    ("dw", ours_dw, liger_dw, want_dw),
                ):
                    ours_gap, liger_gap = _relative_gap(got, want), _relative_gap(theirs, want)
                    assert ours_gap <= FP64_SLACK * liger_gap + FP64_FLOOR, (
                        f"{tag}: {what} is {ours_gap:.3e} from fp64, Liger's is {liger_gap:.3e}"
                    )
        log(f"  {dtype}: {len(FP64_WIDTHS) * len(FP64_ROWS)} shapes within Liger's fp64 gap")


def _check_declined_call_is_ligers(device) -> None:
    dY, X, W, RSTD = _case(4096, 2560, torch.bfloat16, device)
    gemma = liger_rms_norm._str_to_casting_mode["gemma"]
    got = _backward(ours.rms_norm_backward, dY, X, W, RSTD, casting_mode=gemma)
    want = _backward(ours._liger_backward, dY, X, W, RSTD, casting_mode=gemma)
    assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1]), "the Gemma casting mode left Liger's result"


def _check_bound_function_through_autograd(device) -> None:
    ours.patch_liger_rms_norm_backward()
    assert liger_rms_norm.rms_norm_backward is ours.rms_norm_backward, "the patch did not bind"
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        return ours.rms_norm_backward(*args, **kwargs)

    for rows, cols in ((4096, 2560), (4096 * 32, 128)):
        dY, X, W, _ = _case(rows, cols, torch.bfloat16, device)
        grads = {}
        for bound in (False, True):
            liger_rms_norm.rms_norm_backward = counted if bound else ours._liger_backward
            x, w = X.clone().requires_grad_(True), W.clone().requires_grad_(True)
            LigerRMSNormFunction.apply(x, w, EPS, 0.0, "llama", True).backward(dY.clone())
            grads[bound] = (x.grad, w.grad)
        assert torch.equal(grads[True][0], grads[False][0]), f"{rows}x{cols}: input gradient differs through autograd"
        assert len(calls) == 1, "the bound backward did not run the kernels"
        calls.clear()
        assert torch.allclose(grads[True][1].float(), grads[False][1].float(), rtol=2**-6, atol=1e-3)


@gpu_test_main(min_world_size=1, prefix="test_rms_norm_backward")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    torch.cuda.set_device(ctx.device)
    torch.manual_seed(SEED)
    log("\n--- dx and dw against Liger, three dtypes ---")
    record_check(checks, "matches_liger_on_every_shape", lambda: _check_shapes(ctx.device))
    log("\n--- against fp64 ---")
    record_check(checks, "no_further_from_fp64_than_liger", lambda: _check_against_fp64(ctx.device))
    log("\n--- a call the kernels do not take ---")
    record_check(checks, "declined_call_is_ligers", lambda: _check_declined_call_is_ligers(ctx.device))
    log("\n--- the bound autograd function ---")
    record_check(checks, "bound_function_matches", lambda: _check_bound_function_through_autograd(ctx.device))
    return {"checks": checks}


if __name__ == "__main__":
    run()
