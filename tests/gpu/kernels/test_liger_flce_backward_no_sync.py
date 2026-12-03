#!/usr/bin/env python
"""Liger's fused linear cross-entropy backward runs without a host sync and with the gradients it always produced.

Stock Liger tests ``torch.equal(grad_output, torch.tensor(1.0))``, an upload plus a read back that holds the host until
every queued kernel retires. ``patch_fused_linear_cross_entropy_backward`` multiplies on the device instead, so the
backward must raise nothing under ``torch.cuda.set_sync_debug_mode("error")`` while the stock control must, and the
gradients must match stock bit for bit at a unit, a scaled and a zero ``grad_output``.
"""

import torch
from liger_kernel.ops import fused_linear_cross_entropy as liger_flce_ops
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy

from halo.model_loading.liger.cross_entropy import patch_fused_linear_cross_entropy_backward
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

SEED = 42
ROWS, HIDDEN, VOCAB = 1024, 512, 8192
# 1.0 is Liger's shortcut, 1 / 1024 the mean over a batch the trainer divides by, 0.0 a fully masked step.
GRAD_OUTPUTS = (1.0, 1.0 / ROWS, 0.3, 0.0)


def _fused_backward(device, grad_output: float, sync_mode: str):
    """One forward, then the backward at ``grad_output`` under ``torch.cuda.set_sync_debug_mode(sync_mode)``. Returns
    whether the backward raised on a synchronizing call, and the gradients (``None`` when it did)."""
    generator = torch.Generator(device=device).manual_seed(SEED)
    hidden = torch.randn(ROWS, HIDDEN, device=device, dtype=torch.bfloat16, generator=generator).requires_grad_(True)
    weight = torch.randn(VOCAB, HIDDEN, device=device, dtype=torch.bfloat16, generator=generator)
    weight = (weight * 0.05).requires_grad_(True)
    target = torch.randint(0, VOCAB, (ROWS,), device=device, generator=generator)
    loss = liger_fused_linear_cross_entropy(hidden, weight, target, reduction="sum", accum_dtype=torch.float32)
    loss = getattr(loss, "loss", loss)
    seed = None if grad_output == 1.0 else torch.tensor(grad_output, device=device)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode(sync_mode)
    try:
        loss.backward(seed)
    except RuntimeError as error:
        if "synchronizing" not in str(error):
            raise
        return True, None, None
    finally:
        torch.cuda.set_sync_debug_mode("default")
    return False, hidden.grad, weight.grad


def _check_no_sync_and_same_gradients(device) -> None:
    stock = liger_flce_ops.fused_linear_cross_entropy_backward
    for grad_output in GRAD_OUTPUTS:
        liger_flce_ops.fused_linear_cross_entropy_backward = stock
        stock_synced, _, _ = _fused_backward(device, grad_output, "error")
        _, stock_dx, stock_dw = _fused_backward(device, grad_output, "default")
        patch_fused_linear_cross_entropy_backward()
        _fused_backward(device, grad_output, "default")  # compiles the scale kernel outside the debug mode
        patched_synced, _, _ = _fused_backward(device, grad_output, "error")
        _, dx, dw = _fused_backward(device, grad_output, "default")
        log(f"  grad_output {grad_output:.4g}: stock synced={stock_synced}, patched synced={patched_synced}")
        assert stock_synced, "the stock backward did not sync: this check no longer sees the shortcut"
        assert not patched_synced, f"the patched backward synchronized the host at grad_output {grad_output}"
        assert torch.equal(dx, stock_dx), f"dx differs from stock at grad_output {grad_output}"
        assert torch.equal(dw, stock_dw), f"dW differs from stock at grad_output {grad_output}"


@gpu_test_main(min_world_size=1, prefix="test_liger_flce_backward_no_sync")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    torch.cuda.set_device(ctx.device)
    stock = liger_flce_ops.fused_linear_cross_entropy_backward
    try:
        record_check(checks, "no_sync_and_stock_gradients", lambda: _check_no_sync_and_same_gradients(ctx.device))
    finally:
        liger_flce_ops.fused_linear_cross_entropy_backward = stock
    return {"checks": checks}


if __name__ == "__main__":
    run()
