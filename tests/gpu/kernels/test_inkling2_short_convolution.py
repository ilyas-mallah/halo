"""Inkling 2's fused short convolutions on CUDA against the eager chain the family's patch runs on a packed row, and a
packed fp64 row against its documents read alone. The shapes are the judged ones: the hidden width after each sublayer,
the key/value width on the full layers' dynamic variant, and the small span edges the interpreter proved. fp32 differs
from the chain only by the window sum's order, so the bound is ``_FP32``; bf16 rounds both sides to an eight-bit
mantissa, so the bound is ``_BF16``."""

import torch

from tests.common.harness import gpu_test_main, record_check
from tests.common.short_convolution_reference import _BF16, _FP32, dynamic_findings, packed_findings, static_findings

_STATIC_CASES = {
    "static_1024x2304_k4_bf16": {
        "length": 1024,
        "width": 2304,
        "kernel_size": 4,
        "dtype": torch.bfloat16,
        "padding": False,
    },
    "static_1024x2304_k4_fp32_padded": {
        "length": 1024,
        "width": 2304,
        "kernel_size": 4,
        "dtype": torch.float32,
        "padding": True,
    },
    "static_4096x1024_k4_bf16": {
        "length": 4096,
        "width": 1024,
        "kernel_size": 4,
        "dtype": torch.bfloat16,
        "padding": False,
    },
    "static_26x33_k2_fp32": {"length": 26, "width": 33, "kernel_size": 2, "dtype": torch.float32, "padding": False},
}
_DYNAMIC_CASES = {
    "dynamic_1024x1024_h8_k4_bf16": {
        "length": 1024,
        "width": 1024,
        "heads": 8,
        "kernel_size": 4,
        "dtype": torch.bfloat16,
        "padding": False,
    },
    "dynamic_1024x2304_h24_k4_fp32_padded": {
        "length": 1024,
        "width": 2304,
        "heads": 24,
        "kernel_size": 4,
        "dtype": torch.float32,
        "padding": True,
    },
}


def _no_findings(findings: list[str]) -> None:
    assert not findings, findings


@gpu_test_main(exact_world_size=1, prefix="inkling2_short_convolution")
def run(ctx):
    device = ctx.device
    checks: dict[str, bool] = {}
    for name, case in _STATIC_CASES.items():
        record_check(checks, name, lambda case=case: _no_findings(static_findings(**case, device=device)))
    for name, case in _DYNAMIC_CASES.items():
        record_check(checks, name, lambda case=case: _no_findings(dynamic_findings(**case, device=device)))
    record_check(checks, "packed_against_documents", lambda: _no_findings(packed_findings(device=device)))
    return {"checks": checks, "bounds": {"fp32": _FP32, "bf16": _BF16}}


if __name__ == "__main__":
    run()
