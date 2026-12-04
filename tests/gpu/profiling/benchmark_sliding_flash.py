#!/usr/bin/env python
"""Gemma 4's sliding layer at 8,192 tokens on one GPU, forward and backward: the compiled FlexAttention call the
model runs today against the windowed flash varlen entry it takes once the layer's own widths decide, each timed and
each compared with a per-query-block fp64 reference of the same window.

One arm per process, since an arm whose kernel rejects the shape must not leave the next one a poisoned context.
"""

import argparse
import json
import os

import torch
import triton

from halo.models.attention.sdpa_flex_sliding import _window_flash_kernel, flex_sliding_attention, window_documents
from tests.common.attention_stubs import causal_attention
from tests.common.numerics import fro_rel_err
from tests.common.sliding_reference import fp64_reference

# Gemma 4 26B-A4B's sliding layers: 256-wide heads, a 1,024-token window, eight KV heads to sixteen query heads.
HEADS, KV_HEADS, HEAD_DIM, WINDOW = 16, 8, 256, 1024
SCALING = 1.0  # RMS-normed heads of unit norm carry no scale, so the module passes 1.0.
ARMS = ("flex", "flash", "fa2")


def _module_arm(query, key, value, grad, window: int):
    """The module's own call on the dense window mask a training row builds, through the resolver under test. The module
    answers token-major ``[B, S, H, D]``, so its output leaves head-major here, the reference's layout; the gradients
    of its head-major inputs already are."""
    module = causal_attention(HEADS, KV_HEADS, HEAD_DIM)
    positions = torch.arange(query.shape[-2], device=query.device)
    mask = ((positions[None] <= positions[:, None]) & (positions[:, None] - positions[None] < window))[None, None]
    grad_tokens = grad.transpose(1, 2)

    def step():
        out, _ = flex_sliding_attention(module, query, key, value, mask, scaling=SCALING, sliding_window=window)
        out.backward(grad_tokens)
        return out.detach().transpose(1, 2)

    def grads():
        return [query.grad, key.grad, value.grad]

    return step, [query, key, value], {"cu_seqlens": window_documents(mask, window).tolist()}, grads


def _fa2_arm(query, key, value, grad, window: int):
    """The windowed FA2 call on its own token-major operands: the floor the dispatch's entry should reach. Its operands
    and their gradients stay token-major for the kernel, so both leave here head-major, as the reference holds them."""
    from flash_attn import flash_attn_func  # noqa: PLC0415 - optional dependency

    params = [t.detach().transpose(1, 2).contiguous().requires_grad_() for t in (query, key, value)]
    grad_tokens = grad.transpose(1, 2).contiguous()

    def step():
        out = flash_attn_func(*params, causal=True, window_size=(window - 1, 0), softmax_scale=SCALING)
        out.backward(grad_tokens)
        return out.detach().transpose(1, 2)

    def grads():
        return [t.grad.transpose(1, 2) for t in params]

    return step, params, {"operands": "token-major, one document"}, grads


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seq", type=int, default=8192)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.arm == "flex":
        os.environ["HALO_SLIDING_FLASH"] = "0"  # The A/B's other side: the same call, kept on FlexAttention.

    torch.manual_seed(0)
    query, key, value = (
        torch.randn(1, heads, args.seq, HEAD_DIM, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for heads in (HEADS, KV_HEADS, KV_HEADS)
    )
    grad = torch.randn(1, HEADS, args.seq, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    step, params, fields, grads = (
        _fa2_arm(query, key, value, grad, WINDOW)
        if args.arm == "fa2"
        else _module_arm(query, key, value, grad, WINDOW)
    )

    def fwd_bwd():
        for tensor in params:
            tensor.grad = None
        return step()

    fwd_bwd()  # The compile or the first launch lands here, outside the timed region.
    record = {
        "arm": args.arm,
        "seq": args.seq,
        "heads": HEADS,
        "kv_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "window": WINDOW,
        "torch": torch.__version__,
        "windowed_build": _window_flash_kernel() is not None,
        "gpu": torch.cuda.get_device_name(),
        **fields,
    }
    try:
        record["fwd_bwd_ms"] = triton.testing.do_bench(fwd_bwd, warmup=10, rep=50)
    except Exception as exc:  # A backend rejecting this shape is a result, not a crash.
        record["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    # One accumulation only: the timed reps leave their own gradient behind, which would double the error reported.
    out = fwd_bwd()
    reference, reference_grads = fp64_reference(query, key, value, grad, WINDOW, SCALING)
    record["error_out"] = fro_rel_err(out, reference)
    for name, actual, want in zip(("error_dq", "error_dk", "error_dv"), grads(), reference_grads, strict=True):
        record[name] = fro_rel_err(actual, want)
    print("SLIDING_FLASH_SUMMARY " + json.dumps(record), flush=True)
    with open(args.out, "a") as f:
        f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
