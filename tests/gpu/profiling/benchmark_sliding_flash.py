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

# Gemma 4 26B-A4B's sliding layers: 256-wide heads, a 1,024-token window, eight KV heads to sixteen query heads.
HEADS, KV_HEADS, HEAD_DIM, WINDOW = 16, 8, 256, 1024
SCALING = 1.0  # RMS-normed heads of unit norm carry no scale, so the module passes 1.0.
ARMS = ("flex", "flash", "fa2")


def fp64_reference(query, key, value, grad, window: int = WINDOW):
    """The window's attention in fp64, one query block of ``window`` rows at a time: the block reads the keys from
    ``window - 1`` behind its first row to its own last, so no block squares the whole row."""
    group = query.shape[1] // key.shape[1]
    query_d, key_d, value_d = (t.detach().double().requires_grad_() for t in (query, key, value))
    keys, values = (t.repeat_interleave(group, dim=1) for t in (key_d, value_d))
    outs = []
    for start in range(0, query.shape[-2], window):
        stop = min(start + window, query.shape[-2])
        first = max(0, start - window + 1)
        rows = torch.arange(start, stop, dtype=torch.float64)[:, None]
        columns = torch.arange(first, stop, dtype=torch.float64)[None]
        scores = query_d[:, :, start:stop] @ keys[:, :, first:stop].transpose(-1, -2) * SCALING
        allowed = (columns <= rows) & (rows - columns < window)
        out = torch.softmax(scores.masked_fill(~allowed, float("-inf")), -1) @ values[:, :, first:stop]
        outs.append(out)
        out.backward(grad[:, :, start:stop].double())
    return torch.cat(outs, dim=-2), (query_d.grad, key_d.grad, value_d.grad)


def _module_arm(query, key, value, grad, window: int):
    """The module's own call on the dense window mask a training row builds, through the resolver under test."""
    module = causal_attention(HEADS, KV_HEADS, HEAD_DIM)
    positions = torch.arange(query.shape[-2], device="cuda")
    mask = ((positions[None] <= positions[:, None]) & (positions[:, None] - positions[None] < window))[None, None]
    grad_tokens = grad.transpose(1, 2)

    def step():
        out, _ = flex_sliding_attention(module, query, key, value, mask, scaling=SCALING, sliding_window=window)
        out.backward(grad_tokens)
        return out.detach()

    return step, [query, key, value], {"cu_seqlens": window_documents(mask, window).tolist()}


def _fa2_arm(query, key, value, grad, window: int):
    """The windowed FA2 call on its own token-major operands: the floor the dispatch's entry should reach."""
    from flash_attn import flash_attn_func  # noqa: PLC0415 - optional dependency

    params = [t.detach().transpose(1, 2).contiguous().requires_grad_() for t in (query, key, value)]
    grad_tokens = grad.transpose(1, 2).contiguous()

    def step():
        out = flash_attn_func(*params, causal=True, window_size=(window - 1, 0), softmax_scale=SCALING)
        out.backward(grad_tokens)
        return out.detach().transpose(1, 2)

    return step, params, {"operands": "token-major, one document"}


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
    step, params, fields = (
        _fa2_arm(query, key, value, grad, WINDOW)
        if args.arm == "fa2"
        else _module_arm(query, key, value, grad, WINDOW)
    )

    def fwd_bwd():
        for tensor in params:
            tensor.grad = None
        step()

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
    out = step()
    reference, reference_grads = fp64_reference(query, key, value, grad)
    record["error_out"] = fro_rel_err(out, reference)
    for name, param, want in zip(("error_dq", "error_dk", "error_dv"), params, reference_grads, strict=True):
        record[name] = fro_rel_err(param.grad.float(), want)
    print("SLIDING_FLASH_SUMMARY " + json.dumps(record), flush=True)
    with open(args.out, "a") as f:
        f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
