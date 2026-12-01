#!/usr/bin/env python
"""Mamba-2's fused causal conv with silu against float64: output and the gradient of the input, weight and bias at
Lightning's 6144 channels and 4 taps, from a strided slice of the projection's row, on one and two rows, with packed
documents each convolved alone, on extreme inputs, and against the unfused ops it replaces, which it must match at
least as closely."""

import functools
import math

import torch
import torch.nn.functional as F

from halo.kernels.mamba2_conv import causal_conv1d_silu
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

_SEED = 1234
_CHANNELS, _TAPS, _PROJECTED = 6144, 4, 4096 + 6144 + 64
_BAR = 6e-3
_AS_GOOD = 1.25
_DOCUMENTS = (700, 333, 1, 64, 1000, 17, 1, 8, 128, 128, 128, 128, 3, 505)


def _inputs(device, batch, tokens, scale=1.0, shift=0.0):
    generator = torch.Generator(device=device).manual_seed(_SEED)

    def normal(*shape):
        return torch.randn(*shape, generator=generator, device=device)

    projected = (shift + scale * normal(batch, tokens, _PROJECTED)).bfloat16()
    return {
        "projected": projected,
        "weight": (0.5 * normal(_CHANNELS, _TAPS)).bfloat16(),
        "bias": (0.1 * normal(_CHANNELS)).bfloat16(),
    }, normal(batch, tokens, _CHANNELS).bfloat16()


def _seq_idx(device, batch, tokens):
    ids = torch.cat([torch.full((length,), i, device=device) for i, length in enumerate(_DOCUMENTS)])
    ids = (
        ids[:tokens]
        if ids.numel() >= tokens
        else torch.cat([ids, torch.full((tokens - ids.numel(),), len(_DOCUMENTS), device=device)])
    )
    return (ids + 100 * torch.arange(batch, device=device)[:, None]).int()


def _reference(leaves, grad, seq_idx, dtype):
    """The conv as taps in ``dtype``: shifted copies with the row's start and the document's start zeroed."""
    projected, weight, bias = (leaves[n].detach().to(dtype).requires_grad_() for n in ("projected", "weight", "bias"))
    x = projected[..., 4096 : 4096 + _CHANNELS]
    tokens = x.shape[1]
    pre = bias[None, None, :].expand_as(x)
    for tap in range(_TAPS):
        shift = _TAPS - 1 - tap
        moved = F.pad(x, (0, 0, shift, 0))[:, :tokens]
        if seq_idx is not None:
            same = F.pad(seq_idx, (shift, 0), value=-1)[:, :tokens] == seq_idx
            moved = moved * same[..., None]
        pre = pre + weight[:, tap] * moved
    out = F.silu(pre)
    out.backward(grad.to(dtype))
    return out.detach().double(), {
        "projected": projected.grad.double(),
        "weight": weight.grad.double(),
        "bias": bias.grad.double(),
    }


def _unfused(leaves, grad, seq_idx):
    """The fallback upstream runs without the CUDA conv: a grouped convolution in bf16, then silu."""
    projected, weight, bias = (leaves[n].detach().clone().requires_grad_() for n in ("projected", "weight", "bias"))
    x = projected[..., 4096 : 4096 + _CHANNELS].transpose(1, 2)
    out = F.conv1d(x, weight.unsqueeze(1), bias, padding=_TAPS - 1, groups=_CHANNELS)[:, :, : x.shape[-1]]
    out = F.silu(out).transpose(1, 2)
    out.backward(grad)
    return out.detach().double(), {
        "projected": projected.grad.double(),
        "weight": weight.grad.double(),
        "bias": bias.grad.double(),
    }


def _fused(leaves, grad, seq_idx):
    projected, weight, bias = (leaves[n].detach().clone().requires_grad_() for n in ("projected", "weight", "bias"))
    out = causal_conv1d_silu(projected[..., 4096 : 4096 + _CHANNELS], weight, bias, seq_idx)
    out.backward(grad)
    return out.detach().double(), {
        "projected": projected.grad.double(),
        "weight": weight.grad.double(),
        "bias": bias.grad.double(),
    }


def _errors(got, reference):
    errors = {"output": fro_rel_err(got[0], reference[0])}
    errors.update({f"d_{n}": fro_rel_err(g, reference[1][n]) for n, g in got[1].items()})
    return errors


def _check(device, batch, tokens, packed=False, **kwargs):
    leaves, grad = _inputs(device, batch, tokens, **kwargs)
    seq_idx = _seq_idx(device, batch, tokens) if packed else None
    reference = _reference(leaves, grad, seq_idx, torch.float64)
    fused = _errors(_fused(leaves, grad, seq_idx), reference)
    log(f"  {batch}x{tokens} packed={packed} {kwargs}: " + ", ".join(f"{n} {e:.1e}" for n, e in fused.items()))
    for name, error in fused.items():
        assert math.isfinite(error), f"{name} is not finite"
        assert error <= _BAR, f"{name} {error:.2e} over {_BAR}"
    if not packed:
        unfused = _errors(_unfused(leaves, grad, None), reference)
        for name, error in fused.items():
            assert error <= _AS_GOOD * unfused[name] + 1e-6, (
                f"{name} {error:.2e} worse than unfused {unfused[name]:.2e}"
            )


@gpu_test_main(exact_world_size=1, prefix="mamba2_conv")
def run(ctx):
    device = ctx.device
    checks: dict[str, bool] = {}
    for batch, tokens in ((1, 1), (1, 5), (1, 1001), (2, 4096)):
        record_check(checks, f"matches_float64[{batch}x{tokens}]", functools.partial(_check, device, batch, tokens))
    for batch, tokens in ((1, 2999), (2, 2999)):
        record_check(
            checks,
            f"packed_documents[{batch}x{tokens}]",
            functools.partial(_check, device, batch, tokens, packed=True),
        )
    record_check(checks, "extreme_scale", functools.partial(_check, device, 1, 1001, scale=300.0))
    record_check(checks, "saturated_negative", functools.partial(_check, device, 1, 1001, shift=-8.0, scale=4.0))
    return {"checks": checks}


if __name__ == "__main__":
    run()
