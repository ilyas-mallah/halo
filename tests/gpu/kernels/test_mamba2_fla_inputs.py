#!/usr/bin/env python
"""The fused FLA inputs of a Mamba-2 layer (``dt`` bias, softplus, clamp, repeated queries and keys, ``x * dt``,
``A * dt``) against float64: the four outputs and the gradient of ``x``, ``dt``, ``B``, ``C``, ``A`` and ``dt_bias``
at Lightning's heads, groups and state, from strided views of the wider tensors the mixer holds, at Mamba's init
ranges, at the softplus threshold and under a binding clamp, and against the unfused ops it replaces, which it must
match at least as closely."""

import functools
import math

import torch
import torch.nn.functional as F

from halo.kernels.mamba2_fla_inputs import fla_scan_inputs
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

_SEED = 1234
# The Lightning release: 64 heads of 64 channels, 8 groups, state 128.
_HEADS, _GROUPS, _HEAD_DIM, _STATE = 64, 8, 64, 128
_INNER = _HEADS * _HEAD_DIM
_CONV_DIM = _INNER + 2 * _GROUPS * _STATE
_PROJECTED = _INNER + _CONV_DIM + _HEADS
# bf16 rounding of an output or gradient (about 1.1e-3 rms); the reductions land in bf16 or fp32 parameters.
_BAR = 6e-3
_AS_GOOD = 1.25


def _values(
    device, tokens, *, a_range=(1, 16), dt_range=(1e-3, 1e-1), dt_noise=0.1, dt_shift=0.0, dtype=torch.bfloat16
):
    generator = torch.Generator(device=device).manual_seed(_SEED)

    def normal(*shape):
        return torch.randn(*shape, generator=generator, device=device)

    step = torch.empty(_HEADS, device=device).uniform_(*map(math.log, dt_range), generator=generator).exp()
    conv = normal(1, tokens, _CONV_DIM).to(dtype)
    projected = torch.zeros(1, tokens, _PROJECTED, device=device, dtype=dtype)
    projected[..., _INNER + _CONV_DIM :] = (dt_shift + dt_noise * normal(1, tokens, _HEADS)).to(dtype)
    return {
        "conv": conv,
        "dt_slice": projected,
        "A_log": torch.empty(_HEADS, device=device).uniform_(*a_range, generator=generator).log(),
        "dt_bias": (step + torch.log(-torch.expm1(-step))).to(dtype),
    }


def _views(leaves, tokens):
    conv, dt = leaves["conv"], leaves["dt_slice"][..., _INNER + _CONV_DIM :]
    x = conv[..., :_INNER].view(1, tokens, _HEADS, _HEAD_DIM)
    b = conv[..., _INNER : _INNER + _GROUPS * _STATE].view(1, tokens, _GROUPS, _STATE)
    c = conv[..., _INNER + _GROUPS * _STATE :].view(1, tokens, _GROUPS, _STATE)
    return x, dt, b, c


def _unfused(x, dt, A, b, c, dt_bias, lo, hi, wide):
    """The lines ``mamba2_scan`` runs ahead of the kernel; ``wide`` runs them in float64 with no rounding."""
    to = torch.float64 if wide else torch.float32
    if wide:
        dt, dt_bias = dt.double(), dt_bias.double()
    dt = dt + dt_bias.to(dt.dtype)
    dt = torch.clamp(F.softplus(dt), min=lo, max=hi).to(to)
    xf = x.to(to)
    kernel_dtype = torch.float64 if wide else x.dtype
    q, k = (t.to(kernel_dtype).repeat_interleave(_HEADS // _GROUPS, dim=2) for t in (c, b))
    v = (xf * dt[..., None]).to(kernel_dtype)
    return q, k, v, A.to(to) * dt


def _run(values, cotangents, limit, softplus, runner):
    leaves = {name: value.detach().clone().requires_grad_() for name, value in values.items()}
    x, dt, b, c = _views(leaves, values["conv"].shape[1])
    A = -torch.exp(leaves["A_log"].float() if runner != "wide" else leaves["A_log"].double())
    if runner == "fused":
        outputs = fla_scan_inputs(x, dt, A, leaves["dt_bias"], b, c, softplus, limit)
    else:
        outputs = _unfused(x, dt, A, b, c, leaves["dt_bias"], *limit, runner == "wide")
    torch.autograd.backward(outputs, [t.to(o.dtype) for t, o in zip(cotangents, outputs, strict=True)])
    grads = {name: leaf.grad.double() for name, leaf in leaves.items()}
    return [o.detach().double() for o in outputs], grads


def _errors(got, reference):
    names = ("q", "k", "v", "g")
    errors = {name: fro_rel_err(out, ref) for name, out, ref in zip(names, got[0], reference[0], strict=True)}
    errors.update({f"d_{name}": fro_rel_err(got[1][name], reference[1][name]) for name in got[1]})
    return errors


def _check(device, tokens, limit=(0.0, float("inf")), **kwargs):
    values = _values(device, tokens, **kwargs)
    generator = torch.Generator(device=device).manual_seed(_SEED + 1)
    shapes = (
        (1, tokens, _HEADS, _STATE),
        (1, tokens, _HEADS, _STATE),
        (1, tokens, _HEADS, _HEAD_DIM),
        (1, tokens, _HEADS),
    )
    cotangents = [torch.randn(*shape, generator=generator, device=device) for shape in shapes]
    reference = _run(values, cotangents, limit, True, "wide")
    fused = _errors(_run(values, cotangents, limit, True, "fused"), reference)
    unfused = _errors(_run(values, cotangents, limit, True, "unfused"), reference)
    log(
        f"  {tokens} tokens {kwargs} {limit}: "
        + ", ".join(f"{n} {e:.1e} ({unfused[n]:.1e})" for n, e in fused.items())
    )
    for name, error in fused.items():
        assert math.isfinite(error), f"{name} is not finite"
        # Where the unfused ops themselves clear the bar (a bf16 ``dt`` loses more at the clamp's edge and at one token), so must this.
        assert error <= _BAR or unfused[name] > _BAR, f"{name} {error:.2e} over {_BAR}"
        assert error <= _AS_GOOD * unfused[name] + 1e-6, f"{name} {error:.2e} worse than unfused {unfused[name]:.2e}"


@gpu_test_main(exact_world_size=1, prefix="mamba2_fla_inputs")
def run(ctx):
    device = ctx.device
    checks: dict[str, bool] = {}
    cases = {
        "init_ranges": {},
        "fast_decay": {"a_range": (16, 16), "dt_range": (0.1, 0.1), "dt_noise": 0.0},
        "softplus_threshold": {"dt_noise": 8.0, "dt_shift": 20.0},
        "very_negative": {"dt_noise": 4.0, "dt_shift": -30.0},
    }
    for name, kwargs in cases.items():
        for tokens in (1, 33, 2048):
            record_check(
                checks, f"matches_float64[{name},{tokens}]", functools.partial(_check, device, tokens, **kwargs)
            )
    record_check(checks, "matches_float64[binding_clamp]", functools.partial(_check, device, 1001, limit=(0.05, 0.12)))
    return {"checks": checks}


if __name__ == "__main__":
    run()
