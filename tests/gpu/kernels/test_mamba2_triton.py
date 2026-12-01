#!/usr/bin/env python
"""Check the Triton SSD response and each input gradient against the float64 oracle."""

import functools
import math

import torch

from halo.kernels.mamba2_triton import mamba2_scan, warm_mamba2_scan
from tests.common.harness import gpu_test_main, record_check
from tests.common.mamba2_reference import discretized_dt, mamba2_reference
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

_LIMIT = (0.0, float("inf"))
_HEADS, _WIDTH, _GROUPS, _STATE = 64, 64, 8, 128
_PACKED = (0, 1, 65, 194, 449, 514)


def _inputs(device, batch, length, stress):
    rng = torch.Generator(device=device).manual_seed(1234)

    def normal(*shape, dtype=torch.float32):
        return torch.randn(*shape, generator=rng, device=device, dtype=dtype)

    step = torch.empty(_HEADS, device=device).uniform_(math.log(0.001), math.log(0.1), generator=rng).exp()
    magnitude = torch.empty(_HEADS, device=device).uniform_(1, 16, generator=rng)
    noise = 0.1 * normal(batch, length, _HEADS)
    if stress:
        step.fill_(0.1)
        magnitude.fill_(16)
        noise.zero_()
    return {
        "x": normal(batch, length, _HEADS, _WIDTH, dtype=torch.bfloat16),
        "dt": noise.bfloat16(),
        "A": -magnitude,
        "B": normal(batch, length, _GROUPS, _STATE, dtype=torch.bfloat16),
        "C": normal(batch, length, _GROUPS, _STATE, dtype=torch.bfloat16),
        "D": 1 + 0.1 * normal(_HEADS),
        "dt_bias": step + torch.log(-torch.expm1(-step)),
    }, rng


def _evaluate(inputs, start, weights, edges, reference):
    leaves = {
        name: (value.double() if reference and name not in ("dt", "dt_bias") else value).detach().requires_grad_()
        for name, value in inputs.items()
    }
    x, dt, A, B, C, D, bias = leaves.values()
    initial = None if start is None else (start.double() if reference else start).detach().requires_grad_()
    if reference:
        step = discretized_dt(dt, bias, True, _LIMIT)
        output, final = mamba2_reference(x, step, A, B, C, D, initial, edges)
    else:
        output, final = mamba2_scan(x, dt, A, B, C, D, bias, True, _LIMIT, initial, True, edges, edges)
    assert final is not None
    loss = (output.double() * weights[0]).sum() + (final.double() * weights[1]).sum()
    if initial is not None:
        leaves["initial"] = initial
    grads = torch.autograd.grad(loss, tuple(leaves.values()))
    gradients = {f"d{name}": grad for name, grad in zip(leaves, grads, strict=True)}
    return {"output": output.detach(), "final": final.detach(), **gradients}


def _check(device, batch, length, *, stress=False, packed=False, mixer_init=False):
    edges = torch.tensor(_PACKED) if packed else None
    docs = batch if edges is None else len(edges) - 1
    inputs, rng = _inputs(device, batch, length, stress)
    if mixer_init:
        inputs["A"] = -torch.arange(1, _HEADS + 1, device=device, dtype=torch.float32)
        inputs["dt_bias"].fill_(1)
    state_shape = (docs, _HEADS, _WIDTH, _STATE)
    start = 0.25 * torch.randn(state_shape, device=device, generator=rng) if packed else None
    weights = (
        torch.randn(inputs["x"].shape, dtype=torch.float64, device=device, generator=rng),
        torch.randn(state_shape, dtype=torch.float64, device=device, generator=rng),
    )
    expected = _evaluate(inputs, start, weights, edges, reference=True)
    actual = _evaluate(inputs, start, weights, edges, reference=False)
    errors = {name: fro_rel_err(value.double(), expected[name].double()) for name, value in actual.items()}
    log("  relative L2  " + ", ".join(f"{name} {error:.6g}" for name, error in errors.items()))
    limits = {"output": 3e-3, "final": 4e-3}
    failed = [name for name, error in errors.items() if not error <= limits.get(name, 1.5e-2)]
    assert not failed, f"Triton SSD exceeds the float64 tolerance on {failed}"


@gpu_test_main(exact_world_size=1, prefix="mamba2_triton")
def run(ctx):
    checks: dict[str, bool] = {}
    record_check(
        checks,
        "warm_layouts",
        functools.partial(warm_mamba2_scan, ctx.device, torch.bfloat16, _HEADS, _WIDTH, _GROUPS, _STATE),
    )
    record_check(checks, "init_ranges", functools.partial(_check, ctx.device, 1, 2048))
    record_check(checks, "mixer_init", functools.partial(_check, ctx.device, 1, 512, mixer_init=True))
    record_check(checks, "fast_decay", functools.partial(_check, ctx.device, 1, 1024, stress=True))
    record_check(checks, "dense_partial_tail", functools.partial(_check, ctx.device, 2, 129))
    record_check(checks, "packed_with_initial_state", functools.partial(_check, ctx.device, 2, 257, packed=True))
    return {"checks": checks}


if __name__ == "__main__":
    run()
