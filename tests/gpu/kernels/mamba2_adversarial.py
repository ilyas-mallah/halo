#!/usr/bin/env python3
"""Independent recurrence checks for the public mamba2_scan function."""

import argparse
import importlib
import math
import traceback

import torch
import torch.nn.functional as F


def reference(values, initial, offsets, softplus, limits):
    x, dt, a, b, c, d, bias = values
    step = dt + bias.to(dt.dtype)
    step = (F.softplus(step) if softplus else step).clamp(*limits).double()
    x, a, b, c, d = (v.double() for v in (x, a, b, c, d))
    batch, length, heads, width = x.shape
    groups, state_size = b.shape[-2:]
    if heads % groups:
        raise ValueError("heads must be divisible by groups")
    x, step, b, c = (v.reshape(batch * length, *v.shape[2:]) for v in (x, step, b, c))
    edges = offsets if offsets is not None else list(range(0, (batch + 1) * length, length))
    outputs, finals = [], []
    for seq, (start, end) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        state = (
            torch.zeros(heads, width, state_size, device=x.device, dtype=torch.float64)
            if initial is None
            else initial[seq].double()
        )
        for t in range(start, end):
            bt = b[t].repeat_interleave(heads // groups, 0)
            ct = c[t].repeat_interleave(heads // groups, 0)
            state = (
                torch.exp(a * step[t])[:, None, None] * state + (x[t] * step[t, :, None])[:, :, None] * bt[:, None, :]
            )
            outputs.append((state * ct[:, None, :]).sum(-1) + d[:, None] * x[t])
        finals.append(state)
    return torch.stack(outputs).reshape(batch, length, heads, width), torch.stack(finals)


def make_values(length, dtype, noncontiguous, stress):
    torch.manual_seed(20261201 + length)
    device = "cuda"

    def rand(shape, activation=True):
        shape = tuple(shape)
        value = torch.randn(*shape[:-1], shape[-1] * (2 if noncontiguous else 1), device=device)
        if noncontiguous:
            value = value[..., ::2]
        return value.to(dtype if activation else torch.float32).detach().requires_grad_()

    x = rand((2, length, 8, 16))
    dt = rand((2, length, 8))
    b = rand((2, length, 2, 16))
    c = rand((2, length, 2, 16))
    a = (-torch.linspace(0.01 if stress else 1, 80 if stress else 16, 8, device=device)).requires_grad_()
    d = torch.linspace(-1, 1, 8, device=device).requires_grad_()
    with torch.no_grad():
        d[3] = 0
    bias = torch.linspace(-8 if stress else -4, 3 if stress else -2, 8, device=device).requires_grad_()
    return x, dt, a, b, c, d, bias


def evaluate(scan, values, start, offsets, softplus, limits, weights):
    leaves = [v.detach().requires_grad_() for v in values]
    state = start.detach().requires_grad_() if start is not None else None
    if scan is None:
        out, final = reference(leaves, state, offsets, softplus, limits)
    else:
        cu_cpu = None if offsets is None else torch.tensor(offsets, dtype=torch.int32)
        cu = None if cu_cpu is None else cu_cpu.cuda()
        out, final = scan(
            *leaves,
            softplus,
            limits,
            initial_states=state,
            return_final_states=True,
            cu_seqlens=cu,
            cu_seqlens_cpu=cu_cpu,
        )
    loss = (out.double() * weights[0]).sum() + (final.double() * weights[1]).sum()
    grads = torch.autograd.grad(loss, leaves + ([state] if state is not None else []))
    return [out.detach().double(), final.detach().double(), *(g.detach().double() for g in grads)]


def compare(got, expected):
    names = ("output", "state", "dx", "ddt", "dA", "dB", "dC", "dD", "dbias", "dinitial")
    result = {}
    for name, actual, target in zip(names[: len(got)], got, expected, strict=True):
        error = torch.linalg.vector_norm(actual - target).item()
        scale = torch.linalg.vector_norm(target).item()
        result[name] = error / max(scale, 1e-12)
    return result


def run_case(scan, length, dtype, packed, noncontiguous, stress, carry):
    values = make_values(length, dtype, noncontiguous, stress)
    if packed == "tiny":
        offsets = list(range(2 * length + 1))
    elif packed == "boundary":
        offsets = [0, 1, 64, 128, 2 * length]
    else:
        offsets = None
    spans = len(offsets) - 1 if offsets else 2
    torch.manual_seed(710 + length)
    start = torch.randn(spans, 8, 16, 16, device="cuda") * 0.1 if carry else None
    weights = (
        torch.randn_like(values[0], dtype=torch.float64),
        torch.randn(spans, 8, 16, 16, device="cuda", dtype=torch.float64),
    )
    softplus, limits = (False, (0.0, 0.2)) if stress else (True, (0.001, 0.1))
    expected = evaluate(None, values, start, offsets, softplus, limits, weights)
    got = evaluate(scan, values, start, offsets, softplus, limits, weights)
    errors = compare(got, expected)
    threshold = 0.03 if dtype == torch.bfloat16 else 0.002
    print("  " + " ".join(f"{name}={error:.3g}" for name, error in errors.items()), flush=True)
    failures = {name: error for name, error in errors.items() if not math.isfinite(error) or error > threshold}
    if failures:
        raise AssertionError(f"relative L2 errors exceed {threshold}: {failures}")
    repeat = evaluate(scan, values, start, offsets, softplus, limits, weights)
    if any(not torch.equal(a, b) for a, b in zip(got, repeat, strict=True)):
        raise AssertionError("repeat produced different outputs or gradients")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", default="halo.kernels.mamba2_scan")
    args = parser.parse_args()
    scan = importlib.import_module(args.module).mamba2_scan
    cases = [
        (1, torch.float32, None, False, False, True),
        (63, torch.float32, None, False, False, False),
        (64, torch.bfloat16, None, False, False, True),
        (65, torch.bfloat16, "tiny", False, False, True),
        (129, torch.float32, "boundary", False, False, True),
        (65, torch.float32, None, True, False, False),
        (65, torch.float32, None, False, True, True),
    ]
    failed = 0
    for case in cases:
        print(f"CASE {case}", flush=True)
        try:
            run_case(scan, *case)
            print("PASS", flush=True)
        except Exception:
            failed += 1
            traceback.print_exc()
            print("FAIL", flush=True)
    print(f"RESULT {len(cases) - failed}/{len(cases)} passed", flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
