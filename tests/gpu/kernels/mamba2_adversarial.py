#!/usr/bin/env python3
"""Independent recurrence checks for the public mamba2_scan function."""

import argparse
import functools
import gc
import importlib
import math
import traceback
from collections.abc import Callable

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


def make_values(length, dtype, noncontiguous, stress, dims=(8, 16, 2, 16)):
    torch.manual_seed(20261201 + length)
    device = "cuda"
    heads, width, groups, state = dims

    def rand(shape, activation=True):
        shape = tuple(shape)
        value = torch.randn(*shape[:-1], shape[-1] * (2 if noncontiguous else 1), device=device)
        if noncontiguous:
            value = value[..., ::2]
        return value.to(dtype if activation else torch.float32).detach().requires_grad_()

    x = rand((2, length, heads, width))
    dt = rand((2, length, heads))
    b = rand((2, length, groups, state))
    c = rand((2, length, groups, state))
    a = (-torch.linspace(0.01 if stress else 1, 80 if stress else 16, heads, device=device)).requires_grad_()
    d = torch.linspace(-1, 1, heads, device=device).requires_grad_()
    with torch.no_grad():
        d[3] = 0
    bias = torch.linspace(-8 if stress else -4, 3 if stress else -2, heads, device=device).requires_grad_()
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


def run_case(scan, length, dtype, packed, noncontiguous, stress, carry, dims=(8, 16, 2, 16)):
    values = make_values(length, dtype, noncontiguous, stress, dims)
    if packed == "tiny":
        offsets = list(range(2 * length + 1))
    elif packed == "boundary":
        offsets = [0, 1, 64, 128, 2 * length]
    else:
        offsets = None
    spans = len(offsets) - 1 if offsets else 2
    torch.manual_seed(710 + length)
    heads, width, _, state = dims
    start = torch.randn(spans, heads, width, state, device="cuda") * 0.1 if carry else None
    weights = (
        torch.randn_like(values[0], dtype=torch.float64),
        torch.randn(spans, heads, width, state, device="cuda", dtype=torch.float64),
    )
    softplus, limits = (False, (0.0, 0.2)) if stress else (True, (0.001, 0.1))
    expected = evaluate(None, values, start, offsets, softplus, limits, weights)
    got = evaluate(scan, values, start, offsets, softplus, limits, weights)
    errors = compare(got, expected)
    threshold = 0.03 if dtype == torch.bfloat16 else 0.002
    print("  " + " ".join(f"{name}={error:.3g}" for name, error in errors.items()), flush=True)
    failures = {name: error for name, error in errors.items() if not math.isfinite(error) or error > threshold}
    if failures:
        names = list(errors)
        for name in failures:
            index = names.index(name)
            delta = (got[index] - expected[index]).abs().max().item()
            norm = torch.linalg.vector_norm(expected[index]).item()
            print(f"  {name} max_abs={delta:.6g} reference_l2={norm:.6g}", flush=True)
        raise AssertionError(f"relative L2 errors exceed {threshold}: {failures}")
    repeat = evaluate(scan, values, start, offsets, softplus, limits, weights)
    if any(not torch.equal(a, b) for a, b in zip(got, repeat, strict=True)):
        raise AssertionError("repeat produced different outputs or gradients")


def invalid_groups(scan):
    values = list(make_values(2, torch.float32, False, False))
    values[0] = values[0][:, :, :7, :]
    values[1] = values[1][:, :, :7]
    for index in (2, 5, 6):
        values[index] = values[index][:7]
    try:
        scan(*values, True, (0.0, 0.1))
        torch.cuda.synchronize()
    except (ValueError, RuntimeError, AssertionError, IndexError) as error:
        print(f"  rejected: {type(error).__name__}: {error}", flush=True)
        return
    raise AssertionError("seven heads with two groups were accepted")


def allocation_scaling(scan):
    peaks = []
    for length in (512, 1024, 2048):
        values = make_values(length, torch.bfloat16, False, False)
        scan(*values, True, (0.001, 0.1))[0].sum().backward()
        torch.cuda.synchronize()
        del values
        gc.collect()
        torch.cuda.empty_cache()
        values = make_values(length, torch.bfloat16, False, False)
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        output, _ = scan(*values, True, (0.001, 0.1))
        output.sum().backward()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - baseline
        peaks.append(peak)
        print(f"  length={length} peak_extra_bytes={peak}", flush=True)
        del output, values
        gc.collect()
    ratio = peaks[-1] / max(peaks[-2], 1)
    print(f"  doubling_ratio={ratio:.3f}", flush=True)
    if ratio > 3.5:
        raise AssertionError(f"peak allocated memory grew {ratio:.3f}x when length doubled")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", default="halo.kernels.mamba2_scan")
    parser.add_argument("--case", type=int, choices=range(11))
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.2)
    scan = importlib.import_module(args.module).mamba2_scan
    cases = [
        (1, torch.float32, None, False, False, True),
        (63, torch.float32, None, False, False, False),
        (64, torch.bfloat16, None, False, False, True),
        (65, torch.bfloat16, "tiny", False, False, True),
        (129, torch.float32, "boundary", False, False, True),
        (65, torch.float32, None, True, False, False),
        (65, torch.float32, None, False, True, True),
        (65, torch.bfloat16, None, False, False, True, (8, 16, 2, 32)),
        (1, torch.bfloat16, None, False, False, True, (64, 64, 8, 128)),
    ]
    checks: list[tuple[str, Callable[[], None]]] = [
        (str(case), functools.partial(run_case, scan, *case)) for case in cases
    ]
    checks.extend(
        [("invalid_groups", lambda: invalid_groups(scan)), ("allocation_scaling", lambda: allocation_scaling(scan))]
    )
    selected = list(enumerate(checks)) if args.case is None else [(args.case, checks[args.case])]
    failed = 0
    for index, (name, check) in selected:
        print(f"CASE {index} {name}", flush=True)
        try:
            check()
            print("PASS", flush=True)
        except Exception:
            failed += 1
            traceback.print_exc()
            print("FAIL", flush=True)
    print(f"RESULT {len(selected) - failed}/{len(selected)} passed", flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
