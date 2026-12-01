#!/usr/bin/env python
"""Nemotron-H's fused Mamba epilogue (``D`` skip, silu gate, per-group RMSNorm, weight) against float64: output and every
gradient at Lightning's width, on strided slices of the wider tensors the mixer holds, with a bf16 and an fp32 scan
output, on extreme inputs, and against the unfused ops it replaces, which it must match at least as closely."""

import functools

import torch
import torch.nn.functional as F

from halo.kernels.mamba2_gated_norm import gated_group_rms_norm
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

_SEED = 1234
# The Lightning release: 64 heads of 64 channels in 8 groups, layer_norm_epsilon 1e-5.
_HEADS, _HEAD_DIM, _GROUPS, _EPS = 64, 64, 8, 1e-5
_WIDTH = _HEADS * _HEAD_DIM
_GROUP = _WIDTH // _GROUPS
# The in projection's row: gate, conv channels, dt; the skip input and the gate are slices of it.
_WIDER = {"x": _WIDTH + 2 * _GROUPS * 128, "gate": _WIDTH + _WIDTH + 2 * _GROUPS * 128 + _HEADS}
# One bf16 rounding of the output, and of every gradient that leaves as bf16 (about 1.1e-3 rms).
_BAR = 4e-3
# Against what the unfused ops reach, the kernel may not be worse by more than this factor.
_AS_GOOD = 1.25


def _inputs(device, tokens, *, scan_dtype, weight_dtype, scan_scale=1.0, gate_scale=1.0, skip=True):
    generator = torch.Generator(device=device).manual_seed(_SEED)

    def normal(*shape):
        return torch.randn(*shape, generator=generator, device=device)

    x_wide = normal(1, tokens, _WIDER["x"]).bfloat16()
    gate_wide = normal(1, tokens, _WIDER["gate"]).bfloat16() * 1
    values = {
        "scan_output": (scan_scale * normal(1, tokens, _HEADS, _HEAD_DIM)).to(scan_dtype),
        "gate": (gate_scale * gate_wide[..., :_WIDTH]).bfloat16(),
        "weight": (1 + 0.1 * normal(_WIDTH)).to(weight_dtype),
    }
    if skip:
        values["skip_input"] = x_wide[..., :_WIDTH].reshape(1, tokens, _HEADS, _HEAD_DIM)
        values["skip_scale"] = (1 + 0.1 * normal(_HEADS)).to(weight_dtype)
    return values, normal(1, tokens, _WIDTH).bfloat16()


def _strided(values, tokens):
    """The same numbers with the skip input and the gate as slices of rows several times as wide."""
    wide = {}
    x = values["skip_input"].reshape(1, tokens, _WIDTH)
    holder = torch.zeros(1, tokens, _WIDER["x"], device=x.device, dtype=x.dtype)
    holder[..., :_WIDTH] = x
    wide["skip_input"] = holder[..., :_WIDTH].view(1, tokens, _HEADS, _HEAD_DIM)
    gate_holder = torch.zeros(1, tokens, _WIDER["gate"], device=x.device, dtype=x.dtype)
    gate_holder[..., :_WIDTH] = values["gate"]
    wide["gate"] = gate_holder[..., :_WIDTH]
    return {**values, **wide}


def _reference(values, grad, dtype):
    """The epilogue as one expression in ``dtype``: no kernel, no rounding but the dtype's own."""
    leaves = {name: value.detach().to(dtype).requires_grad_() for name, value in values.items()}
    y = leaves["scan_output"]
    if "skip_input" in leaves:
        y = y + leaves["skip_scale"][:, None] * leaves["skip_input"]
    y = y.reshape(1, -1, _WIDTH)
    u = y * F.silu(leaves["gate"])
    groups = u.reshape(1, -1, _GROUPS, _GROUP)
    normed = groups * torch.rsqrt(groups.pow(2).mean(-1, keepdim=True) + _EPS)
    out = leaves["weight"] * normed.reshape(1, -1, _WIDTH)
    out.backward(grad.to(dtype))
    return out.detach().double(), {name: leaf.grad.double() for name, leaf in leaves.items()}


def _unfused(values, grad):
    """What the mixer runs today: fp32 skip add, upstream's gated norm, cast to bf16."""
    leaves = {name: value.detach().clone().requires_grad_() for name, value in values.items()}
    y = leaves["scan_output"].float()
    if "skip_input" in leaves:
        y = y + leaves["skip_scale"][:, None].float() * leaves["skip_input"].float()
    y = y.reshape(1, -1, _WIDTH)
    h = y * F.silu(leaves["gate"].float())
    groups = h.reshape(1, -1, _GROUPS, _GROUP)
    groups = groups * torch.rsqrt(groups.pow(2).mean(-1, keepdim=True) + _EPS)
    out = (leaves["weight"] * groups.reshape(1, -1, _WIDTH)).to(torch.bfloat16)
    out.backward(grad)
    return out.detach().double(), {name: leaf.grad.double() for name, leaf in leaves.items()}


def _kernel(values, grad):
    leaves = {name: value.detach().clone().requires_grad_() for name, value in values.items()}
    out = gated_group_rms_norm(
        leaves["scan_output"],
        leaves["gate"],
        leaves["weight"],
        _EPS,
        _GROUP,
        torch.bfloat16,
        skip_input=leaves.get("skip_input"),
        skip_scale=leaves.get("skip_scale"),
        head_dim=_HEAD_DIM,
    )
    out.backward(grad)
    return out.detach().double(), {name: leaf.grad.double() for name, leaf in leaves.items()}


def _compare(label, values, grad, bar=_BAR):
    reference = _reference(values, grad, torch.float64)
    fused, unfused = _kernel(values, grad), _unfused(values, grad)
    errors = {"output": fro_rel_err(fused[0], reference[0])}
    errors.update({f"d_{name}": fro_rel_err(fused[1][name], reference[1][name]) for name in fused[1]})
    base = {"output": fro_rel_err(unfused[0], reference[0])}
    base.update({f"d_{name}": fro_rel_err(unfused[1][name], reference[1][name]) for name in unfused[1]})
    log(f"  {label}: " + ", ".join(f"{name} {err:.1e} (unfused {base[name]:.1e})" for name, err in errors.items()))
    for name, err in errors.items():
        assert torch.isfinite(torch.tensor(err)), f"{label}: {name} is not finite"
        assert err <= bar, f"{label}: {name} {err:.2e} over {bar}"
        assert err <= _AS_GOOD * base[name] + 1e-6, (
            f"{label}: {name} {err:.2e} worse than the unfused {base[name]:.2e}"
        )


def _check(device, tokens, strided=False, **kwargs):
    values, grad = _inputs(device, tokens, **kwargs)
    _compare(
        f"{tokens} tokens {kwargs}", _strided(values, tokens) if strided and "skip_input" in values else values, grad
    )


def _check_extremes(device):
    values, grad = _inputs(device, 512, scan_dtype=torch.bfloat16, weight_dtype=torch.bfloat16)
    values["scan_output"][:, 0:8] = 0
    values["skip_input"] = values["skip_input"].clone()
    values["skip_input"][:, 0:8] = 0
    values["gate"] = values["gate"].clone()
    values["gate"][:, 8:16] = 40.0
    values["gate"][:, 16:24] = -40.0
    values["gate"][:, 24:32] = 0.0
    values["scan_output"][:, 32:40] *= 1e3
    values["scan_output"][:, 40:48] *= 1e-3
    _compare("zeros, saturated gates, scales 1e3 and 1e-3", values, grad, bar=6e-3)


@gpu_test_main(exact_world_size=1, prefix="mamba2_gated_norm")
def run(ctx):
    device = ctx.device
    checks: dict[str, bool] = {}
    for tokens in (1, 7, 1001, 4096):
        for scan_dtype in (torch.bfloat16, torch.float32):
            record_check(
                checks,
                f"matches_float64[{tokens},{scan_dtype}]",
                functools.partial(
                    _check, device, tokens, strided=True, scan_dtype=scan_dtype, weight_dtype=torch.bfloat16
                ),
            )
    record_check(
        checks,
        "matches_float64[no_skip]",
        functools.partial(_check, device, 1001, scan_dtype=torch.float32, weight_dtype=torch.float32, skip=False),
    )
    record_check(checks, "matches_float64[extremes]", functools.partial(_check_extremes, device))
    return {"checks": checks}


if __name__ == "__main__":
    run()
