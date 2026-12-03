#!/usr/bin/env python
"""Lightning's fused Mamba mixer against the mixer in float64 built from plain torch ops and the float64 recurrence: the
output and the gradients of the input and of every parameter, on one row, on packed documents and on a padded batch,
relative L2 at 0.002 in fp32 and 0.03 in bf16, a bitwise repeat, and the saving and recomputing backwards agreeing."""

import copy
import functools

import torch
import torch.nn.functional as F
from transformers import NemotronHConfig
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.models.families.nemotron_h import _mixer_forward_without_cache, apply_nemotron_h_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.mamba2_reference import discretized_dt, mamba2_reference
from tests.common.nemotron_h import nemotron_h_lightning_config
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

_BARS = {torch.float32: 2e-3, torch.bfloat16: 3e-2}
# A narrower mixer whose fp32 backward fits a 99 KB shared memory; Lightning's fp32 backward needs Hopper's.
_NARROW = {"ssm_state_size": 64, "mamba_num_heads": 32, "n_groups": 4}
_LIGHTNING_FP32_SMEM = 164 * 1024


def _mixer(device, dtype, overrides):
    torch.manual_seed(1234)
    config = NemotronHConfig(**(nemotron_h_lightning_config() | overrides))
    mixer = nemotron_modeling.NemotronHMamba2Mixer(config, layer_idx=0)
    with torch.no_grad():
        # Stock init leaves the output below bf16 rounding of its input; these put every term in play.
        mixer.in_proj.weight.mul_(20.0)
        mixer.norm.weight.mul_(1 + 0.1 * torch.randn_like(mixer.norm.weight))
        mixer.D.copy_(1 + 0.1 * torch.randn_like(mixer.D))
        mixer.conv1d.bias.normal_(0, 0.1)
    return mixer.to(device=device, dtype=dtype).train()


def _reference(m, hidden, seq_idx, mask):
    """The mixer in the dtype of its parameters from torch ops, each document of a row alone."""
    if mask is not None:
        hidden = hidden * mask[..., None]
    gate, conv_in, raw = m.in_proj(hidden).split([m.intermediate_size, m.conv_dim, m.num_heads], dim=-1)
    batch, length, _ = hidden.shape
    ids = torch.zeros(batch, length, dtype=torch.long, device=hidden.device) if seq_idx is None else seq_idx
    weight = m.conv1d.weight
    taps = weight.shape[-1]
    rows = []
    for row in range(batch):
        pieces = []
        for doc in ids[row].unique_consecutive():
            span = conv_in[row, ids[row] == doc].T[None]
            pieces.append(F.conv1d(F.pad(span, (taps - 1, 0)), weight, m.conv1d.bias, groups=m.conv_dim)[0].T)
        rows.append(torch.cat(pieces))
    xbc = F.silu(torch.stack(rows))
    if mask is not None:
        xbc = xbc * mask[..., None]
    width = m.n_groups * m.ssm_state_size
    x, B, C = xbc.split([m.intermediate_size, width, width], dim=-1)
    step = discretized_dt(raw, m.dt_bias, True, m.time_step_limit)
    offsets = [0]
    for row in range(batch):
        counts = ids[row].unique_consecutive(return_counts=True)[1]
        offsets += (offsets[-1] + torch.cumsum(counts, 0)).tolist()
    grouped = (batch, length, m.n_groups, m.ssm_state_size)
    y, _ = mamba2_reference(
        x.reshape(batch, length, m.num_heads, m.head_dim),
        step,
        -torch.exp(m.A_log),
        B.reshape(grouped),
        C.reshape(grouped),
        m.D,
        cu_seqlens=torch.tensor(offsets),
    )
    u = y.reshape(batch, length, -1) * F.silu(gate)
    groups = u.view(batch, length, -1, m.norm.group_size)
    normed = groups * torch.rsqrt(groups.pow(2).mean(-1, keepdim=True) + m.norm.variance_epsilon)
    return m.out_proj(normed.view_as(u) * m.norm.weight)


def _evaluate(mixer, run, hidden, weights):
    mixer.zero_grad(set_to_none=True)
    leaf = hidden.detach().clone().requires_grad_()
    out = run(mixer, leaf)
    (out.double() * weights).sum().backward()
    grads = {name: p.grad.double().clone() for name, p in mixer.named_parameters()}
    return {"output": out.detach().double(), "input": leaf.grad.double(), **grads}


def _fused(seq_idx, mask, keep, mixer, hidden):
    mixer.keep_scan_intermediates = keep
    return _mixer_forward_without_cache(mixer, hidden, mask, seq_idx=seq_idx)


def _check(device, dtype, batch, length, docs=None, padded=False, overrides=None):
    smem = torch.cuda.get_device_properties(device).shared_memory_per_block_optin
    if dtype == torch.float32 and overrides is None and smem < _LIGHTNING_FP32_SMEM:
        log("  skipped: Lightning's fp32 backward needs more shared memory than this GPU has")
        return
    mixer = _mixer(device, dtype, overrides or {})
    wide = copy.deepcopy(mixer).double()
    generator = torch.Generator(device=device).manual_seed(7)
    hidden = torch.randn(batch, length, mixer.hidden_size, device=device, generator=generator).to(dtype)
    weights = torch.randn(batch, length, mixer.hidden_size, device=device, generator=generator, dtype=torch.float64)
    seq_idx = None
    if docs is not None:
        seq_idx = torch.zeros(batch, length, dtype=torch.int32, device=device)
        for start in docs:
            seq_idx[:, start:] += 1
    mask = None
    if padded:
        mask = torch.ones(batch, length, dtype=torch.long, device=device)
        mask[1:, length // 3 :] = 0
    expected = _evaluate(wide, functools.partial(_reference, seq_idx=seq_idx, mask=mask), hidden.double(), weights)
    got = _evaluate(mixer, functools.partial(_fused, seq_idx, mask, False), hidden, weights)
    errors = {name: fro_rel_err(value, expected[name]) for name, value in got.items()}
    log("  relative L2  " + ", ".join(f"{name} {error:.3g}" for name, error in errors.items()))
    failed = {name: error for name, error in errors.items() if not error <= _BARS[dtype]}
    assert not failed, f"fused mixer exceeds {_BARS[dtype]} against float64: {failed}"
    for keep in (False, True):
        again = _evaluate(mixer, functools.partial(_fused, seq_idx, mask, keep), hidden, weights)
        differ = [name for name, value in again.items() if not torch.equal(value, got[name])]
        assert not differ, f"keep={keep} repeat differs bitwise in {differ}"


@gpu_test_main(exact_world_size=1, prefix="mamba2_mixer")
def run(ctx):
    apply_nemotron_h_patches()
    checks: dict[str, bool] = {}
    cases = {
        "bf16_row": (torch.bfloat16, 1, 1024),
        "fp32_row_tail": (torch.float32, 1, 300),
        "bf16_packed": (torch.bfloat16, 2, 700, (1, 65, 300, 301)),
        "fp32_packed": (torch.float32, 1, 257, (64, 130)),
        "fp32_narrow_packed": (torch.float32, 2, 257, (64, 130), False, _NARROW),
        "fp32_narrow_padded": (torch.float32, 2, 200, None, True, _NARROW),
        "bf16_padded": (torch.bfloat16, 2, 384, None, True),
    }
    for name, case in cases.items():
        record_check(checks, name, functools.partial(_check, ctx.device, *case))
    return {"checks": checks}


if __name__ == "__main__":
    run()
