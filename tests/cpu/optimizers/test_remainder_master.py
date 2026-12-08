"""The fp32 expert master held as a bf16 weight plus an int16 remainder (``HALO_BF16_REMAINDER_MASTER``)."""

import copy
import types

import pytest
import torch
from torch import nn
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_optimizer_state_dict,
    set_optimizer_state_dict,
)
from triton.backends.compiler import GPUTarget

from halo.distributed.expert_parallel.config import EPConfig
from halo.optimizers import adamw_bf16, remainder_master
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.optimizers.remainder_master import (
    REMAINDER_KEY,
    is_remainder_master,
    join_fp32,
    mark_remainder_master,
    reject_unsupported_run,
    remainder_master_enabled,
    split_fp32,
)
from halo.optimizers.stochastic_rounding import SR_BLOCK_SIZE
from halo.trainers.construction import optimizer_selection
from halo.trainers.construction.optimizer_selection import mark_ep_expert_masters
from tests.common.repo import probe_findings
from tests.cpu.optimizers.test_adamw_bf16_fused_launch import _compiled_asm, _CudaParameter

# The Mistral offline GRPO row's optimizer: lr and the toolkit's betas and eps, no weight decay, clip at 1.0.
ROW_HYPERPARAMETERS = {"lr": 5.0e-6, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.0}


def _bits(value: torch.Tensor) -> torch.Tensor:
    return value.contiguous().view(torch.int32 if value.dtype == torch.float32 else torch.int16)


def _fp32_from_halves(high_patterns: torch.Tensor, lows: torch.Tensor) -> torch.Tensor:
    """Every fp32 whose top half is ``high_patterns`` (int32 0..65535) and bottom half is one of ``lows``."""
    bits = (high_patterns[:, None] << 16) | lows[None, :]
    return bits.reshape(-1).to(torch.int32).view(torch.float32)


def _finite(value: torch.Tensor) -> torch.Tensor:
    return torch.isfinite(value)


def canonical_fp32(value: torch.Tensor) -> torch.Tensor:
    """What an fp32 master becomes once stored: itself, or one ulp below at the lone tie of split_fp32."""
    return join_fp32(*split_fp32(value))


def master_fp32(param: torch.Tensor, state: dict) -> torch.Tensor:
    """The fp32 master of a remainder master: what a checkpoint of an fp32 expert parameter would hold."""
    return join_fp32(param.detach(), state[REMAINDER_KEY])


def test_bf16_half_is_round_to_nearest_even_and_the_rest_rebuilds_but_one_tie():
    highs = torch.arange(1 << 16, dtype=torch.int32)
    lows = torch.cat(
        [
            torch.tensor([0, 1, 0x7FFF, 0x8000, 0x8001, 0xFFFF], dtype=torch.int32),
            torch.randint(0, 1 << 16, (58,), generator=torch.Generator().manual_seed(1), dtype=torch.int32),
        ]
    )
    value = _fp32_from_halves(highs, lows)
    value = value[_finite(value)]
    high, remainder = split_fp32(value)
    assert torch.equal(_bits(high), _bits(value.to(torch.bfloat16)))
    rebuilt = join_fp32(high, remainder)
    # The lone tie: the low half is 0x8000 and round to nearest even rounded down (the truncated half is even).
    low_half = _bits(value) & 0xFFFF
    truncated_even = ((_bits(value) >> 16) & 1) == 0
    tie_down = (low_half == 0x8000) & truncated_even
    assert tie_down.any()
    assert torch.equal(_bits(rebuilt)[~tie_down], _bits(value)[~tie_down])
    assert torch.equal(_bits(rebuilt)[tie_down], _bits(value)[tie_down] - 1)
    # What is stored there rounds to the same bf16 value as what the update computed, and it is the canonical form.
    assert torch.equal(_bits(rebuilt.to(torch.bfloat16)), _bits(high))
    assert torch.equal(canonical_fp32(rebuilt), rebuilt)


def test_no_split_into_a_nearest_even_half_and_an_int16_can_rebuild_every_fp32():
    """An even bf16 value is the round to nearest even of 65,537 fp32 values; an int16 distinguishes 65,536."""
    one = 0x3F80
    values = _fp32_from_halves(
        torch.tensor([one - 1, one], dtype=torch.int32), torch.arange(1 << 16, dtype=torch.int32)
    )
    mapped_to_one = (values.to(torch.bfloat16).view(torch.int16) == one).sum().item()
    assert mapped_to_one == (1 << 16) + 1


def test_nan_and_infinity_keep_their_class():
    value = torch.tensor([float("nan"), float("inf"), -float("inf"), 0.0, -0.0, 3.4028235e38, 1e-45])
    high, remainder = split_fp32(value)
    rebuilt = join_fp32(high, remainder)
    assert torch.isnan(rebuilt[0]) and torch.isinf(rebuilt[1:3]).all()
    assert torch.equal(_bits(rebuilt[3:]), _bits(value[3:]))


def _step_pair(steps, sizes, *, seed=3):
    """The remainder master on bf16 CPU parameters against fp32 parameters stepped by the current eager fp32 update,
    both fed the same bf16 gradients and clip scale. Returns the remainder run, its fp32 twin that is re-canonicalized
    after each step (the lone tie), and the plain fp32 twin."""
    gen = torch.Generator().manual_seed(seed)
    start = [(torch.randn(n, generator=gen) * 0.02).bfloat16() for n in sizes]
    master = [nn.Parameter(w.clone()) for w in start]
    for p in master:
        mark_remainder_master(p)
    canonical = [nn.Parameter(w.float()) for w in start]
    plain = [nn.Parameter(w.float()) for w in start]

    def make(params):
        return AdamWBF16([(f"w{i}", p) for i, p in enumerate(params)], **ROW_HYPERPARAMETERS)

    optimizers = [make(master), make(canonical), make(plain)]
    for step in range(steps):
        grads = [(torch.randn(n, generator=gen) * 1e-3).bfloat16() for n in sizes]
        for params, optimizer, widen in zip((master, canonical, plain), optimizers, (False, True, True), strict=True):
            for p, g in zip(params, grads, strict=True):
                p.grad = g.float() if widen else g.clone()
            optimizer.defer_grad_scale(torch.tensor(0.73 + 0.001 * step))
            optimizer.step()
        for p in canonical:
            p.data = canonical_fp32(p.data)
        yield master, optimizers[0], canonical, plain


def test_hundred_steps_rebuild_the_fp32_master_bit_for_bit_and_the_weight_is_its_bf16():
    sizes = (1025, 4999, 66001)
    for step, (master, optimizer, canonical, plain) in enumerate(_step_pair(100, sizes)):
        for p, twin in zip(master, canonical, strict=True):
            fp32 = master_fp32(p, optimizer.state[p])
            assert torch.equal(_bits(fp32), _bits(twin.data)), step
            assert torch.equal(_bits(p.data), _bits(twin.data.to(torch.bfloat16))), step
    # Against the fp32 parameter that is never canonicalized: the lone tie moves a master one fp32 ulp, and the bf16
    # weight differs only where that one ulp decides a later rounding.
    moved = flipped = 0
    max_ulps = 0
    total = sum(sizes)
    for p, twin in zip(master, plain, strict=True):
        exact = master_fp32(p, optimizer.state[p])
        moved += (exact != twin.data).sum().item()
        flipped += (_bits(p.data) != _bits(twin.data.to(torch.bfloat16))).sum().item()
        max_ulps = max(max_ulps, (_bits(exact).to(torch.int64) - _bits(twin.data).to(torch.int64)).abs().max().item())
    print(
        f"100 steps, {total} elements: {moved} masters differ from plain fp32, {flipped} bf16 weights, max {max_ulps} ulp"
    )
    assert max_ulps <= 2
    assert moved <= total * 1e-3
    assert flipped <= 2


def test_moments_and_remainder_state_dtypes():
    p = nn.Parameter(torch.randn(10).bfloat16())
    mark_remainder_master(p)
    optimizer = AdamWBF16([("w", p)], **ROW_HYPERPARAMETERS)
    p.grad = torch.randn(10).bfloat16()
    optimizer.step()
    state = optimizer.state[p]
    assert (state["exp_avg"].dtype, state["exp_avg_sq"].dtype, state[REMAINDER_KEY].dtype) == (
        torch.float32,
        torch.float32,
        torch.int16,
    )
    assert p.dtype == torch.bfloat16 and p.grad.dtype == torch.bfloat16


def test_state_dict_round_trip_keeps_the_remainder_and_the_fp32_moments():
    gen = torch.Generator().manual_seed(5)
    start = (torch.randn(3001, generator=gen) * 0.02).bfloat16()
    first = nn.Parameter(start.clone())
    mark_remainder_master(first)
    a = AdamWBF16([("w", first)], **ROW_HYPERPARAMETERS)
    for _ in range(7):
        first.grad = (torch.randn(3001, generator=gen) * 1e-3).bfloat16()
        a.step()
    # Serialized, as a checkpoint is: ``state_dict`` returns the live state tensors, which a loaded run would then share.
    saved = copy.deepcopy(a.state_dict())
    assert saved["state"][0][REMAINDER_KEY].dtype == torch.int16
    assert (saved["state"][0][REMAINDER_KEY].abs() > 256).any(), "the remainder must exceed what bf16 can hold"

    # A fresh run: the weight is the saved bf16 half, the state comes from the shard.
    second = nn.Parameter(first.data.clone())
    mark_remainder_master(second)
    b = AdamWBF16([("w", second)], **ROW_HYPERPARAMETERS)
    b.load_state_dict(saved)
    state_a, state_b = a.state[first], b.state[second]
    for key in ("exp_avg", "exp_avg_sq", REMAINDER_KEY):
        assert state_b[key].dtype == state_a[key].dtype, key
        assert torch.equal(state_b[key], state_a[key]), key
    assert state_b["step"] == state_a["step"]
    for _ in range(3):
        grad = (torch.randn(3001, generator=gen) * 1e-3).bfloat16()
        first.grad, second.grad = grad, grad.clone()
        a.step()
        b.step()
    assert torch.equal(master_fp32(first, a.state[first]), master_fp32(second, b.state[second]))


def test_dcp_state_dict_round_trip():
    """The path the checkpoint code takes: ``get_optimizer_state_dict`` then ``set_optimizer_state_dict``."""

    def build():
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(33, 17, bias=False)).bfloat16()
        for p in model.parameters():
            mark_remainder_master(p)
        return model, AdamWBF16(list(model.named_parameters()), **ROW_HYPERPARAMETERS)

    model, optimizer = build()
    for _ in range(4):
        for p in model.parameters():
            p.grad = (torch.randn(p.shape) * 1e-3).bfloat16()
        optimizer.step()
    options = StateDictOptions(full_state_dict=False, strict=False)
    osd = get_optimizer_state_dict(model, optimizer, options=options)
    model2, optimizer2 = build()
    for p, q in zip(model.parameters(), model2.parameters(), strict=True):
        q.data.copy_(p.data)
    set_optimizer_state_dict(model2, optimizer2, optim_state_dict=osd, options=options)
    for p, q in zip(model.parameters(), model2.parameters(), strict=True):
        for key in ("exp_avg", "exp_avg_sq", REMAINDER_KEY):
            assert optimizer2.state[q][key].dtype == optimizer.state[p][key].dtype
            assert torch.equal(optimizer2.state[q][key], optimizer.state[p][key]), key


def test_gradient_scale_is_applied_in_fp32_not_rounded_to_bf16():
    """The fp32 master took an fp32 gradient, the bf16 one rounds ``grad * scale`` to bf16 (``adamw_bf16.py``)."""
    gen = torch.Generator().manual_seed(9)
    start = (torch.randn(2048, generator=gen) * 0.02).bfloat16()
    grad = (torch.randn(2048, generator=gen)).bfloat16()
    scale = torch.tensor(0.7777)
    out = []
    for kind in ("remainder", "fp32"):
        p = nn.Parameter(start.clone() if kind == "remainder" else start.float())
        if kind == "remainder":
            mark_remainder_master(p)
        optimizer = AdamWBF16([("w", p)], **ROW_HYPERPARAMETERS)
        p.grad = grad.clone() if kind == "remainder" else grad.float()
        optimizer.defer_grad_scale(scale)
        optimizer.step()
        out.append(optimizer.state[p]["exp_avg"])
    assert torch.equal(out[0], out[1])
    exact = grad.float() * scale
    assert not torch.equal(exact.bfloat16().float(), exact), "the test grid must be one the bf16 rounding would change"


def test_device_skip_leaves_weight_remainder_and_moments():
    p = nn.Parameter((torch.randn(1030) * 0.02).bfloat16())
    mark_remainder_master(p)
    optimizer = AdamWBF16([("w", p)], **ROW_HYPERPARAMETERS)
    p.grad = (torch.randn(1030) * 1e-3).bfloat16()
    optimizer.step()
    before = {key: value.clone() for key, value in optimizer.state[p].items() if torch.is_tensor(value)}
    weight = p.data.clone()
    p.grad = (torch.randn(1030) * 1e-3).bfloat16()
    optimizer.skip_next_step_if(torch.tensor(True))
    optimizer.step()
    optimizer.settle_step(skipped=True)
    assert torch.equal(p.data, weight)
    for key, value in before.items():
        assert torch.equal(optimizer.state[p][key], value), key


class _Args:
    gradient_accumulation_steps = 1


def test_unsupported_runs_are_refused_loudly():
    model = nn.Linear(2, 2).bfloat16()
    reject_unsupported_run(model, _Args(), bf16_optimizer=False)  # nothing marked: any run
    mark_remainder_master(model.weight)
    reject_unsupported_run(model, _Args(), bf16_optimizer=True)
    with pytest.raises(RuntimeError, match="builds no AdamWBF16"):
        reject_unsupported_run(model, _Args(), bf16_optimizer=False)
    accumulating = types.SimpleNamespace(gradient_accumulation_steps=4)
    with pytest.raises(RuntimeError, match="accumulate in bf16"):
        reject_unsupported_run(model, accumulating, bf16_optimizer=True)


def test_mark_refuses_a_non_bf16_parameter():
    with pytest.raises(TypeError):
        mark_remainder_master(nn.Parameter(torch.zeros(2)))


@pytest.mark.parametrize("switch", [None, "0", "1"])
def test_switch_is_on_by_default_and_selects_the_loader_and_the_layer(monkeypatch, switch):
    if switch is None:
        monkeypatch.delenv(remainder_master.REMAINDER_MASTER_ENV, raising=False)
    else:
        monkeypatch.setenv(remainder_master.REMAINDER_MASTER_ENV, switch)
    on = switch != "0"
    assert remainder_master_enabled() is on
    config = types.SimpleNamespace(fp32_experts=True, experts_fsdp_managed=False)
    assert EPConfig.keeps_fp32_experts.fget(config) is (not on)
    assert EPConfig.remainder_master_experts.fget(config) is on
    off = types.SimpleNamespace(fp32_experts=False, experts_fsdp_managed=False)
    assert EPConfig.keeps_fp32_experts.fget(off) is False and EPConfig.remainder_master_experts.fget(off) is False
    managed = types.SimpleNamespace(fp32_experts=True, experts_fsdp_managed=True)
    assert (
        EPConfig.keeps_fp32_experts.fget(managed) is False and EPConfig.remainder_master_experts.fget(managed) is False
    )


def test_switch_off_params_step_as_before():
    """A parameter that is not marked takes the code path it took before: fp32 stays fp32 with moments like it."""
    p = nn.Parameter(torch.randn(100))
    optimizer = AdamWBF16([("w", p)], **ROW_HYPERPARAMETERS)
    p.grad = torch.randn(100)
    optimizer.step()
    assert set(optimizer.state[p]) == {"step", "exp_avg", "exp_avg_sq"}
    assert optimizer.state[p]["exp_avg"].dtype == torch.float32


def test_remainder_kernel_interpreted_against_the_fp32_kernel_over_100_steps():
    script = """
import os
os.environ["TRITON_INTERPRET"] = "1"

import torch
from halo.optimizers import adamw_bf16
from halo.optimizers.adamw_bf16 import AdamWBF16, _fused_update, _launch_fused, _launch_tables
from halo.optimizers.remainder_master import join_fp32, mark_remainder_master, split_fp32

def canonical_fp32(value):
    return join_fp32(*split_fp32(value))

gen = torch.Generator().manual_seed(11)
sizes = (1025, 3001, 2048)
group = AdamWBF16([("w", torch.nn.Parameter(torch.zeros(1)))], lr=5e-6, betas=(0.9, 0.999), eps=1e-8,
                  weight_decay=0.0).param_groups[0]
start = [(torch.randn(n, generator=gen) * 0.02).bfloat16() for n in sizes]
ref = [torch.nn.Parameter(w.float()) for w in start]          # the current fp32 kernel, canonicalized each step
ref_state = [{"step": 0, "exp_avg": torch.zeros(n), "exp_avg_sq": torch.zeros(n)} for n in sizes]
plain = [torch.nn.Parameter(w.float()) for w in start]        # the current fp32 kernel, left alone
plain_state = [{"step": 0, "exp_avg": torch.zeros(n), "exp_avg_sq": torch.zeros(n)} for n in sizes]
high = [torch.nn.Parameter(w.clone()) for w in start]
rem_state = [{"step": 0, "exp_avg": torch.zeros(n), "exp_avg_sq": torch.zeros(n), "remainder": torch.zeros(n, dtype=torch.int16)} for n in sizes]
for p in high:
    mark_remainder_master(p)
errors = []
ties = 0
for step in range(100):
    scale = torch.tensor(0.6 + 0.003 * step)
    skip = torch.tensor(step == 41)
    grads = [(torch.randn(n, generator=gen) * 1e-3).bfloat16() for n in sizes]
    runs = []
    for params, states, widen in ((ref, ref_state, True), (plain, plain_state, True), (high, rem_state, False)):
        updates = []
        for i, (p, state) in enumerate(zip(params, states)):
            state["step"] += 1
            p.grad = grads[i].float() if widen else grads[i]
            updates.append(_fused_update(p, f"w{i}", state, group))
        runs.append(updates)
    for updates in runs:
        # One launch per tensor: a launch takes one divisibility specialization, and these sizes differ in it.
        for update in updates:
            index, hparams, programs = _launch_tables([update])
            _launch_fused([update], index, hparams, programs, scale, skip, 1)
    for p in ref:
        p.data = canonical_fp32(p.data)
    for i in range(len(sizes)):
        rebuilt = join_fp32(high[i].data, rem_state[i]["remainder"])
        for name, got, want in (("p", rebuilt, ref[i].data), ("ea", rem_state[i]["exp_avg"], ref_state[i]["exp_avg"]),
                                ("easq", rem_state[i]["exp_avg_sq"], ref_state[i]["exp_avg_sq"])):
            if not torch.equal(got.view(torch.int32), want.view(torch.int32)):
                errors.append(f"{step=} {i=} {name}")
        if not torch.equal(high[i].data.view(torch.int16), ref[i].data.to(torch.bfloat16).view(torch.int16)):
            errors.append(f"{step=} {i=} bf16 half")
        ties += int((plain[i].data.view(torch.int32) != ref[i].data.view(torch.int32)).sum())
print("REMAINDER_KERNEL_ERRORS:" + "|".join(errors[:5]))
print("REMAINDER_KERNEL_PLAIN_FP32_DIFFERING_ELEMENTS_LAST_STEP:", ties)
"""
    assert probe_findings(script, "REMAINDER_KERNEL_ERRORS:") == []


@pytest.mark.parametrize("sizes", [(1,), (3, 17), (1023, 1025), (2047, 4097, 7)], ids=str)
def test_odd_shard_sizes_rebuild_the_fp32_master_bit_for_bit(sizes):
    """Shards that are not a multiple of the 1,024 element block, one element included: the bf16 weight and the int16
    remainder rebuild the fp32 master of the step an fp32 twin takes, over twenty steps."""
    for step, (master, optimizer, canonical, _) in enumerate(_step_pair(20, sizes, seed=9)):
        for p, twin in zip(master, canonical, strict=True):
            assert p.shape == twin.shape
            assert torch.equal(_bits(master_fp32(p, optimizer.state[p])), _bits(twin.data)), (step, p.numel())
            assert torch.equal(_bits(p.data), _bits(twin.data.to(torch.bfloat16))), (step, p.numel())


def test_remainder_kernel_interpreted_on_odd_shard_sizes_beside_guard_elements():
    """The remainder kernel's masked tails on sizes either side of the block, in one buffer per role with guard elements
    between the shards at every alignment: each shard's rebuilt master matches the fp32 kernel's, no guard moves."""
    script = """
import os
os.environ["TRITON_INTERPRET"] = "1"

from collections import defaultdict

import torch
from halo.optimizers.adamw_bf16 import AdamWBF16, _fused_update, _launch_fused, _launch_tables
from halo.optimizers.remainder_master import join_fp32, mark_remainder_master, split_fp32

SIZES = (1, 3, 7, 17, 1023, 1024, 1025, 2047, 4097)
GAP = 3
gen = torch.Generator().manual_seed(21)
group = AdamWBF16([("w", torch.nn.Parameter(torch.zeros(1)))], lr=5e-6, betas=(0.9, 0.999), eps=1e-8,
                  weight_decay=0.0).param_groups[0]


def laid_out(values, guard):
    buffer = torch.full((sum(len(v) + GAP for v in values) + GAP,), guard, dtype=values[0].dtype)
    shards, at = [], GAP
    for value in values:
        shards.append(buffer[at : at + len(value)])
        shards[-1].copy_(value)
        at += len(value) + GAP
    return buffer, shards


def guards_intact(buffer, shards, guard):
    mask = torch.ones_like(buffer, dtype=torch.bool)
    for shard in shards:
        at = (shard.data_ptr() - buffer.data_ptr()) // shard.element_size()
        mask[at : at + len(shard)] = False
    return bool((buffer[mask] == guard).all())


start = [(torch.randn(n, generator=gen) * 0.02).bfloat16() for n in SIZES]
roles = {
    "weight": laid_out(start, 7.0),
    "grad": laid_out([torch.zeros(n).bfloat16() for n in SIZES], 7.0),
    "exp_avg": laid_out([torch.zeros(n) for n in SIZES], 7.0),
    "exp_avg_sq": laid_out([torch.zeros(n) for n in SIZES], 7.0),
    "remainder": laid_out([torch.zeros(n, dtype=torch.int16) for n in SIZES], 7),
}
params = [torch.nn.Parameter(shard) for shard in roles["weight"][1]]
for param in params:
    mark_remainder_master(param)
states = [
    {"step": 0, "exp_avg": roles["exp_avg"][1][i], "exp_avg_sq": roles["exp_avg_sq"][1][i], "remainder": roles["remainder"][1][i]}
    for i in range(len(SIZES))
]
ref = [torch.nn.Parameter(w.float()) for w in start]
ref_state = [{"step": 0, "exp_avg": torch.zeros(n), "exp_avg_sq": torch.zeros(n)} for n in SIZES]
errors = []
launches = []
for step in range(1, 6):
    scale = torch.tensor(0.6 + 0.003 * step)
    grads = [(torch.randn(n, generator=gen) * 1e-3).bfloat16() for n in SIZES]
    for i, grad in enumerate(grads):
        roles["grad"][1][i].copy_(grad)
        params[i].grad = roles["grad"][1][i]
        ref[i].grad = grad.float()
        states[i]["step"] = ref_state[i]["step"] = step
    for updates, widen in (([_fused_update(r, f"w{i}", s, group) for i, (r, s) in enumerate(zip(ref, ref_state))], True),
                           ([_fused_update(p, f"w{i}", s, group) for i, (p, s) in enumerate(zip(params, states))], False)):
        pending = defaultdict(list)
        for update in updates:
            pending[update.group_key].append(update)
        for launch in pending.values():
            index, hparams, programs = _launch_tables(launch)
            table = 1
            while table < len(launch):
                table *= 2
            _launch_fused(launch, index, hparams, programs, scale, None, table)
            if not widen:
                launches.append(len(launch))
    for r in ref:
        r.data = join_fp32(*split_fp32(r.data))
    for i in range(len(SIZES)):
        rebuilt = join_fp32(params[i].data, states[i]["remainder"])
        for name, got, want in (("p", rebuilt, ref[i].data), ("exp_avg", states[i]["exp_avg"], ref_state[i]["exp_avg"]),
                                ("exp_avg_sq", states[i]["exp_avg_sq"], ref_state[i]["exp_avg_sq"])):
            if not torch.equal(got.view(torch.int32), want.view(torch.int32)):
                errors.append(f"{step=} n={SIZES[i]} {name}")
    for name, (buffer, shards) in roles.items():
        if not guards_intact(buffer, shards, 7.0 if name != "remainder" else 7):
            errors.append(f"{step=} a guard element of {name} moved")
if max(launches) < 2:
    errors.append("no launch held more than one tensor")
print("ODD_REMAINDER_ERRORS:" + "|".join(errors[:8]))
"""
    assert probe_findings(script, "ODD_REMAINDER_ERRORS:") == []


@pytest.mark.parametrize(("arch", "width", "aligned"), [(90, 1, False), (103, 256, True)])
def test_remainder_kernel_compiles_offline(arch, width, aligned):
    flags = dict.fromkeys(adamw_bf16._REMAINDER_DIVISIBILITY_FLAGS, aligned)
    constants = {
        **flags,
        "HAS_GRAD_SCALE": True,
        "HAS_SKIP": True,
        "TABLE_SIZE": width,
        "BLOCKS_PER_PROGRAM": adamw_bf16._BLOCKS_PER_PROGRAM,
        "BLOCK_SIZE": SR_BLOCK_SIZE,
    }
    signature = {
        "p_base": "*bf16",
        "grad_base": "*bf16",
        "ea_base": "*fp32",
        "easq_base": "*fp32",
        "rem_base": "*i16",
        "hparam_table": "*fp32",
        "grad_scale_ptr": "*fp32",
        "index_table": "*i64",
        "num_tensors": "i32",
        "skip_ptr": "*i1",
        **dict.fromkeys(constants, "constexpr"),
    }
    asm = _compiled_asm(
        adamw_bf16._adam_fp32_remainder_kernel,
        GPUTarget("cuda", arch, 32),
        signature,
        constants,
        (),
        enable_fp_fusion=False,
        maxnreg=adamw_bf16._ADAM_MAX_REGISTERS,
    )
    ptx = asm["ptx"]
    assert "sqrt.rn.f32" in ptx and "div.rn.f32" in ptx


def test_launch_tables_carry_the_fifth_role():
    p = nn.Parameter(torch.zeros(2049).bfloat16())
    mark_remainder_master(p)
    state = {
        "step": 1,
        "exp_avg": torch.zeros(2049),
        "exp_avg_sq": torch.zeros(2049),
        REMAINDER_KEY: torch.zeros(2049, dtype=torch.int16),
    }
    p.grad = torch.zeros(2049).bfloat16()
    optimizer = AdamWBF16([("w", p)], **ROW_HYPERPARAMETERS)
    update = adamw_bf16._fused_update(p, "w", state, optimizer.param_groups[0], adamw_bf16._remainder_shards(p, state))
    assert len(update.tensors) == 5
    index, _, programs = adamw_bf16._launch_tables([update])
    assert index.shape[0] == adamw_bf16._ROW_REM.value + 1 and programs == 1
    assert set(adamw_bf16._specialization([update.divisible])) == set(adamw_bf16._REMAINDER_DIVISIBILITY_FLAGS)


def test_cuda_step_launches_the_remainder_kernel_with_five_tensors(monkeypatch):
    launches = []

    class Kernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                launches.append((grid, args, kwargs))

            return launch

    monkeypatch.setattr(adamw_bf16, "_adam_fp32_remainder_kernel", Kernel())
    monkeypatch.setattr(adamw_bf16, "_tensors_per_launch", lambda _: 256)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    expert = _CudaParameter(torch.zeros(2048).bfloat16())
    mark_remainder_master(expert)
    plain = _CudaParameter(torch.zeros(2048))  # an fp32 master beside it takes its own kernel
    monkeypatch.setattr(adamw_bf16, "_adam_fp32_kernel", Kernel())
    optimizer = AdamWBF16([("expert", expert), ("plain", plain)], **ROW_HYPERPARAMETERS)
    expert.grad, plain.grad = torch.zeros(2048).bfloat16(), torch.zeros(2048)
    # The first fp32 launch is checked on copies (mistral-robust); that check is not under test here.
    optimizer._fp32_verified = True
    optimizer.step()

    assert len(launches) == 2
    remainder_launch = next(args for _, args, _ in launches if len(args) == 10)
    assert [t.dtype for t in remainder_launch[:5]] == [
        torch.bfloat16,
        torch.bfloat16,
        torch.float32,
        torch.float32,
        torch.int16,
    ]
    ((_, _, options),) = [launch for launch in launches if len(launch[1]) == 10]
    assert options["enable_fp_fusion"] is False and "REM_ALIGNED" in options and options["HAS_GRAD_SCALE"] is False


def test_unmarked_optimizer_state_keeps_its_old_dtype_for_fp32_and_bf16_params():
    bf16 = nn.Parameter(torch.zeros(8).bfloat16())
    optimizer = AdamWBF16([("w", bf16)], **ROW_HYPERPARAMETERS)
    bf16.grad = torch.zeros(8).bfloat16()
    optimizer.step()
    assert optimizer.state[bf16]["exp_avg"].dtype == torch.bfloat16 and REMAINDER_KEY not in optimizer.state[bf16]


def test_the_optimizer_build_marks_the_experts_of_remainder_layers_and_refuses_a_wrong_dtype(monkeypatch):
    def fake_layer(weight_dtype, remainder=True):
        weight = nn.Parameter(torch.zeros(4, dtype=weight_dtype))
        frozen = nn.Parameter(torch.zeros(4, dtype=weight_dtype), requires_grad=False)
        return (
            types.SimpleNamespace(
                ep_config=types.SimpleNamespace(remainder_master_experts=remainder),
                _base_expert_named_params=lambda: [("gate_up_proj", weight), ("down_proj", frozen)],
            ),
            weight,
            frozen,
        )

    layer, weight, frozen = fake_layer(torch.bfloat16)
    monkeypatch.setattr(optimizer_selection, "named_ep_layers", lambda model: [("model.layers.0.mlp", layer)])
    assert mark_ep_expert_masters(nn.Module()) == 4
    assert is_remainder_master(weight) and not is_remainder_master(frozen)

    off, off_weight, _ = fake_layer(torch.bfloat16, remainder=False)
    monkeypatch.setattr(optimizer_selection, "named_ep_layers", lambda model: [("model.layers.0.mlp", off)])
    assert mark_ep_expert_masters(nn.Module()) == 0 and not is_remainder_master(off_weight)

    wrong, _, _ = fake_layer(torch.float32)
    monkeypatch.setattr(optimizer_selection, "named_ep_layers", lambda model: [("model.layers.0.mlp", wrong)])
    with pytest.raises(RuntimeError, match="not the bf16"):
        mark_ep_expert_masters(nn.Module())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
