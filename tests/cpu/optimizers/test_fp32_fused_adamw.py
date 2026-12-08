"""The fp32 update arithmetic and launch selection."""

import logging
import re

import pytest
import torch
from torch import Tensor, nn
from triton.backends.compiler import GPUTarget

from halo.optimizers import adamw_bf16
from halo.optimizers.adamw_bf16 import AdamWBF16, _fused_update
from halo.optimizers.stochastic_rounding import SR_BLOCK_SIZE
from tests.common.repo import probe_findings
from tests.cpu.optimizers.test_adamw_bf16_fused_launch import _compiled_asm, _CudaParameter


def _fma(a: Tensor, b: Tensor, c: Tensor) -> Tensor:
    return (a.double() * b.double() + c.double()).float()


def _fp32_reference(p, grad, ea, easq, hparams, scale):
    beta1, beta2, lr, inv_bc2, eps, wd, alpha1, alpha2 = torch.tensor(hparams, dtype=torch.float32)
    grad = grad if scale is None else grad * scale
    ea = _fma(alpha1, grad, beta1 * ea)
    easq = _fma(grad, grad, beta2 * easq) if alpha2 == 1 else _fma(alpha2, grad * grad, beta2 * easq)
    denom = easq.sqrt() * inv_bc2 + eps
    return _fma(-lr, ea / denom, p * wd), ea, easq


def _record_fp32_launches(monkeypatch) -> list:
    launches = []

    class Kernel:
        def __getitem__(self, grid):
            def launch(_, __, ___, ____, index, *args, **kwargs):
                launches.append((grid, index.tolist()[adamw_bf16._ROW_NUMEL.value], kwargs))

            return launch

    monkeypatch.setattr(adamw_bf16, "_adam_fp32_kernel", Kernel())
    monkeypatch.setattr(adamw_bf16, "_tensors_per_launch", lambda _: 256)
    monkeypatch.setattr(Tensor, "pin_memory", lambda self: self)
    # The mocked launch writes nothing, which the first-launch check would reject; it has tests of its own below.
    monkeypatch.setattr(adamw_bf16, "_verify_fused_fp32", lambda *args: None)
    return launches


@pytest.mark.parametrize("weight_decay", [0.0, 0.125])
@pytest.mark.parametrize("scale", [None, torch.tensor(0.5)])
@pytest.mark.parametrize("exact", [True, False], ids=["exact", "general"])
def test_fp32_reference_against_eager(weight_decay, scale, exact):
    rng = torch.Generator().manual_seed(7)
    params = [nn.Parameter(torch.randn(n, generator=rng).round()) for n in (0, 1024, 1025, 2049)]
    optimizer = AdamWBF16(
        [(f"w{i}", p) for i, p in enumerate(params)],
        lr=0.125 if exact else 1e-3,
        betas=(0.0, 0.0) if exact else (0.9, 0.999),
        eps=0.0 if exact else 1e-8,
        weight_decay=weight_decay,
    )

    double_params = [nn.Parameter(p.detach().double()) for p in params]
    double_opt = torch.optim.AdamW(
        double_params,
        lr=optimizer.param_groups[0]["lr"],
        betas=optimizer.param_groups[0]["betas"],
        eps=optimizer.param_groups[0]["eps"],
        weight_decay=weight_decay,
        foreach=False,
    )
    for _ in range(6):
        refs = []
        for i, p in enumerate(params):
            state = optimizer.state[p]
            grad = torch.randn(p.shape, generator=rng)
            p.grad = torch.where(grad < 0, -0.5, 2.0) if exact else grad
            ea, easq = (state.get(key, torch.zeros_like(p)) for key in ("exp_avg", "exp_avg_sq"))
            next_state = {"step": state.get("step", 0) + 1, "exp_avg": ea, "exp_avg_sq": easq}
            hparams = _fused_update(p, f"w{i}", next_state, optimizer.param_groups[0]).hparams
            refs.append(_fp32_reference(p.detach(), p.grad, ea, easq, hparams, scale))
        if scale is not None:
            optimizer.defer_grad_scale(scale)
        for p, double_p in zip(params, double_params, strict=True):
            assert p.grad is not None
            double_p.grad = (p.grad if scale is None else p.grad * scale).double()
        double_opt.step()
        optimizer.step()

        for p, double_p, expected in zip(params, double_params, refs, strict=True):
            state = optimizer.state[p]
            actual = p, state["exp_avg"], state["exp_avg_sq"]
            for observed, reference in zip(actual, expected, strict=True):
                if exact:
                    assert torch.equal(observed, reference)
                else:
                    # CUDA ATen contracts operations that CPU ATen can round separately.
                    torch.testing.assert_close(observed, reference, rtol=3e-7, atol=2e-8)
            double_state = double_opt.state[double_p]
            double_actual = double_p, double_state["exp_avg"], double_state["exp_avg_sq"]
            for observed, reference in zip(actual, double_actual, strict=True):
                torch.testing.assert_close(observed.detach().double(), reference, rtol=8e-7, atol=3e-7)


@pytest.mark.parametrize("guarded", [False, True])
def test_fp32_launches_only_matching_contiguous_shards(monkeypatch, guarded):
    launches = _record_fp32_launches(monkeypatch)
    packed = [_CudaParameter(torch.ones(n)) for n in (1025, 2049, 0)]
    strided = _CudaParameter(torch.ones(3, 5).t())
    mixed = _CudaParameter(torch.ones(1027))
    params = [*packed, strided, mixed]
    optimizer = AdamWBF16([(f"w{i}", p) for i, p in enumerate(params)])
    optimizer.state[mixed].update(
        step=0, exp_avg=torch.zeros_like(mixed, dtype=torch.float64), exp_avg_sq=torch.zeros_like(mixed)
    )
    for p in params:
        p.grad = torch.ones_like(p)
    versions = [p._version for p in packed]
    if guarded:
        optimizer.skip_next_step_if(torch.tensor(False))
    optimizer.step()
    if guarded:
        optimizer.settle_step(skipped=False)

    ((grid, sizes, options),) = launches
    assert grid == (2,)
    assert sizes == [1025, 2049]
    assert options["HAS_SKIP"] is guarded
    assert options["enable_fp_fusion"] is False
    assert [p._version for p in packed] == [v + 1 for v in versions]
    assert all(torch.all(p < 1) for p in (strided, mixed))


@pytest.mark.parametrize("grad_type", ["*fp32", "*bf16"])
@pytest.mark.parametrize(("arch", "width", "aligned"), [(90, 1, False), (103, 256, True)])
def test_fp32_kernel_compiles_offline(arch, width, aligned, grad_type):
    flags = dict.fromkeys(adamw_bf16._DIVISIBILITY_FLAGS, aligned)
    constants = {
        **flags,
        "HAS_GRAD_SCALE": True,
        "HAS_SKIP": True,
        "TABLE_SIZE": width,
        "BLOCKS_PER_PROGRAM": adamw_bf16._BLOCKS_PER_PROGRAM,
        "BLOCK_SIZE": SR_BLOCK_SIZE,
    }
    signature = {
        **dict.fromkeys(("p_base", "ea_base", "easq_base", "hparam_table", "grad_scale_ptr"), "*fp32"),
        "grad_base": grad_type,
        "index_table": "*i64",
        "num_tensors": "i32",
        "skip_ptr": "*i1",
        **dict.fromkeys(constants, "constexpr"),
    }
    asm = _compiled_asm(
        adamw_bf16._adam_fp32_kernel,
        GPUTarget("cuda", arch, 32),
        signature,
        constants,
        (),
        enable_fp_fusion=False,
        maxnreg=adamw_bf16._ADAM_MAX_REGISTERS,
    )
    assert "sqrt.rn.f32" in asm["ptx"]
    assert "div.rn.f32" in asm["ptx"]
    # An unqualified mul or add is one ptxas may contract into an fma the eager CUDA update does not take.
    arithmetic = re.findall(r"^\s*(?:mul|add|sub)\.(?:[a-z]+\.)*f32\b", asm["ptx"], re.M)
    assert arithmetic and all(".rn." in op for op in arithmetic), arithmetic


@pytest.mark.parametrize("switch", ["0", "1"])
def test_switch_selects_the_fp32_step(monkeypatch, switch):
    monkeypatch.setenv("HALO_FUSED_FP32_ADAMW", switch)
    launches = _record_fp32_launches(monkeypatch)
    p = _CudaParameter(torch.ones(1025))
    p.grad = torch.ones_like(p)
    AdamWBF16([("w", p)], lr=0.125).step()

    assert [sizes for _, sizes, _ in launches] == ([[1025]] if switch == "1" else [])
    # The mocked launch writes nothing, so only the eager update moves the weight.
    assert bool(torch.all(p < 1)) == (switch == "0")


def test_fp32_kernel_interpreted_with_device_skip():
    script = """
import os
os.environ["TRITON_INTERPRET"] = "1"

import torch
from halo.optimizers.adamw_bf16 import AdamWBF16, _fused_update, _launch_fused, _launch_tables

p = torch.nn.Parameter(torch.ones(1025))
p.grad = torch.full_like(p, 2.0)
eager = AdamWBF16([("w", p)], lr=0.125, betas=(0.0, 0.0), eps=0.0, weight_decay=0.0)
p2 = torch.nn.Parameter(p.detach().clone())
p2.grad = p.grad.clone()
state = {"step": 1, "exp_avg": torch.zeros_like(p2), "exp_avg_sq": torch.zeros_like(p2)}
updates = [_fused_update(p2, "w", state, eager.param_groups[0])]
index, hparams, programs = _launch_tables(updates)
scale = torch.tensor(0.5)
eager.defer_grad_scale(scale)
eager.step()
errors = []
for skipped in (True, False):
    _launch_fused(updates, index, hparams, programs, scale, torch.tensor(skipped), 1)
    expected = (
        (torch.ones_like(p), torch.zeros_like(p), torch.zeros_like(p))
        if skipped else (p, eager.state[p]["exp_avg"], eager.state[p]["exp_avg_sq"])
    )
    for name, actual, reference in zip(("param", "exp_avg", "exp_avg_sq"), (p2, state["exp_avg"], state["exp_avg_sq"]), expected):
        if not torch.equal(actual, reference):
            errors.append(f"{skipped=} {name=}")
print("FP32_ADAMW_ERRORS:" + "|".join(errors))
"""
    assert probe_findings(script, "FP32_ADAMW_ERRORS:") == []


def test_fp32_kernel_interpreted_on_shards_that_are_not_a_multiple_of_the_block():
    """Shard sizes either side of the 1,024 element block and of a program's 16 blocks, laid out in one buffer with
    guard elements between them at offsets of every alignment: the launch groups them as the step does, each element
    matches the eager update bit for bit, a launch skipped by the device flag changes nothing, and no guard moves."""
    script = """
import os
os.environ["TRITON_INTERPRET"] = "1"

from collections import defaultdict

import torch
from halo.optimizers.adamw_bf16 import AdamWBF16, _fused_update, _launch_fused, _launch_tables

SIZES = (1, 2, 3, 7, 15, 16, 17, 1023, 1024, 1025, 2047, 2049, 16383, 16384, 16385)
GUARD, GAP = 7.0, 3
gen = torch.Generator().manual_seed(5)
# Values the interpreter's arithmetic keeps exact: integer weights, gradients of -0.5 or 2.0, lr 0.125, no moments' decay.
hyper = dict(lr=0.125, betas=(0.0, 0.0), eps=0.0, weight_decay=0.0)
start = [torch.randn(n, generator=gen).round() for n in SIZES]


def laid_out(values):
    buffer = torch.full((sum(len(v) + GAP for v in values) + GAP,), GUARD)
    shards, at = [], GAP
    for value in values:
        shards.append(buffer[at : at + len(value)])
        shards[-1].copy_(value)
        at += len(value) + GAP
    return buffer, shards


(p_buffer, p_shards), (ea_buffer, ea_shards), (easq_buffer, easq_shards) = (
    laid_out(start), laid_out([torch.zeros(n) for n in SIZES]), laid_out([torch.zeros(n) for n in SIZES])
)
(g_buffer, g_shards) = laid_out(start)
params = [torch.nn.Parameter(shard) for shard in p_shards]
for param, shard in zip(params, g_shards):
    param.grad = shard
eager_params = [torch.nn.Parameter(w.clone()) for w in start]
eager = AdamWBF16([(f"w{i}", p) for i, p in enumerate(eager_params)], **hyper)
group = AdamWBF16([("w", torch.nn.Parameter(torch.zeros(1)))], **hyper).param_groups[0]
states = [{"step": 0, "exp_avg": ea, "exp_avg_sq": easq} for ea, easq in zip(ea_shards, easq_shards)]
errors = []
launch_sizes = []


def launch_all(step, scale, skipped):
    pending = defaultdict(list)
    for i, (param, state) in enumerate(zip(params, states)):
        state["step"] = step
        update = _fused_update(param, f"w{i}", state, group)
        pending[update.group_key].append(update)
    for launch in pending.values():
        index, hparams, programs = _launch_tables(launch)
        table = 1
        while table < len(launch):
            table *= 2
        _launch_fused(launch, index, hparams, programs, scale, torch.tensor(skipped), table)
        launch_sizes.append([update.tensors[0].numel() for update in launch])


def guards_intact(buffer, shards):
    mask = torch.ones_like(buffer, dtype=torch.bool)
    for shard in shards:
        start = (shard.data_ptr() - buffer.data_ptr()) // 4
        mask[start : start + len(shard)] = False
    return bool((buffer[mask] == GUARD).all())


for step in range(1, 4):
    grads = [torch.where(torch.randn(n, generator=gen) < 0, -0.5, 2.0) for n in SIZES]
    scale = torch.tensor(0.5 if step % 2 else 0.25)
    for eager_param, grad_shard, grad in zip(eager_params, g_shards, grads):
        eager_param.grad = grad.clone()
        grad_shard.copy_(grad)
    eager.defer_grad_scale(scale)
    eager.step()
    if step == 1:
        before = [t.clone() for shards in (p_shards, ea_shards, easq_shards) for t in shards]
        launch_all(step, scale, skipped=True)
        after = [t for shards in (p_shards, ea_shards, easq_shards) for t in shards]
        errors += [f"skipped launch moved shard {i}" for i, (a, b) in enumerate(zip(before, after)) if not torch.equal(a, b)]
    launch_all(step, scale, skipped=False)
    for i, (eager_param, param, state) in enumerate(zip(eager_params, params, states)):
        for name, got, want in (
            ("p", param.detach(), eager_param.detach()),
            ("exp_avg", state["exp_avg"], eager.state[eager_param]["exp_avg"]),
            ("exp_avg_sq", state["exp_avg_sq"], eager.state[eager_param]["exp_avg_sq"]),
        ):
            if not torch.equal(got, want):
                errors.append(f"{step=} n={SIZES[i]} {name}")
    for name, buffer, shards in (("p", p_buffer, p_shards), ("exp_avg", ea_buffer, ea_shards), ("exp_avg_sq", easq_buffer, easq_shards)):
        if not guards_intact(buffer, shards):
            errors.append(f"{step=} a guard element of {name} moved")
if not any(len(sizes) > 1 for sizes in launch_sizes):
    errors.append("no launch held more than one tensor")
print("ODD_FP32_ERRORS:" + "|".join(errors[:8]))
"""
    assert probe_findings(script, "ODD_FP32_ERRORS:") == []


@pytest.fixture
def fp32_log(caplog, monkeypatch):
    adamw_bf16._fp32_eager_logged.clear()
    caplog.set_level(logging.WARNING, logger=adamw_bf16.logger.name)
    monkeypatch.setattr(adamw_bf16, "_tensors_per_launch", lambda _: 256)
    monkeypatch.setattr(Tensor, "pin_memory", lambda self: self)
    yield caplog
    adamw_bf16._fp32_eager_logged.clear()


def _mock_kernel(monkeypatch, launch):
    """An ``_adam_fp32_kernel`` whose launch is ``launch(p, grad, ea, easq, index, hparams, n, **kwargs)``."""
    calls = []

    class Kernel:
        def __getitem__(self, grid):
            def run(*args, **kwargs):
                calls.append(args[4].tolist()[adamw_bf16._ROW_NUMEL.value])
                launch(*args, **kwargs)

            return run

    monkeypatch.setattr(adamw_bf16, "_adam_fp32_kernel", Kernel())
    return calls


def _eager_weights(n, steps=1):
    p = nn.Parameter(torch.ones(n))
    for _ in range(steps):
        p.grad = torch.ones_like(p)
        AdamWBF16([("w", p)], lr=0.125).step()
    return p


def _step_once(n=1025, *, steps=1):
    p = _CudaParameter(torch.ones(n))
    optimizer = AdamWBF16([("w", p)], lr=0.125)
    for _ in range(steps):
        p.grad = torch.ones_like(p)
        optimizer.step()
    return p, optimizer


def test_a_kernel_that_raises_falls_back_to_the_eager_update_loudly(monkeypatch, fp32_log):
    def refuse(*args, **kwargs):
        raise RuntimeError("ptxas fatal: Value 'sm_103' is not defined")

    expected = _eager_weights(1025, steps=2)
    fp32_log.clear()
    calls = _mock_kernel(monkeypatch, refuse)
    p, optimizer = _step_once(steps=2)

    assert torch.equal(p.detach(), expected.detach())
    assert calls == [[1025]]  # the first-launch check raised; nothing launched again
    assert not optimizer._fused_fp32
    (line,) = [r.getMessage() for r in fp32_log.records]
    assert "fused fp32 step failed (RuntimeError: ptxas fatal" in line and "runs eagerly" in line


def test_a_launch_that_raises_after_a_good_check_falls_back_for_that_launch(monkeypatch, fp32_log):
    good = []

    def launch(p, grad, ea, easq, index, hparams, n, *args, **kwargs):
        if good:
            raise RuntimeError("too many resources requested for launch")
        good.append(True)
        count = index.tolist()[adamw_bf16._ROW_NUMEL.value][0]
        expected = _fp32_reference(
            p[:count], grad[:count], ea[:count], easq[:count], tuple(hparams[:, 0].tolist()), None
        )
        for tensor, value in zip((p, ea, easq), expected, strict=True):
            tensor[:count].copy_(value)

    expected = _eager_weights(1025)
    fp32_log.clear()
    calls = _mock_kernel(monkeypatch, launch)
    p, optimizer = _step_once()

    assert calls == [[1025], [1025]]
    assert torch.equal(p.detach(), expected.detach())
    assert not optimizer._fused_fp32
    assert "too many resources" in fp32_log.text


def test_the_first_launch_check_passes_a_correct_kernel(monkeypatch, fp32_log):
    def launch(p, grad, ea, easq, index, hparams, n, *args, **kwargs):
        count = index.tolist()[adamw_bf16._ROW_NUMEL.value][0]
        expected = _fp32_reference(
            p[:count], grad[:count], ea[:count], easq[:count], tuple(hparams[:, 0].tolist()), None
        )
        for tensor, value in zip((p, ea, easq), expected, strict=True):
            tensor[:count].copy_(value)

    expected = _eager_weights(1025, steps=2)
    fp32_log.clear()
    calls = _mock_kernel(monkeypatch, launch)
    p, optimizer = _step_once(steps=2)

    assert len(calls) == 3  # the check on a copy, then one launch a step
    assert optimizer._fused_fp32 and optimizer._fp32_verified
    assert not fp32_log.records
    torch.testing.assert_close(p.detach(), expected.detach(), rtol=3e-7, atol=2e-8)


@pytest.mark.parametrize("fault", ["writes nothing", "writes nan", "wrong exp_avg_sq"])
def test_the_first_launch_check_rejects_a_wrong_kernel(monkeypatch, fp32_log, fault):
    def launch(p, grad, ea, easq, index, hparams, n, *args, **kwargs):
        count = index.tolist()[adamw_bf16._ROW_NUMEL.value][0]
        expected = _fp32_reference(
            p[:count], grad[:count], ea[:count], easq[:count], tuple(hparams[:, 0].tolist()), None
        )
        if fault == "writes nan":
            p[:count].fill_(float("nan"))
        elif fault == "wrong exp_avg_sq":
            p[:count].copy_(expected[0])
            ea[:count].copy_(expected[1])
            easq[:count].copy_(expected[2] * 1.5)

    expected = _eager_weights(1025)
    fp32_log.clear()
    calls = _mock_kernel(monkeypatch, launch)
    p, optimizer = _step_once()

    assert calls == [[1025]]  # the copy only: the real launch never ran
    assert torch.equal(p.detach(), expected.detach())
    assert not optimizer._fused_fp32
    assert "differs from the eager update on" in fp32_log.text


def test_the_eager_update_is_logged_once_with_the_parameters_and_why(monkeypatch, fp32_log):
    _record_fp32_launches(monkeypatch)
    fused = _CudaParameter(torch.ones(1025))
    bf16_grad = _CudaParameter(torch.ones(1027))
    strided = _CudaParameter(torch.ones(3, 5).t())
    on_cpu = nn.Parameter(torch.ones(7))
    params = [fused, bf16_grad, strided, on_cpu]
    optimizer = AdamWBF16(
        [(name, p) for name, p in zip(("fused", "bf16_grad", "strided", "on_cpu"), params, strict=False)]
    )
    bf16_grad.grad_dtype = torch.bfloat16
    bf16_grad.grad = torch.ones(1027, dtype=torch.bfloat16)
    for p in (fused, strided, on_cpu):
        p.grad = torch.ones_like(p)
    optimizer.step()
    optimizer.step()

    (line,) = [r.getMessage() for r in fp32_log.records]
    assert "3 fp32 params" in line and "1 (0.0M) the fused step" in line
    assert "bf16_grad" in line and "strided" in line and "on_cpu" in line
    assert "contiguous=False" in line and "torch.bfloat16" in line
    assert "the parameter is not on CUDA" in line


def test_the_switch_off_is_logged_once(monkeypatch, fp32_log):
    monkeypatch.setenv("HALO_FUSED_FP32_ADAMW", "0")
    _record_fp32_launches(monkeypatch)
    _step_once(steps=3)
    (line,) = [r.getMessage() for r in fp32_log.records]
    assert "HALO_FUSED_FP32_ADAMW=0" in line and "1 fp32 params" in line


def test_more_tensors_than_a_table_holds_flush_in_launches_of_the_table_width(monkeypatch):
    """600 tensors of one key on a capability with the multi-tensor launch go out as 256, 256 and 88."""
    sizes = []

    class Kernel:
        def __getitem__(self, grid):
            def launch(_, __, ___, ____, index, *args, **kwargs):
                sizes.append(len(index.tolist()[adamw_bf16._ROW_NUMEL.value]))

            return launch

    monkeypatch.setattr(adamw_bf16, "_adam_fp32_kernel", Kernel())
    monkeypatch.setattr(adamw_bf16, "_verify_fused_fp32", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 3))
    monkeypatch.setattr(Tensor, "pin_memory", lambda self: self)
    adamw_bf16._tensors_per_launch.cache_clear()
    try:
        params = [_CudaParameter(torch.ones(1025)) for _ in range(600)]
        for p in params:
            p.grad = torch.ones_like(p)
        AdamWBF16([(f"w{i}", p) for i, p in enumerate(params)]).step()
    finally:
        adamw_bf16._tensors_per_launch.cache_clear()

    assert sizes == [256, 256, 88]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
