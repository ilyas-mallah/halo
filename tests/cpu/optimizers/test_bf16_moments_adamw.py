"""``HALO_BF16_MOMENTS``: both AdamW moments of an fp32 shard stored in bf16, stochastically rounded. The switch, the
update against fp32 moments over a run's 100 steps at the entry row's hyperparameters, why the rounding is stochastic,
the skip and grad-scale paths, the state dict round trip, the launch selection and the fused kernel."""

import logging
import re

import pytest
import torch
from torch import nn
from triton.backends.compiler import GPUTarget

from halo.optimizers import adamw_bf16
from halo.optimizers.adamw_bf16 import _SR_KEY, AdamWBF16, _eager_bf16_moments_step, _step_hparams
from halo.optimizers.stochastic_rounding import SR_BLOCK_SIZE, sr_seed_pair, stochastic_round_to_bf16
from tests.common.repo import probe_findings
from tests.cpu.optimizers.test_adamw_bf16_fused_launch import _compiled_asm, _CudaParameter
from tests.cpu.optimizers.test_fp32_fused_adamw import _fp32_reference

# The entry row's optimizer: learning_rate 5e-6, constant schedule, weight_decay 0, AdamW's default betas and epsilon
# (scripts/benchmarks/reference/configs/mistral-small-4-offline-grpo-ep8.yaml), 100 steps.
ROW = {"lr": 5e-6, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.0}
STEPS = 100
# Bounds on the bf16-moment run against the fp32-moment run on the shard below: measured 0.0037 (steady) and 0.0042
# (decaying gradient) travel error, norm ratios 1.00006 and 1.00008, mean per-step ratio deviation 1e-4 and 1.3e-4
# (~/work/mem-scratch/sim.py), set at 2.4x, 12x and 4x those.
TRAVEL_ERROR = 0.01  # the weights' distance travelled, relative norm of the difference of the two runs' travel
TRAVEL_RATIO = 0.001  # |norm ratio of the two runs' travel - 1|
STEP_RATIO = 5e-4  # mean over steps of |norm ratio of the two runs' update - 1|


def _gradients(n: int, steps: int, *, seed: int = 1, decay: float = 1.0) -> list[torch.Tensor]:
    """A stream with a persistent direction, per-element scales over decades, and an amplitude ``decay ** t``."""
    generator = torch.Generator().manual_seed(seed)
    direction = torch.randn(n, generator=generator)
    scale = torch.exp(torch.randn(n, generator=generator)) * 1e-3
    return [decay**t * scale * (0.5 * direction + torch.randn(n, generator=generator)) for t in range(steps)]


def _run(monkeypatch, bf16: bool, gradients, init):
    monkeypatch.delenv("HALO_BF16_MOMENTS", raising=False)
    if bf16:
        monkeypatch.setenv("HALO_BF16_MOMENTS", "1")
    p = nn.Parameter(init.clone())
    optimizer = AdamWBF16([("w", p)], **ROW)
    updates = []
    for gradient in gradients:
        before = p.detach().clone()
        p.grad = gradient.clone()
        optimizer.step()
        updates.append(p.detach() - before)
    return p.detach(), optimizer.state[p], updates


def test_the_switch_is_off_unless_told_otherwise(monkeypatch, caplog):
    monkeypatch.delenv("HALO_BF16_MOMENTS", raising=False)
    params = [("w", nn.Parameter(torch.ones(4))), ("b", nn.Parameter(torch.ones(4, dtype=torch.bfloat16)))]
    with caplog.at_level(logging.WARNING):
        off = AdamWBF16(params)
    assert not off._bf16_moments and "HALO_BF16_MOMENTS" not in caplog.text
    caplog.clear()
    monkeypatch.setenv("HALO_BF16_MOMENTS", "1")
    with caplog.at_level(logging.WARNING):
        on = AdamWBF16(params)
    assert on._bf16_moments
    assert "HALO_BF16_MOMENTS=1" in caplog.text


def test_fp32_state_is_bf16_and_other_dtypes_are_untouched(monkeypatch):
    monkeypatch.setenv("HALO_BF16_MOMENTS", "1")
    wide, narrow = nn.Parameter(torch.ones(33)), nn.Parameter(torch.ones(33, dtype=torch.bfloat16))
    optimizer = AdamWBF16([("wide", wide), ("narrow", narrow)])
    wide.grad, narrow.grad = torch.ones_like(wide), torch.ones_like(narrow)
    optimizer.step()
    assert [optimizer.state[wide][key].dtype for key in ("exp_avg", "exp_avg_sq")] == [torch.bfloat16] * 2
    assert [optimizer.state[narrow][key].dtype for key in ("exp_avg", "exp_avg_sq")] == [torch.bfloat16] * 2
    assert wide.dtype == torch.float32

    monkeypatch.delenv("HALO_BF16_MOMENTS")
    plain = nn.Parameter(torch.ones(33))
    plain_optimizer = AdamWBF16([("plain", plain)])
    plain.grad = torch.ones_like(plain)
    plain_optimizer.step()
    assert plain_optimizer.state[plain]["exp_avg"].dtype == torch.float32


@pytest.mark.parametrize("decay", [1.0, 0.97], ids=["steady", "decaying"])
def test_hundred_steps_track_the_fp32_moments(monkeypatch, decay):
    n = 1 << 14
    gradients = _gradients(n, STEPS, decay=decay)
    init = torch.randn(n, generator=torch.Generator().manual_seed(5)) * 0.02
    wide, wide_state, wide_updates = _run(monkeypatch, False, gradients, init)
    narrow, narrow_state, narrow_updates = _run(monkeypatch, True, gradients, init)

    wide_travel, narrow_travel = wide - init, narrow - init
    assert float((narrow_travel - wide_travel).norm() / wide_travel.norm()) < TRAVEL_ERROR
    assert float(narrow_travel.norm() / wide_travel.norm()) == pytest.approx(1.0, abs=TRAVEL_RATIO)
    per_step = [float(a.norm() / b.norm()) for a, b in zip(narrow_updates[1:], wide_updates[1:], strict=True)]
    assert sum(abs(r - 1.0) for r in per_step) / len(per_step) < STEP_RATIO
    # The stored moments are the fp32 chain's own to one bf16 step each, and the second moment keeps its total:
    # rounded to nearest it would not (test_nearest_rounding_freezes_a_second_moment_that_decays).
    easq = narrow_state["exp_avg_sq"].float()
    assert float(easq.sum() / wide_state["exp_avg_sq"].sum()) == pytest.approx(1.0, abs=0.002)
    assert bool(torch.all(easq >= 0))
    # The updates themselves drift apart only by the rounding of what the state keeps.
    assert not torch.equal(narrow, wide)


def test_the_first_step_reads_no_stored_moment_so_both_runs_agree(monkeypatch):
    n = 1 << 10
    gradients = _gradients(n, 1)
    init = torch.randn(n) * 0.02
    wide, _, _ = _run(monkeypatch, False, gradients, init)
    narrow, _, _ = _run(monkeypatch, True, gradients, init)
    torch.testing.assert_close(narrow, wide, rtol=0, atol=0)


def test_the_relative_increment_of_the_second_moment_stays_representable():
    beta2, bf16_half_step = ROW["betas"][1], 2.0**-8
    # With a steady gradient v_t = (1 - beta2^t) g^2, and the increment (1 - beta2) g^2 is 1 / t of it at t = 1 .. 100
    # beyond the first steps, so over the 100 steps it never falls under bf16's half step (2^-8 = 0.39 percent):
    increments = [(1 - beta2) / (1 - beta2**t) for t in range(1, STEPS + 1)]
    assert min(increments) > 0.0099 > bf16_half_step
    # and the kernel's table holds 1 - beta2 as the fp32 of the float64 difference, off by under fp32's half step.
    row = torch.tensor([1.0 - beta2], dtype=torch.float32).item()
    assert abs(row - (1 - beta2)) / (1 - beta2) < 2.0**-23


def test_nearest_rounding_freezes_a_second_moment_that_decays():
    """A gradient that falls leaves ``v`` above ``g^2`` by a few percent; the increment ``(1 - beta2) (g^2 - v)`` is
    then 0.1 percent of ``v``, under bf16's half step, so rounded to nearest ``v`` never moves. Stochastic rounding
    moves its mean as the fp32 recursion does."""
    beta2, n = ROW["betas"][1], 1 << 17
    v0 = torch.full((n,), 1.15)
    nearest, stochastic = v0.bfloat16(), v0.bfloat16()
    for t in range(STEPS):
        nearest = (nearest.float() * beta2 + (1 - beta2)).bfloat16()
        stochastic = stochastic_round_to_bf16(stochastic.float() * beta2 + (1 - beta2), seed=t)
    start = float(v0.bfloat16()[0])
    exact = start * beta2**STEPS + (1 - beta2**STEPS)
    assert start - exact > 0.001
    assert float(nearest.float().mean()) == start
    assert float(stochastic.float().mean()) == pytest.approx(exact, abs=5e-4)


def test_a_skipped_step_writes_no_weight_and_no_moment(monkeypatch):
    monkeypatch.setenv("HALO_BF16_MOMENTS", "1")
    p = nn.Parameter(torch.linspace(-1.0, 1.0, 33))
    optimizer = AdamWBF16([("w", p)], **ROW)
    p.grad = torch.ones_like(p)
    optimizer.step()
    before = [p.detach().clone(), *(optimizer.state[p][key].clone() for key in ("exp_avg", "exp_avg_sq"))]

    optimizer.skip_next_step_if(torch.tensor(True))
    p.grad = torch.full_like(p, float("nan"))
    optimizer.step()
    optimizer.settle_step(skipped=True)

    after = [p.detach(), *(optimizer.state[p][key] for key in ("exp_avg", "exp_avg_sq"))]
    for observed, expected in zip(after, before, strict=True):
        assert torch.equal(observed, expected)


def test_a_deferred_grad_scale_is_the_scaled_gradient(monkeypatch):
    monkeypatch.setenv("HALO_BF16_MOMENTS", "1")
    gradient = torch.randn(257) * 1e-3
    scale = torch.tensor(0.25)
    scaled, plain = nn.Parameter(torch.ones(257)), nn.Parameter(torch.ones(257))
    scaled_optimizer, plain_optimizer = AdamWBF16([("w", scaled)], **ROW), AdamWBF16([("w", plain)], **ROW)
    scaled.grad, plain.grad = gradient.clone(), gradient * scale
    scaled_optimizer.defer_grad_scale(scale)
    scaled_optimizer.step()
    plain_optimizer.step()
    # Power-of-two scale: the product is exact, so the two chains see the same fp32 gradient and the same noise.
    for key in ("exp_avg", "exp_avg_sq"):
        assert torch.equal(scaled_optimizer.state[scaled][key], plain_optimizer.state[plain][key])
    assert torch.equal(scaled, plain)


def _state_after(monkeypatch, steps: int, gradients, init):
    monkeypatch.setenv("HALO_BF16_MOMENTS", "1")
    p = nn.Parameter(init.clone())
    optimizer = AdamWBF16([("w", p)], **ROW)
    for gradient in gradients[:steps]:
        p.grad = gradient.clone()
        optimizer.step()
    return p, optimizer


def test_a_state_dict_round_trips_in_bf16_and_resumes_the_run(monkeypatch):
    n = 1 << 10
    gradients = _gradients(n, 8)
    init = torch.randn(n) * 0.02
    p, optimizer = _state_after(monkeypatch, 5, gradients, init)
    saved = optimizer.state_dict()
    assert all(saved["state"][0][key].dtype == torch.bfloat16 for key in ("exp_avg", "exp_avg_sq"))

    q = nn.Parameter(p.detach().clone())
    restored = AdamWBF16([("w", q)], **ROW)
    restored.load_state_dict(saved)
    state = restored.state[q]
    # ``Optimizer.load_state_dict`` casts floating state to the parameter's dtype; the hook narrows it again.
    assert state["exp_avg"].dtype == state["exp_avg_sq"].dtype == torch.bfloat16
    assert state["step"] == 5
    for key in ("exp_avg", "exp_avg_sq"):
        assert torch.equal(state[key], optimizer.state[p][key])
    for gradient in gradients[5:]:
        for target, opt in ((p, optimizer), (q, restored)):
            target.grad = gradient.clone()
            opt.step()
    # The noise is keyed by step and name, so the resumed run takes the uninterrupted run's steps bit for bit.
    assert torch.equal(p, q)
    assert torch.equal(optimizer.state[p]["exp_avg_sq"], restored.state[q]["exp_avg_sq"])


def test_a_checkpoint_of_an_fp32_moment_run_is_narrowed_on_load(monkeypatch):
    n = 257
    monkeypatch.delenv("HALO_BF16_MOMENTS", raising=False)
    p = nn.Parameter(torch.randn(n))
    wide = AdamWBF16([("w", p)], **ROW)
    p.grad = torch.randn(n) * 1e-3
    wide.step()
    saved = wide.state_dict()

    monkeypatch.setenv("HALO_BF16_MOMENTS", "1")
    q = nn.Parameter(p.detach().clone())
    narrow = AdamWBF16([("w", q)], **ROW)
    narrow.load_state_dict(saved)
    for key in ("exp_avg", "exp_avg_sq"):
        assert narrow.state[q][key].dtype == torch.bfloat16
        assert torch.equal(narrow.state[q][key], wide.state[p][key].bfloat16())

    # The other way, a bf16-moment checkpoint into a run with the switch off comes back fp32, as torch casts it.
    monkeypatch.delenv("HALO_BF16_MOMENTS")
    r = nn.Parameter(p.detach().clone())
    back = AdamWBF16([("w", r)], **ROW)
    back.load_state_dict(narrow.state_dict())
    assert back.state[r]["exp_avg"].dtype == torch.float32
    assert torch.equal(back.state[r]["exp_avg"], narrow.state[q]["exp_avg"].float())


def _record_launches(monkeypatch) -> list:
    launches = []

    class Kernel:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            def launch(_, __, ___, ____, index, *args, **kwargs):
                rows = index.tolist()
                launches.append((self.name, grid, rows[adamw_bf16._ROW_NUMEL.value], rows[adamw_bf16._ROW_SEED.value]))

            return launch

    monkeypatch.setattr(adamw_bf16, "_adam_fp32_kernel", Kernel("fp32"))
    monkeypatch.setattr(adamw_bf16, "_adam_fp32_bf16_moments_kernel", Kernel("bf16"))
    monkeypatch.setattr(adamw_bf16, "_tensors_per_launch", lambda _: 256)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    return launches


@pytest.mark.parametrize("switch", ["0", "1"])
def test_the_switch_selects_the_launch_and_the_launch_advances_versions(monkeypatch, switch):
    monkeypatch.setenv("HALO_BF16_MOMENTS", switch)
    launches = _record_launches(monkeypatch)
    packed = [_CudaParameter(torch.ones(n)) for n in (1025, 2049)]
    mixed = _CudaParameter(torch.ones(1027))
    optimizer = AdamWBF16([(f"w{i}", p) for i, p in enumerate([*packed, mixed])])
    for p in (*packed, mixed):
        p.grad = torch.ones_like(p)
    # A shard with one moment fp32 and the other bf16 is no launch's: it takes the eager step.
    optimizer.state[mixed].update(
        step=0, exp_avg=torch.zeros_like(mixed, dtype=torch.bfloat16), exp_avg_sq=torch.zeros_like(mixed)
    )
    versions = [p._version for p in packed]
    # The first fp32 launch is checked on copies (mistral-robust), which launches the recorded kernel once more.
    optimizer._fp32_verified = True
    optimizer.step()

    ((name, grid, sizes, seeds),) = launches
    assert name == ("bf16" if switch == "1" else "fp32")
    assert sizes == [1025, 2049] and grid == (2,)
    # The bf16 moments draw rounding noise, the fp32 ones none.
    assert all(seed != 0 for seed in seeds) == (switch == "1")
    assert [p._version for p in packed] == [v + 1 for v in versions]
    assert bool(torch.all(mixed < 1))


@pytest.mark.parametrize(("arch", "width", "aligned"), [(90, 1, False), (103, 256, True)])
def test_the_bf16_moments_kernel_compiles_offline(arch, width, aligned):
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
        **dict.fromkeys(("p_base", "grad_base", "hparam_table", "grad_scale_ptr"), "*fp32"),
        "ea_base": "*bf16",
        "easq_base": "*bf16",
        "index_table": "*i64",
        "num_tensors": "i32",
        "skip_ptr": "*i1",
        **dict.fromkeys(constants, "constexpr"),
    }
    asm = _compiled_asm(
        adamw_bf16._adam_fp32_bf16_moments_kernel,
        GPUTarget("cuda", arch, 32),
        signature,
        constants,
        (),
        enable_fp_fusion=False,
        maxnreg=adamw_bf16._ADAM_MAX_REGISTERS,
    )
    ptx = asm["ptx"]
    assert "cvt.rn.bf16.f32" in ptx
    assert "sqrt.rn.f32" in ptx and "div.rn.f32" in ptx
    arithmetic = re.findall(r"^\s*(?:mul|add|sub)\.(?:[a-z]+\.)*f32\b", ptx, re.M)
    assert arithmetic and all(".rn." in op for op in arithmetic), arithmetic


_MARKER = "BF16_MOMENT_MISMATCHES:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.optimizers.adamw_bf16 import AdamWBF16, _fused_update, _launch_fused, _launch_tables, _step_hparams

torch.Tensor.pin_memory = lambda self: self
findings = []
group = {{"betas": (0.9, 0.999), "lr": 5e-6, "eps": 1e-8, "weight_decay": 0.0}}
os.environ["HALO_BF16_MOMENTS"] = "1"
for n in (1024, 1025, 4097):
    torch.manual_seed(n)
    kernel = torch.nn.Parameter(torch.randn(n) * 0.02)
    eager = torch.nn.Parameter(kernel.detach().clone())
    reference = torch.nn.Parameter(kernel.detach().clone())
    optimizer = AdamWBF16([("w", eager)], **group)
    # the kernel's own state, which each step's stores must stay within a bf16 step of the chain run from it
    zeros = torch.zeros(n, dtype=torch.bfloat16)
    kernel_state = dict(step=0, exp_avg=zeros.clone(), exp_avg_sq=zeros.clone())
    for step in range(1, 5):
        gradient = torch.randn(n) * 1e-3
        kernel.grad, eager.grad = gradient.clone(), gradient.clone()
        kernel_state["step"] = step
        previous = kernel_state["exp_avg"].float(), kernel_state["exp_avg_sq"].float()
        update = _fused_update(kernel, "w", kernel_state, group)
        _launch_fused([update], *_launch_tables([update]), None, None, 1)
        optimizer.step()
        beta1, beta2, step_size, bc2, eps, wd = _step_hparams(group, step)
        chain = (beta1 * previous[0] + (1 - beta1) * gradient, beta2 * previous[1] + (1 - beta2) * gradient * gradient)
        for name, exact in zip(("exp_avg", "exp_avg_sq"), chain):
            error = (kernel_state[name].float() - exact).abs()
            # stochastic rounding lands on one of the two bf16 neighbours of the value it rounds, a step apart
            if not torch.all(error <= exact.abs() * 2.0**-7 * 1.001 + 1e-30):
                findings.append(f"n={{n}} step {{step}}: kernel {{name}} is more than a bf16 step from the fp32 chain")
        if float(kernel_state["exp_avg_sq"].float().min()) < 0.0:
            findings.append(f"n={{n}} step {{step}}: a second moment went negative")
        if step == 1 and not torch.allclose(kernel.detach(), eager.detach(), rtol=1e-6, atol=0.0):
            findings.append(f"n={{n}}: the kernel's first weight differs from the eager step's")
    relative = float((kernel.detach() - eager.detach()).norm() / (eager.detach() - reference.detach()).norm())
    if relative > 0.2:
        findings.append(f"n={{n}}: the kernel's travel is {{relative:.3e}} of the eager step's away after four steps")
    if torch.equal(kernel_state["exp_avg"], optimizer.state[eager]["exp_avg"]):
        findings.append(f"n={{n}}: kernel and eager stored the same noise: the streams are not independent draws")
    # a skipped launch writes nothing
    before = [t.clone() for t in (kernel.detach(), kernel_state["exp_avg"], kernel_state["exp_avg_sq"])]
    kernel.grad = torch.full((n,), 3.0)
    update = _fused_update(kernel, "w", kernel_state, group)
    _launch_fused([update], *_launch_tables([update]), torch.tensor(0.5), torch.tensor(True), 1)
    after = [kernel.detach(), kernel_state["exp_avg"], kernel_state["exp_avg_sq"]]
    if not all(torch.equal(a, b) for a, b in zip(before, after)):
        findings.append(f"n={{n}}: a skipped launch wrote")
print({_MARKER!r} + "|".join(findings))
"""


def test_the_kernel_agrees_with_the_eager_step_and_honours_the_skip():
    assert probe_findings(_PROBE, _MARKER) == []


def test_the_eager_step_is_the_fp32_chain_and_only_its_stores_round():
    torch.manual_seed(3)
    p = nn.Parameter(torch.randn(513) * 0.1)
    gradient = torch.randn(513)
    start = p.detach().clone()
    state = {"exp_avg": torch.zeros(513, dtype=torch.bfloat16), "exp_avg_sq": torch.zeros(513, dtype=torch.bfloat16)}
    beta1, beta2, step_size, bc2_sqrt, eps, wd = _step_hparams({**ROW, "lr": 1e-3}, 1)
    seeds = sr_seed_pair(_SR_KEY, 1, 0)
    _eager_bf16_moments_step(p, gradient, state, step_size, bc2_sqrt, eps, wd, beta1, beta2, seeds)
    # From zero moments one step is p - lr * g / (|g| + eps): the weight reads the moments before they are rounded.
    torch.testing.assert_close(p.detach(), start - 1e-3 * gradient / (gradient.abs() + eps), rtol=1e-6, atol=0.0)
    torch.testing.assert_close(state["exp_avg"].float(), (1 - beta1) * gradient, rtol=2.0**-7, atol=0.0)
    torch.testing.assert_close(state["exp_avg_sq"].float(), (1 - beta2) * gradient * gradient, rtol=2.0**-7, atol=0.0)


def _bf16_moments_kernel(monkeypatch, launch):
    """An ``_adam_fp32_bf16_moments_kernel`` whose launch is ``launch(p, grad, ea, easq, index, hparams, n, ...)``."""
    calls = []

    class Kernel:
        def __getitem__(self, grid):
            def run(*args, **kwargs):
                calls.append(args[4].tolist()[adamw_bf16._ROW_NUMEL.value])
                launch(*args, **kwargs)

            return run

    monkeypatch.setattr(adamw_bf16, "_adam_fp32_bf16_moments_kernel", Kernel())
    monkeypatch.setattr(adamw_bf16, "_tensors_per_launch", lambda _: 256)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    return calls


def _reference_launch(fault=None):
    """What the kernel owes: the fp32 update from the widened moments, the moments stored in bf16 (rounded to nearest
    here, within the check's one bf16 step of the kernel's stochastic rounding), the weight in fp32."""

    def launch(p, grad, ea, easq, index, hparams, n, *args, **kwargs):
        count = index.tolist()[adamw_bf16._ROW_NUMEL.value][0]
        expected = _fp32_reference(
            p[:count], grad[:count], ea[:count].float(), easq[:count].float(), tuple(hparams[:, 0].tolist()), None
        )
        if fault == "exp_avg_sq":
            expected = (expected[0], expected[1], expected[2] * 1.5)
        p[:count].copy_(expected[0])
        ea[:count].copy_(expected[1].bfloat16())
        easq[:count].copy_(expected[2].bfloat16())

    return launch


def _narrow_step_once(monkeypatch, steps=1, n=1025):
    monkeypatch.setenv("HALO_BF16_MOMENTS", "1")
    p = _CudaParameter(torch.ones(n))
    optimizer = AdamWBF16([("w", p)], lr=0.125)
    for _ in range(steps):
        p.grad = torch.ones_like(p)
        optimizer.step()
    return p, optimizer


def test_the_first_launch_check_passes_a_correct_bf16_moments_kernel(monkeypatch, caplog):
    caplog.set_level(logging.WARNING, logger=adamw_bf16.logger.name)
    calls = _bf16_moments_kernel(monkeypatch, _reference_launch())
    _, optimizer = _narrow_step_once(monkeypatch, steps=2)

    assert calls == [[1025]] * 3  # the check on a copy, then one launch a step
    assert optimizer._fused_fp32 and optimizer._fp32_verified
    assert not [r for r in caplog.records if "failed" in r.getMessage()]


def test_the_first_launch_check_rejects_a_wrong_bf16_moments_kernel(monkeypatch, caplog):
    caplog.set_level(logging.WARNING, logger=adamw_bf16.logger.name)
    calls = _bf16_moments_kernel(monkeypatch, _reference_launch("exp_avg_sq"))
    p, optimizer = _narrow_step_once(monkeypatch)

    assert calls == [[1025]]  # the copy only: the real launch never ran
    assert not optimizer._fused_fp32
    assert "differs from the eager update on exp_avg_sq" in caplog.text
    # The eager bf16 moments step ran for the weights: the moments stay bf16 and the weight moved.
    state = optimizer.state[p]
    assert state["exp_avg"].dtype == state["exp_avg_sq"].dtype == torch.bfloat16
    assert bool(torch.all(p.detach() < 1))


def test_a_bf16_moments_launch_that_raises_after_a_good_check_takes_the_eager_moments_step(monkeypatch, caplog):
    caplog.set_level(logging.WARNING, logger=adamw_bf16.logger.name)
    good = []
    reference = _reference_launch()

    def launch(*args, **kwargs):
        if good:
            raise RuntimeError("too many resources requested for launch")
        good.append(True)
        reference(*args, **kwargs)

    calls = _bf16_moments_kernel(monkeypatch, launch)
    p, optimizer = _narrow_step_once(monkeypatch)

    assert calls == [[1025], [1025]]
    assert not optimizer._fused_fp32 and "too many resources" in caplog.text
    state = optimizer.state[p]
    assert state["exp_avg"].dtype == state["exp_avg_sq"].dtype == torch.bfloat16
    assert bool(torch.all(torch.isfinite(p.detach()))) and bool(torch.all(p.detach() < 1))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
