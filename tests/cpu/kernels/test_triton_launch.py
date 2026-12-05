#!/usr/bin/env python
"""The cached Triton launch (``halo/kernels/triton_launch.py``) against the stock ``JITFunction.run``, both run end to
end over a recording driver (``tests/common/triton_launch_recorder.py``): the arguments that reach the C launcher, the
compiled kernel each launch picks and the value it returns must be the stock path's. The launch sites of the
Nemotron-H step are driven through their own Python on CPU tensors."""

import logging
from types import SimpleNamespace

import pytest
import torch
import triton
import triton.language as tl
from triton import knobs
from triton.runtime import _allocation, driver
from triton.runtime.jit import JITFunction

from halo.kernels import (
    mamba2_conv,
    mamba2_epilogue,
    mamba2_scan,
    moe_permute,
    moe_route_sort,
    relu_squared,
    triton_launch,
)
from halo.kernels import nemotron_gate_weights as gate_weights
from halo.kernels.mamba2_mixer import MixerShape, mamba2_mixer
from halo.kernels.triton_launch import CachedLaunchKernel, install_cached_launch
from tests.common.triton_launch_recorder import STREAM, FakeDriver, Recorder, comparable

_LIMIT = 2**31

_GLOBAL = 3


def _body(x_ptr, y_ptr, n, stride, scale, BLOCK: tl.constexpr, FLAG: tl.constexpr, EXTRA: tl.constexpr = 0):
    pass


def _global_body(x_ptr, n, BLOCK: tl.constexpr):
    tl.store(x_ptr, _GLOBAL)


@pytest.fixture
def fake_driver(monkeypatch):
    fake = FakeDriver()
    monkeypatch.setattr(driver, "_active", fake)
    return fake


def _hooks():
    return knobs.runtime.launch_enter_hook, knobs.runtime.launch_exit_hook


def _comparable(recorder):
    enter, leave = _hooks()
    return [comparable(call, enter=enter, leave=leave) for call in recorder.calls]


def _fast(recorder):
    return sum(call[10] is None for call in recorder.calls)


_BASE = torch.zeros(512)


def _cases():
    aligned, shifted = _BASE, _BASE[1:]
    cases = [
        ((x, y, n, 16, 0.5), {"BLOCK": 64, "FLAG": True}, (3,))
        for x in (aligned, shifted)
        for y in (aligned, shifted)
        for n in (0, 1, 2, 15, 16, 17)
    ]
    cases += [
        ((aligned, aligned, n, 16, 0.5), {"BLOCK": 64, "FLAG": True}, (3,))
        for n in (_LIMIT - 1, _LIMIT, 2**33, 2**63 - 1, 2**63, 2**64 - 1, -1, -16)
    ]
    cases += [
        ((aligned, aligned, 5, stride, scale), {"BLOCK": 64, "FLAG": True}, (3,))
        for stride in (1, 16, 17, 32)
        for scale in (0.0, -0.0, 1.5)
    ]
    cases += [
        ((aligned, aligned, 5, 16, 0.5), {"BLOCK": block, "FLAG": flag, **extra}, (3,))
        for block in (64, 128)
        for flag in (True, False)
        for extra in ({}, {"EXTRA": 0}, {"EXTRA": 2})
    ]
    cases += [
        ((aligned, aligned, 5, 16, 0.5), {"BLOCK": 64, "FLAG": True, **options}, (3,))
        for options in (
            {"num_warps": 4},
            {"num_warps": 8},
            {"num_warps": 8, "num_stages": 3},
            {"num_stages": 3, "num_warps": 8},
        )
    ]
    cases += [
        ((aligned, aligned, 5, 16, 0.5), {"BLOCK": 64, "FLAG": True}, grid)
        for grid in ((3,), (3, 2), (3, 2, 5), [4, 4], lambda meta: (meta["n"] + 1,))
    ]
    cases += [
        ((), {"x_ptr": aligned, "y_ptr": shifted, "n": 5, "stride": 16, "scale": 0.5, "BLOCK": 64, "FLAG": True}, (2,))
    ]
    cases += [((aligned, shifted), {"n": 5, "stride": 16, "scale": 0.5, "BLOCK": 64, "FLAG": False}, (2,))]
    return cases


def _run(kernel, cases, rounds=2):
    results = []
    for args, kwargs, grid in cases:
        for _ in range(rounds):
            results.append(kernel[grid](*args, **kwargs))
    return results


def test_a_cached_launch_passes_the_arguments_and_the_kernel_the_stock_launch_does(fake_driver):
    stock, cached = triton.jit(_body), install_cached_launch(triton.jit(_body))
    assert type(cached) is CachedLaunchKernel
    cases = _cases()
    with Recorder(stock, cached=False) as reference:
        wanted = [None if result is None else result.function for result in _run(stock, cases)]
    with Recorder(cached, cached=True) as actual:
        got = [None if result is None else result.function for result in _run(cached, cases)]
    assert got == wanted
    assert len(reference.calls) == 2 * len(cases)
    assert _comparable(actual) == _comparable(reference)
    # Each compiled kernel's first launch goes through the stock path, every later launch of its key through the cache.
    assert len(actual.compiled) == len(reference.compiled)
    assert _fast(actual) == len(actual.calls) - len(actual.compiled) > len(cases)
    assert _fast(reference) == 0


def test_the_device_and_the_stream_are_read_at_each_launch(fake_driver):
    stock, cached = triton.jit(_body), install_cached_launch(triton.jit(_body))
    args = (_BASE, _BASE, 5, 16, 0.5)
    seen = {}
    for name, kernel, is_cached in (("stock", stock, False), ("cached", cached, True)):
        with Recorder(kernel, cached=is_cached) as recorder:
            for device in (0, 1, 0, 1, 1, 0):
                fake_driver.device = device
                kernel[(3,)](*args, BLOCK=64, FLAG=True)
        seen[name] = recorder
    assert [call[3] for call in seen["cached"].calls] == [STREAM, STREAM + 1, STREAM, STREAM + 1, STREAM + 1, STREAM]
    assert _comparable(seen["cached"]) == _comparable(seen["stock"])
    assert len(seen["cached"].compiled) == 2
    assert _fast(seen["cached"]) == 4


@pytest.mark.parametrize("hook", ["pre_run", "enter", "exit"])
def test_a_hook_sends_every_launch_through_the_stock_path_until_it_is_removed(fake_driver, hook):
    kernel = install_cached_launch(triton.jit(_body))
    seen = []

    def record(*args, **kwargs):
        seen.append(args)

    chains = {"enter": knobs.runtime.launch_enter_hook, "exit": knobs.runtime.launch_exit_hook}
    args = (_BASE, _BASE, 5, 16, 0.5)
    with Recorder(kernel, cached=True) as recorder:
        kernel[(3,)](*args, BLOCK=64, FLAG=True)
        kernel[(3,)](*args, BLOCK=64, FLAG=True)
        assert _fast(recorder) == 1
        if hook == "pre_run":
            kernel.add_pre_run_hook(record)
        else:
            chains[hook].add(record)
        try:
            kernel[(3,)](*args, BLOCK=64, FLAG=True)
            kernel[(3,)](*args, BLOCK=64, FLAG=True)
        finally:
            if hook == "pre_run":
                kernel.pre_run_hooks.remove(record)
            else:
                chains[hook].remove(record)
        assert len(seen) == 2
        assert _fast(recorder) == 1
        kernel[(3,)](*args, BLOCK=64, FLAG=True)
        assert _fast(recorder) == 2


def test_a_changed_global_raises_as_the_stock_launch_does(fake_driver, monkeypatch):
    stock, cached = triton.jit(_global_body), install_cached_launch(triton.jit(_global_body))
    messages = []
    for kernel, is_cached in ((stock, False), (cached, True)):
        with Recorder(kernel, cached=is_cached):
            kernel.cache_key  # noqa: B018  records the globals the kernel read
            kernel[(1,)](_BASE, 5, BLOCK=64)
            kernel[(1,)](_BASE, 5, BLOCK=64)
            monkeypatch.setitem(globals(), "_GLOBAL", 4)
            with pytest.raises(RuntimeError, match="Global variable _GLOBAL has changed") as raised:
                kernel[(1,)](_BASE, 5, BLOCK=64)
            messages.append(str(raised.value))
            monkeypatch.setitem(globals(), "_GLOBAL", 3)
    assert messages[0] == messages[1]


def test_a_kernel_that_needs_scratch_memory_runs_the_stock_path_and_says_so_once(fake_driver, caplog, monkeypatch):
    monkeypatch.setattr(triton_launch, "_warned", set())
    token = _allocation._allocator.set(lambda size, align, stream: torch.zeros(1))
    try:
        stock, cached = triton.jit(_body), install_cached_launch(triton.jit(_body))
        args = (_BASE, _BASE, 5, 16, 0.5)
        with Recorder(stock, cached=False, scratch=64) as reference:
            _run(stock, [(args, {"BLOCK": 64, "FLAG": True}, (3,))], rounds=3)
        with caplog.at_level(logging.WARNING, logger=triton_launch.__name__):
            with Recorder(cached, cached=True, scratch=64) as actual:
                _run(cached, [(args, {"BLOCK": 64, "FLAG": True}, (3,))], rounds=3)
    finally:
        _allocation._allocator.reset(token)
    assert _fast(actual) == 0
    assert _comparable(actual) == _comparable(reference)
    assert {comparable[7:9] for comparable in _comparable(actual)} == {("scratch", None)}
    assert [record.getMessage() for record in caplog.records].count(
        f"Triton kernel {cached._fn_name} runs the stock launch path: it asks for scratch memory."
    ) == 1


def test_a_launcher_without_a_launch_handle_runs_the_stock_path_and_says_so(fake_driver, caplog, monkeypatch):
    monkeypatch.setattr(triton_launch, "_warned", set())
    cached = install_cached_launch(triton.jit(_body))
    with caplog.at_level(logging.WARNING, logger=triton_launch.__name__):
        with Recorder(cached, cached=True, foreign=True) as recorder:
            _run(cached, [((_BASE, _BASE, 5, 16, 0.5), {"BLOCK": 64, "FLAG": True}, (3,))], rounds=3)
    # A stock launch hands the launcher its launch metadata, which sits at index 6 of a foreign launcher's arguments.
    assert len(recorder.calls) == 3 and all(call[6] is not None for call in recorder.calls)
    assert any("has no launch" in record.getMessage() for record in caplog.records)


def test_the_switch_and_the_other_kernels_leave_a_kernel_as_it_is(monkeypatch):
    monkeypatch.setenv("HALO_CACHED_TRITON_LAUNCH", "0")
    kernel = triton.jit(_body)
    assert install_cached_launch(kernel) is kernel and type(kernel) is JITFunction
    monkeypatch.delenv("HALO_CACHED_TRITON_LAUNCH")
    other = object()
    assert install_cached_launch(other) is other


def test_installing_twice_keeps_what_the_first_launches_cached(fake_driver):
    kernel = install_cached_launch(triton.jit(_body))
    with Recorder(kernel, cached=True) as recorder:
        kernel[(3,)](_BASE, _BASE, 5, 16, 0.5, BLOCK=64, FLAG=True)
        entries = dict(kernel._launch_entries)
        assert install_cached_launch(kernel) is kernel
        assert kernel._launch_entries == entries and entries
        kernel[(3,)](_BASE, _BASE, 5, 16, 0.5, BLOCK=64, FLAG=True)
        assert _fast(recorder) == 1


_LAUNCH_SITES = (
    mamba2_scan._steps_kernel,
    mamba2_scan._group_scores_kernel,
    mamba2_scan._state_forward_kernel,
    mamba2_scan._scan_forward_kernel,
    mamba2_scan._state_backward_kernel,
    mamba2_scan._head_backward_kernel,
    mamba2_scan._group_backward_kernel,
    mamba2_conv._forward_kernel,
    mamba2_conv._pre_gradient_kernel,
    mamba2_conv._input_gradient_kernel,
    mamba2_epilogue._forward_kernel,
    mamba2_epilogue._backward_kernel,
    gate_weights._gate_weights_kernel,
    relu_squared._relu_squared_kernel,
    moe_permute._gather_reduce_kernel,
    moe_permute._weighted_unpermute_bwd_kernel,
    moe_route_sort._histogram_kernel,
    moe_route_sort._scan_kernel,
    moe_route_sort._place_kernel,
)


def test_every_launch_site_of_the_step_is_on_the_cached_path():
    assert [kernel.__name__ for kernel in _LAUNCH_SITES if type(kernel) is not CachedLaunchKernel] == []
    assert len({id(kernel) for kernel in _LAUNCH_SITES}) == len(_LAUNCH_SITES)


def _mixer(seq, mask, keep):
    heads, head_dim, groups, state, length, batch = 4, 16, 2, 16, 128, 2
    shape = MixerShape(heads, head_dim, groups, state, 1e-5, length)
    conv = shape.inner + 2 * shape.keys
    projected = torch.zeros(batch, length, shape.inner + conv + heads, dtype=torch.bfloat16, requires_grad=True)
    weights = (torch.zeros(conv, 4, dtype=torch.bfloat16), torch.zeros(conv, dtype=torch.bfloat16))
    layout = mamba2_scan.scan_layout(batch, length, None, None, torch.device("cpu"))
    seq_idx = torch.zeros(batch, length, dtype=torch.int32) if seq else None
    attention = torch.ones(batch, length) if mask else None

    def run():
        out = mamba2_mixer(
            projected, *weights, torch.zeros(heads), torch.zeros(heads), torch.zeros(heads), torch.zeros(shape.inner),
            shape, (0.0, 100.0), seq_idx, layout, attention, keep,
        )  # fmt: skip
        out.backward(torch.zeros_like(out))

    return run


def _scan(recompute):
    tokens, heads, head_dim, groups, state = 256, 4, 16, 2, 16
    layout = mamba2_scan.scan_layout(2, tokens // 2, None, None, torch.device("cpu"))
    steps = mamba2_scan.Steps.of(torch.zeros(heads), (0.0, 100.0), True, torch.float32)

    def run():
        x = torch.zeros(tokens, heads, head_dim, dtype=torch.bfloat16, requires_grad=True)
        b, c = (torch.zeros(tokens, groups, state, dtype=torch.bfloat16, requires_grad=True) for _ in range(2))
        raw = torch.zeros(tokens, heads, requires_grad=True)
        a, d = torch.zeros(heads, requires_grad=True), torch.zeros(heads, requires_grad=True)
        y, _ = mamba2_scan._Scan.apply(x, raw, a, d, b, c, steps.bias, None, layout, steps, recompute)
        y.backward(torch.zeros_like(y))

    return run


def _gate():
    def run():
        scores = torch.zeros(48, 128, requires_grad=True)
        indices = torch.zeros(48, 6, dtype=torch.long)
        gate_weights.nemotron_gate_weights(scores, indices, 2.5, 1e-20, True).sum().backward()

    return run


def _relu():
    def run():
        x = torch.zeros(4096, dtype=torch.bfloat16, requires_grad=True)
        relu_squared._ReLUSquared.apply(x).sum().backward()

    return run


def _gather(width, weighted):
    def run():
        src = torch.zeros(96, 64, dtype=torch.bfloat16)
        inv_map = torch.zeros(32, 3, dtype=torch.long)
        weight = torch.zeros(96, dtype=torch.bfloat16) if weighted else None
        moe_permute._gather_reduce(src, inv_map, weight, width)

    return run


class _ClaimsCuda(torch.Tensor):
    """A CPU tensor that reports itself on CUDA, to take the backward's launch branch."""

    is_cuda = property(lambda self: True)


def _unpermute_backward(weight_grad):
    def run():
        ctx = SimpleNamespace(
            saved_tensors=(
                torch.zeros(24, 64, dtype=torch.bfloat16),
                torch.zeros(24, dtype=torch.bfloat16),
                torch.zeros(24, dtype=torch.long),
            ),
            weight_grad=weight_grad,
        )
        moe_permute.MoEWeightedUnpermute.backward(
            ctx, torch.zeros(8, 64, dtype=torch.bfloat16).as_subclass(_ClaimsCuda)
        )

    return run


def _counting_sort():
    def run():
        weights, experts = torch.zeros(40, 6), torch.zeros(40, 6, dtype=torch.long)
        moe_route_sort._CountingSort.apply(weights, experts, 16, None)

    return run


_SITES = {
    "mixer": (lambda: _mixer(False, False, False), 15),
    "mixer_keep_seq_mask": (lambda: _mixer(True, True, True), 11),
    "scan_saved_scores": (lambda: _scan(False), 7),
    "scan_recomputed_scores": (lambda: _scan(True), 6),
    "gate_weights": (_gate, 2),
    "relu_squared": (_relu, 2),
    "gather_reduce": (lambda: _gather(64, False), 1),
    "gather_reduce_padded_weighted": (lambda: _gather(128, True), 1),
    "unpermute_backward": (lambda: _unpermute_backward(True), 1),
    "unpermute_backward_no_weight_grad": (lambda: _unpermute_backward(False), 1),
    "counting_sort": (_counting_sort, 3),
}


@pytest.mark.parametrize("site", _SITES)
def test_a_launch_site_passes_the_stock_arguments_on_every_launch(fake_driver, monkeypatch, site):
    monkeypatch.setattr(torch, "_assert_async", lambda *_: None)
    build, launches = _SITES[site]
    run = build()
    arms = {}
    for cached in (False, True):
        with Recorder(*_LAUNCH_SITES, cached=cached) as recorder:
            run()
            first = len(recorder.calls)
            run()
        arms[cached] = recorder, first
    (stock, first_stock), (cached, first_cached) = arms[False], arms[True]
    assert first_stock == first_cached == launches
    assert _comparable(cached) == _comparable(stock)
    assert [compiled.function for compiled in cached.compiled] == [compiled.function for compiled in stock.compiled]
    assert [call[10] is None for call in cached.calls[first_cached:]] == [True] * launches
    assert [call[10] is None for call in stock.calls] == [False] * (2 * launches)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
