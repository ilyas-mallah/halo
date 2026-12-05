#!/usr/bin/env python
"""The startup warm thread (``halo/models/startup_warm.py``): units run in order off the calling thread, a failing
unit or a thread that does not finish warns by name and costs only itself, and the compile report tells a warm miss
from a first-use compile."""

import logging
import threading
from types import SimpleNamespace

import pytest
import torch
import triton

from halo.models import kernel_warmups, startup_warm
from halo.models.startup_warm import BackgroundWarm, WarmUnit


@pytest.fixture
def quiet_rank(monkeypatch):
    monkeypatch.setattr(startup_warm, "is_global_main_process", lambda: True)


def _warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


def test_units_run_in_order_on_another_thread(quiet_rank):
    seen: list[tuple[str, int]] = []
    units: list[WarmUnit] = [(name, lambda n=name: seen.append((n, threading.get_ident()))) for name in "abc"]
    warm = BackgroundWarm("test warm", units)
    warm.start()
    assert warm.join(timeout_s=10)
    assert [name for name, _ in seen] == ["a", "b", "c"]
    assert {ident for _, ident in seen} != {threading.get_ident()}
    assert warm.failed == []


def test_a_failing_unit_warns_by_name_and_the_rest_still_run(quiet_rank, caplog):
    ran: list[str] = []

    def boom():
        raise RuntimeError("no kernel here")

    warm = BackgroundWarm(
        "test warm", [("first", lambda: ran.append("first")), ("scan", boom), ("last", lambda: ran.append("last"))]
    )
    with caplog.at_level(logging.WARNING):
        warm.start()
        assert warm.join(timeout_s=10)
    assert ran == ["first", "last"]
    assert warm.failed == ["scan"]
    message = "\n".join(_warnings(caplog))
    assert "scan failed (RuntimeError: no kernel here)" in message
    assert "compiles at its first use instead" in message


def test_autograd_is_on_and_inference_mode_off_inside_a_unit(quiet_rank):
    state: dict[str, bool] = {}

    def probe():
        state["grad"] = torch.is_grad_enabled()
        state["inference"] = torch.is_inference_mode_enabled()

    warm = BackgroundWarm("test warm", [("probe", probe)])
    with torch.inference_mode():
        warm.start()
        assert warm.join(timeout_s=10)
    assert state == {"grad": True, "inference": False}


def test_a_thread_that_outlives_the_join_warns_and_the_caller_goes_on(quiet_rank, caplog):
    release = threading.Event()
    warm = BackgroundWarm("test warm", [("slow", release.wait)])
    warm.start()
    with caplog.at_level(logging.WARNING):
        assert warm.join(timeout_s=0.05) is False
    release.set()
    assert warm.join(timeout_s=10)
    assert "still running after 0.05 s; continuing without it" in "\n".join(_warnings(caplog))


def test_a_thread_that_cannot_select_its_device_warns_and_is_marked_failed(quiet_rank, caplog, monkeypatch):
    def refuse(_device):
        raise RuntimeError("no such device")

    monkeypatch.setattr(torch.cuda, "set_device", refuse)
    ran: list[str] = []
    warm = BackgroundWarm("test warm", [("never", lambda: ran.append("never"))], torch.device("cuda:0"))
    with caplog.at_level(logging.WARNING):
        warm.start()
        assert warm.join(timeout_s=10)
    assert ran == []
    assert warm.failed == ["thread"]
    assert "stopped before its last unit (RuntimeError: no such device)" in "\n".join(_warnings(caplog))


def test_a_cuda_thread_selects_its_device_and_syncs_its_stream(quiet_rank, monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: calls.append(f"set {device}"))
    stream = SimpleNamespace(synchronize=lambda: calls.append("sync"))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    warm = BackgroundWarm("test warm", [("unit", lambda: calls.append("unit"))], torch.device("cuda:1"))
    warm.start()
    assert warm.join(timeout_s=10)
    assert calls == ["set cuda:1", "unit", "sync"]


def test_the_switches_default_as_documented(monkeypatch):
    for name in (
        startup_warm.TRITON_WARM_ENV,
        startup_warm.DEEPEP_IMPORT_ENV,
        startup_warm.COMPILE_REPORT_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    assert startup_warm.triton_warm_enabled() is False
    assert startup_warm.deep_ep_import_enabled() is False
    assert startup_warm.compile_report_enabled() is False
    monkeypatch.setenv(startup_warm.TRITON_WARM_ENV, "1")
    monkeypatch.setenv(startup_warm.DEEPEP_IMPORT_ENV, "1")
    monkeypatch.setenv(startup_warm.COMPILE_REPORT_ENV, "1")
    assert startup_warm.triton_warm_enabled() is True
    assert startup_warm.deep_ep_import_enabled() is True
    assert startup_warm.compile_report_enabled() is True


class _Hooks:
    """Triton's two compile hooks, restored after the test."""

    def __enter__(self):
        self.saved = (triton.knobs.runtime.jit_cache_hook, triton.knobs.runtime.jit_post_compile_hook)
        self.reporter = startup_warm._reporter
        startup_warm._reporter = None
        triton.knobs.runtime.jit_cache_hook = triton.knobs.runtime.jit_post_compile_hook = None
        return self

    def __exit__(self, *exc):
        triton.knobs.runtime.jit_cache_hook, triton.knobs.runtime.jit_post_compile_hook = self.saved
        startup_warm._reporter = self.reporter


def _compile(kernel: str, *, launch: str = "k[num_warps=4](x: *bf16)") -> None:
    """One compile as Triton calls the hooks around it."""
    fn = SimpleNamespace(module="halo.kernels.mamba2_scan", name=kernel)
    triton.knobs.runtime.jit_cache_hook(
        key="k", repr=launch, fn=fn, compile={}, is_manual_warmup=False, already_compiled=False
    )
    triton.knobs.runtime.jit_post_compile_hook(
        key="k", repr=launch, fn=fn, compile={}, is_manual_warmup=False, already_compiled=False
    )


def test_the_report_names_a_kernel_the_warm_built_and_the_launch_compiled_again(quiet_rank, caplog, monkeypatch):
    monkeypatch.setattr(startup_warm, "_COMPILE_FLOOR_S", 0.0)
    monkeypatch.setenv(startup_warm.COMPILE_REPORT_ENV, "1")
    with _Hooks():
        reporter = startup_warm.install_compile_report()
        assert reporter is not None
        warm = BackgroundWarm("test warm", [("scan", lambda: _compile("_scan_forward_kernel"))])
        with caplog.at_level(logging.INFO):
            warm.start()
            assert warm.join(timeout_s=10)
            _compile("_scan_forward_kernel", launch="_scan_forward_kernel[num_warps=4](x: *fp32)")
            _compile("_steps_kernel")
        assert "halo.kernels.mamba2_scan._scan_forward_kernel" in reporter.warmed
        assert "halo.kernels.mamba2_scan._steps_kernel" in reporter.late
    messages = [(r.levelno, r.getMessage()) for r in caplog.records]
    miss = [m for level, m in messages if level == logging.WARNING and "warm miss" in m]
    assert len(miss) == 1
    assert "_scan_forward_kernel" in miss[0] and "x: *fp32" in miss[0]
    assert any(
        level == logging.INFO and "compiled halo.kernels.mamba2_scan._steps_kernel at its first use" in m
        for level, m in messages
    )


def test_a_disk_cache_load_is_not_reported(quiet_rank, caplog, monkeypatch):
    monkeypatch.setenv(startup_warm.COMPILE_REPORT_ENV, "1")
    with _Hooks():
        reporter = startup_warm.install_compile_report()
        with caplog.at_level(logging.INFO):
            _compile("_steps_kernel")
        assert reporter.late == {}
    assert not [r for r in caplog.records if "first use" in r.getMessage()]


def test_the_report_chains_the_hooks_it_finds_and_never_skips_a_compile(quiet_rank, monkeypatch):
    monkeypatch.setenv(startup_warm.COMPILE_REPORT_ENV, "1")
    calls: list[str] = []

    def earlier_before(**_):
        calls.append("before")

    def earlier_after(**_):
        calls.append("after")

    with _Hooks():
        triton.knobs.runtime.jit_cache_hook, triton.knobs.runtime.jit_post_compile_hook = earlier_before, earlier_after
        startup_warm.install_compile_report()
        fn = SimpleNamespace(module="m", name="k")
        skipped = triton.knobs.runtime.jit_cache_hook(
            key="k", repr="", fn=fn, compile={}, is_manual_warmup=False, already_compiled=False
        )
        triton.knobs.runtime.jit_post_compile_hook(
            key="k", repr="", fn=fn, compile={}, is_manual_warmup=False, already_compiled=False
        )
    assert calls == ["before", "after"]
    assert not skipped  # a truthy return from the pre-compile hook would skip the compile


def test_the_report_installs_once_and_the_switch_turns_it_off(monkeypatch):
    monkeypatch.setenv(startup_warm.COMPILE_REPORT_ENV, "1")
    with _Hooks():
        first = startup_warm.install_compile_report()
        assert startup_warm.install_compile_report() is first
    with _Hooks():
        monkeypatch.setenv(startup_warm.COMPILE_REPORT_ENV, "0")
        assert startup_warm.install_compile_report() is None
        assert triton.knobs.runtime.jit_cache_hook is None
    with _Hooks():
        monkeypatch.delenv(startup_warm.COMPILE_REPORT_ENV, raising=False)
        assert startup_warm.install_compile_report() is None
        assert triton.knobs.runtime.jit_cache_hook is None


class _Builder:
    def __init__(self, units):
        self.units = units
        self.args = None

    def __call__(self, model, dtype, keep_fp32, device):
        self.args = (model, dtype, keep_fp32, device)
        return self.units


@pytest.fixture
def registry(monkeypatch):
    monkeypatch.setenv(startup_warm.COMPILE_REPORT_ENV, "0")  # a started warm would hook Triton for the whole session
    monkeypatch.setattr(kernel_warmups, "_load_overlap_builders", [])
    return kernel_warmups._load_overlap_builders


def test_load_overlap_starts_nothing_with_the_switch_off_or_off_cuda(registry, monkeypatch):
    registry.append(_Builder([("unit", lambda: None)]))
    cuda = torch.device("cuda:0")
    monkeypatch.delenv(startup_warm.TRITON_WARM_ENV, raising=False)
    assert kernel_warmups.start_load_overlap_warmups(torch.nn.Linear(1, 1), torch.bfloat16, frozenset(), cuda) is None
    monkeypatch.setenv(startup_warm.TRITON_WARM_ENV, "1")
    assert (
        kernel_warmups.start_load_overlap_warmups(
            torch.nn.Linear(1, 1), torch.bfloat16, frozenset(), torch.device("cpu")
        )
        is None
    )
    assert registry[0].args is None


def test_load_overlap_runs_every_builders_units_and_a_broken_builder_costs_only_itself(
    registry, monkeypatch, caplog, quiet_rank
):
    monkeypatch.setenv(startup_warm.TRITON_WARM_ENV, "1")
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: SimpleNamespace(synchronize=lambda: None))
    ran: list[str] = []

    def broken(model, dtype, keep_fp32, device):
        raise ValueError("odd module")

    registry += [broken, _Builder([("one", lambda: ran.append("one")), ("two", lambda: ran.append("two"))])]
    model = torch.nn.Linear(1, 1)
    with caplog.at_level(logging.WARNING):
        warm = kernel_warmups.start_load_overlap_warmups(
            model, torch.bfloat16, frozenset({"w"}), torch.device("cuda:0")
        )
        assert warm is not None and warm.join(timeout_s=10)
    assert ran == ["one", "two"]
    assert registry[1].args == (model, torch.bfloat16, frozenset({"w"}), torch.device("cuda:0"))
    assert "broken could not list its units (ValueError: odd module)" in "\n".join(_warnings(caplog))


def test_load_overlap_with_no_units_starts_no_thread(registry, monkeypatch):
    monkeypatch.setenv(startup_warm.TRITON_WARM_ENV, "1")
    registry.append(_Builder([]))
    assert (
        kernel_warmups.start_load_overlap_warmups(
            torch.nn.Linear(1, 1), torch.bfloat16, frozenset(), torch.device("cuda:0")
        )
        is None
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
