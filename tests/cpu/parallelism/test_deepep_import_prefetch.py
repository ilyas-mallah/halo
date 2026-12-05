#!/usr/bin/env python
"""The DeepEP import prefetch: ``import deep_ep`` runs on a background thread the moment an EP load begins, a failed
import warns there and raises again, with its install note, where the dispatcher imports in line, and the switch and
the non-EP load keep it off."""

import logging
import threading
from types import SimpleNamespace

import pytest
import triton

import halo.model_loading.parallel.loader as loader
from halo.distributed.expert_parallel.deepep import backends
from halo.models import startup_warm


@pytest.fixture(autouse=True)
def _main_rank(monkeypatch):
    monkeypatch.setattr(startup_warm, "is_global_main_process", lambda: True)
    monkeypatch.setenv(startup_warm.COMPILE_REPORT_ENV, "0")  # a started warm would hook Triton for the whole session


def test_the_import_runs_off_the_calling_thread(monkeypatch):
    imported: list[int] = []
    monkeypatch.setattr(backends, "deep_ep", lambda: imported.append(threading.get_ident()))
    monkeypatch.setenv(startup_warm.DEEPEP_IMPORT_ENV, "1")
    warm = backends.prefetch_deep_ep()
    assert warm is not None and warm.join(timeout_s=10)
    assert imported and imported[0] != threading.get_ident()
    assert warm.failed == []


def test_the_switch_turns_the_prefetch_off(monkeypatch):
    monkeypatch.setattr(backends, "deep_ep", lambda: pytest.fail("imported with the switch off"))
    monkeypatch.delenv(startup_warm.DEEPEP_IMPORT_ENV, raising=False)
    assert backends.prefetch_deep_ep() is None
    monkeypatch.setenv(startup_warm.DEEPEP_IMPORT_ENV, "0")
    assert backends.prefetch_deep_ep() is None


def test_both_switches_off_start_no_thread_and_install_no_hook(monkeypatch):
    monkeypatch.setattr(backends, "deep_ep", lambda: pytest.fail("imported with the switch off"))
    monkeypatch.setattr(startup_warm, "_reporter", None)
    monkeypatch.delenv(startup_warm.DEEPEP_IMPORT_ENV, raising=False)
    monkeypatch.delenv(startup_warm.COMPILE_REPORT_ENV, raising=False)
    hooks = (triton.knobs.runtime.jit_cache_hook, triton.knobs.runtime.jit_post_compile_hook)
    running = threading.active_count()
    assert backends.prefetch_deep_ep() is None
    assert startup_warm.install_compile_report() is None
    assert threading.active_count() == running
    assert (triton.knobs.runtime.jit_cache_hook, triton.knobs.runtime.jit_post_compile_hook) == hooks


def test_a_failed_import_warns_in_the_thread_and_still_fails_loud_in_line(monkeypatch, caplog):
    monkeypatch.setenv(startup_warm.DEEPEP_IMPORT_ENV, "1")
    monkeypatch.setitem(__import__("sys").modules, "deep_ep", None)  # an import of it raises ImportError
    backends.deep_ep.cache_clear()
    with caplog.at_level(logging.WARNING):
        warm = backends.prefetch_deep_ep()
        assert warm is not None and warm.join(timeout_s=10)
    assert warm.failed == ["import deep_ep"]
    assert "import deep_ep failed (" in "\n".join(r.getMessage() for r in caplog.records)
    assert backends.deep_ep_available() is False  # the dispatcher then raises its install note, as before
    backends.deep_ep.cache_clear()


class _Stop(Exception):
    pass


@pytest.mark.parametrize(("has_ep_group", "started"), [(True, 1), (False, 0)])
def test_an_ep_load_starts_the_prefetch_first_and_a_dense_load_does_not(monkeypatch, has_ep_group, started):
    starts: list[str] = []
    monkeypatch.setattr(loader, "prefetch_deep_ep", lambda: starts.append("prefetch"))
    monkeypatch.setattr(loader, "agree_rank_uniform_env", lambda: None)
    monkeypatch.setattr(loader, "reject_unsupported_run", lambda *a, **k: starts.append("checked"))

    def stop(*args, **kwargs):
        raise _Stop

    monkeypatch.setattr(loader, "_resolve_run_config", stop)
    with pytest.raises(_Stop):
        loader.load_distributed_model("model", SimpleNamespace(has_ep_group=has_ep_group), trust_remote_code=False)
    assert starts.count("prefetch") == started
    assert starts[:2] == (["checked", "prefetch"] if has_ep_group else ["checked"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
