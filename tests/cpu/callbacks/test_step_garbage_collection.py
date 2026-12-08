"""The step loop's collector: frozen and off while a step runs, young generations collected at its end, back on after
training; the offline GRPO script registers it unless ``HALO_GC_FREEZE=0``."""

import ast
import gc
import weakref

import pytest

from halo.callbacks.step_garbage_collection import StepGarbageCollection
from tests.common.repo import REPO_ROOT


@pytest.fixture
def collector():
    """The process's collector as the test found it."""
    was_enabled = gc.isenabled()
    yield
    gc.unfreeze()
    (gc.enable if was_enabled else gc.disable)()


class _Cycle:
    def __init__(self):
        self.self = self


def test_the_collector_is_frozen_and_off_while_the_run_trains(collector):
    callback = StepGarbageCollection()
    callback.on_train_begin(None, None, None)
    assert not gc.isenabled()
    assert gc.get_freeze_count() > 0
    callback.on_train_end(None, None, None)
    assert gc.isenabled()


def test_a_cycle_made_in_a_step_goes_at_the_steps_end(collector):
    callback = StepGarbageCollection()
    callback.on_train_begin(None, None, None)
    dropped = weakref.ref(_Cycle())
    assert dropped() is not None, "premise: the collector is off, so the cycle outlives its last reference"
    callback.on_step_end(None, None, None)
    assert dropped() is None


def test_the_offline_script_registers_it_behind_its_switch():
    source = (REPO_ROOT / "scripts/training/grpo/offline.py").read_text()
    main = next(n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef) and n.name == "main")
    registered = [
        ast.unparse(node.test)
        for node in ast.walk(main)
        if isinstance(node, ast.If) and "callbacks.append(StepGarbageCollection())" in ast.unparse(node)
    ]
    assert registered == ["env_flag('HALO_GC_FREEZE', True)"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
