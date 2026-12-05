"""The cyclic collector's hold around the tokenizer load: restored by the last load out, frozen only after success."""

import gc
import threading
import types
import weakref

import pytest

from halo.data.preprocessed import prepare_dataset_tool
from halo.data.preprocessed.prepare_dataset_tool import _collector_paused
from tests.common.tiny_models import word_level_tokenizer


class _Cycle:
    def __init__(self):
        self.me = self


@pytest.fixture(autouse=True)
def collector(monkeypatch):
    """The collector as a test found it, and every freeze counted instead of applied unless a test lifts it."""
    enabled = gc.isenabled()
    gc.enable()
    monkeypatch.delenv("HALO_TOK_GC_FREEZE", raising=False)
    freezes = []
    monkeypatch.setattr(gc, "freeze", lambda: freezes.append(gc.isenabled()))
    yield freezes
    gc.unfreeze()
    if enabled:
        gc.enable()
    else:
        gc.disable()


def test_a_successful_load_restores_the_collector_and_freezes_once(collector):
    with _collector_paused():
        assert not gc.isenabled()
    assert gc.isenabled()
    assert collector == [False]  # frozen while the collector is still off, so no walk lands between


def test_a_failed_load_restores_the_collector_and_freezes_nothing(collector):
    with pytest.raises(RuntimeError):
        with _collector_paused():
            raise RuntimeError("the load failed")
    assert gc.isenabled()
    assert collector == []


def test_a_collector_that_was_off_stays_off(collector):
    gc.disable()
    with _collector_paused():
        with _collector_paused():
            pass
    assert not gc.isenabled()
    assert collector == [False]


def test_a_single_load_over_a_disabled_collector_leaves_it_disabled(collector):
    gc.disable()
    with _collector_paused():
        assert not gc.isenabled()
    assert not gc.isenabled()
    assert collector == [False]


def test_nested_loads_restore_the_collector_when_the_outer_one_exits(collector):
    with _collector_paused():
        with _collector_paused():
            pass
        assert not gc.isenabled()
        assert collector == []
    assert gc.isenabled()
    assert collector == [False]


def test_a_failed_inner_load_stops_the_freeze_of_its_outer_one(collector):
    with _collector_paused():
        with pytest.raises(RuntimeError):
            with _collector_paused():
                raise RuntimeError("the load failed")
        assert not gc.isenabled()
    assert gc.isenabled()
    assert collector == []


def test_overlapping_loads_restore_the_collector_when_the_last_one_exits(collector):
    entered, release = threading.Event(), threading.Event()

    def other():
        with _collector_paused():
            entered.set()
            assert release.wait(5)

    thread = threading.Thread(target=other)
    thread.start()
    assert entered.wait(5)
    with _collector_paused():
        assert not gc.isenabled()
    assert not gc.isenabled()  # the other load still holds it
    assert collector == []
    release.set()
    thread.join(5)
    assert gc.isenabled()
    assert collector == [False]


def test_the_switch_keeps_the_pause_and_drops_the_freeze(collector, monkeypatch):
    monkeypatch.setenv("HALO_TOK_GC_FREEZE", "0")
    with _collector_paused():
        assert not gc.isenabled()
    assert gc.isenabled()
    assert collector == []


def test_garbage_cycles_of_a_successful_load_are_freed_before_the_freeze(monkeypatch):
    monkeypatch.undo()  # the real freeze
    gc.unfreeze()
    with _collector_paused():
        dropped = weakref.ref(_Cycle())
        kept = _Cycle()
        assert dropped() is not None
    assert dropped() is None
    assert kept.me is kept
    assert gc.get_freeze_count() > 0


def test_garbage_cycles_of_a_failed_load_stay_collectible(collector):
    with pytest.raises(RuntimeError):
        with _collector_paused():
            dropped = weakref.ref(_Cycle())
            raise RuntimeError("the load failed")
    gc.collect()
    assert dropped() is None


def test_the_tokenizer_load_runs_under_the_hold(tmp_path, monkeypatch, collector):
    word_level_tokenizer(("hello", "world")).save_pretrained(str(tmp_path))
    config = types.SimpleNamespace(
        mode="chat", model_name_or_path=str(tmp_path), trust_remote_code=False,
        pad_token=None, eos_token=None, bos_token=None, chat_template=None,
    )  # fmt: skip
    from_pretrained, states = prepare_dataset_tool.AutoTokenizer.from_pretrained, []

    def record(*args, **kwargs):
        states.append(gc.isenabled())
        return from_pretrained(*args, **kwargs)

    monkeypatch.setattr(prepare_dataset_tool.AutoTokenizer, "from_pretrained", record)
    tokenizer = prepare_dataset_tool.load_tokenizer(config)
    assert tokenizer("hello world")["input_ids"]
    assert states == [False]
    assert gc.isenabled()
    assert collector == [False]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
