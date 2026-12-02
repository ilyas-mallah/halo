"""The load probe is silent unless HALO_LOAD_PROBE=1, and then writes one json per rank with the seconds of each part."""

import json

import pytest

from halo.runtime import load_probe


@pytest.fixture(autouse=True)
def clean_probe():
    load_probe._seconds.clear()
    load_probe._calls.clear()
    load_probe._start.clear()
    yield
    load_probe._seconds.clear()
    load_probe._calls.clear()
    load_probe._start.clear()


def test_nothing_is_recorded_without_the_env(monkeypatch, tmp_path):
    monkeypatch.delenv("HALO_LOAD_PROBE", raising=False)
    monkeypatch.setenv("HALO_ARM_OUT", str(tmp_path))
    with load_probe.part("read"):
        pass
    load_probe.finish()
    assert not load_probe._seconds
    assert list(tmp_path.iterdir()) == []


def test_each_part_is_summed_and_the_split_is_written(monkeypatch, tmp_path):
    monkeypatch.setenv("HALO_LOAD_PROBE", "1")
    monkeypatch.setenv("HALO_ARM_OUT", str(tmp_path))
    monkeypatch.setenv("RANK", "3")
    for name in ("shell", "read", "read", "cast_assign"):
        with load_probe.part(name):
            pass
    load_probe.finish()
    record = json.loads((tmp_path / "load-rank3.json").read_text())
    assert record["rank"] == 3
    assert record["calls"] == {"shell": 1, "read": 2, "cast_assign": 1}
    assert set(record["seconds"]) == {"shell", "read", "cast_assign"}
    assert "minflt" in record["process"]
    assert not load_probe._start


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
