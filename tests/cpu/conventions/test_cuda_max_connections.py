"""``HALO_CUDA_MAX_CONNECTIONS``: the driver's connection count for the head's side alone, set before CUDA initializes.

The call sits in ``halo/__init__.py``, which the base side's export never runs, so one launch string carries the switch
to both sides and only the head acts on it. The cases hold the value that lands, that nothing in the import graph of
the trainer touches CUDA before it, and that every other spelling leaves the image's value.
"""

import logging
import os
import subprocess
import sys

import pytest
import torch

from halo.distributed.rank_uniform_env import rank_uniform_settings
from halo.env import (
    MAX_CONNECTIONS_ENV,
    MAX_CONNECTIONS_SWITCH,
    apply_max_connections,
    requested_max_connections,
)
from tests.common.repo import REPO_ROOT

# What a rank imports before its first CUDA call: torch first (``scripts/training/sft.py`` imports ``trl`` ahead of
# halo), then the trainer's import graph. Every probe of the device count made on the way must already see the value.
_PROBE = """
import os
import torch
seen = []
original = torch._C._cuda_getDeviceCount
def probe(*args, **kwargs):
    seen.append(os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS"))
    return original(*args, **kwargs)
torch._C._cuda_getDeviceCount = probe
init = torch.cuda._lazy_init
def lazy(*args, **kwargs):
    seen.append(os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS"))
    return init(*args, **kwargs)
torch.cuda._lazy_init = lazy
import halo.trainers.distributed_trainer
print("RESULT", os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS"), torch.cuda.is_initialized(), sorted(set(map(str, seen))))
"""


def _fresh(**env) -> str:
    environment = {key: value for key, value in os.environ.items() if not key.startswith(("HALO_CUDA", "CUDA_DEVICE"))}
    environment.update({"PYTHONPATH": str(REPO_ROOT), **env})
    done = subprocess.run(
        [sys.executable, "-c", _PROBE], cwd=REPO_ROOT, env=environment, capture_output=True, text=True, check=True
    )
    return next(line for line in done.stdout.splitlines() if line.startswith("RESULT")).removeprefix("RESULT ")


def test_a_fresh_interpreter_sees_the_value_before_any_cuda_call():
    result = _fresh(HALO_CUDA_MAX_CONNECTIONS="8", CUDA_DEVICE_MAX_CONNECTIONS="1")
    assert result.startswith("8 False"), result
    assert "'1'" not in result and "None" not in result, f"a CUDA probe ran before the write: {result}"


def test_a_fresh_interpreter_without_the_switch_keeps_the_images_value():
    assert _fresh(CUDA_DEVICE_MAX_CONNECTIONS="1").startswith("1 False")
    assert _fresh().startswith("None False"), "the hook wrote a value with its switch unset"


@pytest.mark.parametrize("raw", ["", "  ", "abc", "8.5", "0", "-1", "33"])
def test_an_unusable_value_is_ignored(monkeypatch, raw):
    monkeypatch.setenv(MAX_CONNECTIONS_SWITCH, raw)
    monkeypatch.setenv(MAX_CONNECTIONS_ENV, "1")
    assert requested_max_connections() is None
    assert apply_max_connections() is None
    assert os.environ[MAX_CONNECTIONS_ENV] == "1"


def test_a_malformed_value_warns_once(monkeypatch, caplog):
    monkeypatch.setenv(MAX_CONNECTIONS_SWITCH, "many")
    monkeypatch.setattr("halo.env._warned_flags", set())
    with caplog.at_level(logging.WARNING, logger="halo.env"):
        requested_max_connections()
        requested_max_connections()
    assert len([r for r in caplog.records if MAX_CONNECTIONS_SWITCH in r.getMessage()]) == 1


@pytest.mark.parametrize("raw,expected", [("1", 1), ("8", 8), (" 16 ", 16), ("32", 32)])
def test_a_valid_value_is_written(monkeypatch, raw, expected):
    monkeypatch.setenv(MAX_CONNECTIONS_SWITCH, raw)
    monkeypatch.setenv(MAX_CONNECTIONS_ENV, "1")
    assert apply_max_connections() == expected
    assert os.environ[MAX_CONNECTIONS_ENV] == str(expected)


def test_unset_writes_nothing(monkeypatch):
    monkeypatch.delenv(MAX_CONNECTIONS_SWITCH, raising=False)
    monkeypatch.delenv(MAX_CONNECTIONS_ENV, raising=False)
    assert apply_max_connections() is None
    assert MAX_CONNECTIONS_ENV not in os.environ


def test_a_write_after_cuda_initialized_is_refused(monkeypatch, caplog):
    monkeypatch.setenv(MAX_CONNECTIONS_SWITCH, "8")
    monkeypatch.setenv(MAX_CONNECTIONS_ENV, "1")
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    with caplog.at_level(logging.WARNING, logger="halo.env"):
        assert apply_max_connections() is None
    assert os.environ[MAX_CONNECTIONS_ENV] == "1"
    assert any("after CUDA was initialized" in r.getMessage() for r in caplog.records)


def test_the_switch_is_a_rank_uniform_setting(monkeypatch):
    monkeypatch.setenv(MAX_CONNECTIONS_SWITCH, "8")
    assert rank_uniform_settings()["HALO_CUDA_MAX_CONNECTIONS"] == 8
    monkeypatch.setenv(MAX_CONNECTIONS_SWITCH, "x")
    assert rank_uniform_settings()["HALO_CUDA_MAX_CONNECTIONS"] is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
