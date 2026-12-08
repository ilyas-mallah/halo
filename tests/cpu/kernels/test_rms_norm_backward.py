#!/usr/bin/env python
"""Liger's RMSNorm backward on a schedule that fills the GPU (``halo/kernels/rms_norm_backward.py``): its kernels
against Liger's own under Triton's interpreter, the schedule it picks, the calls it hands back to Liger, and the
mirrors of Liger's launch rules."""

import inspect
from types import SimpleNamespace

import pytest
import torch
from liger_kernel.ops import rms_norm as liger_rms_norm
from transformers import Qwen3Config

from halo.kernels import rms_norm_backward as ours
from halo.model_loading.liger.dispatch import sanitize_liger_config
from tests.common.repo import probe_findings

_MARKER = "RMS_NORM_BACKWARD_FINDINGS:"
# Every launch knob the kernels carry: pipeline depth through the async-copy path, the dW tile's shape, a grid that
# leaves programs without rows.
_SETTINGS = {
    "defaults": "",
    "pipelined": "ours._ROW_STAGES = 3\nours._BLOCK_STAGES = 3\n",
    "many_programs": (
        "ours._ROW_PROGRAMS_PER_SM = 64\nours._ROW_PROGRAMS_MIN_ROWS = 1\nours._BLOCK_PROGRAMS_PER_SM = 64\n"
    ),
}
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from transformers import Qwen3Config

from halo.kernels import rms_norm_backward as ours
from halo.model_loading.liger.dispatch import sanitize_liger_config
{setup}from tests.common import rms_norm_backward_reference as reference
print({marker!r} + "|".join(reference.{check}()))
"""


@pytest.mark.parametrize("setting", _SETTINGS)
def test_dx_matches_liger_bit_for_bit_and_dw_within_a_rounding_step(setting):
    probe = _PROBE.format(setup=_SETTINGS[setting], marker=_MARKER, check="mismatches")
    assert probe_findings(probe, _MARKER) == []


def test_the_comparisons_flag_what_they_exist_to_flag():
    probe = _PROBE.format(setup="", marker=_MARKER, check="control_findings")
    assert probe_findings(probe, _MARKER) == []


@pytest.mark.parametrize("sm_count", [1, 132])
@pytest.mark.parametrize("n_rows", [0, 1, 3, 4, 5, 7, 9, 1000, 16384, 131072, 524288])
def test_the_schedules_cover_every_row_with_no_program_starved(n_rows, sm_count):
    programs, rows_per_program, _ = ours.resolve_row_schedule(n_rows, sm_count)
    assert 1 <= programs <= sm_count * ours._ROW_PROGRAMS_PER_SM
    assert programs * rows_per_program >= n_rows
    assert (programs - 1) * rows_per_program < max(n_rows, 1), "a whole program past the last row"
    if programs > 1:
        assert rows_per_program >= ours._ROW_PROGRAMS_MIN_ROWS

    block_programs = ours.resolve_block_programs(n_rows, sm_count)
    assert 1 <= block_programs <= sm_count * ours._BLOCK_PROGRAMS_PER_SM
    assert (block_programs - 1) * ours._BLOCK_ROWS < max(n_rows, 1), "a block program with no tile"


def test_the_schedules_scale_with_the_gpu_and_stop_at_the_rows_there_are():
    assert ours.resolve_row_schedule(10**6, 132).programs == 132 * ours._ROW_PROGRAMS_PER_SM
    assert ours.resolve_row_schedule(10**6, 78).programs == 78 * ours._ROW_PROGRAMS_PER_SM
    assert ours.resolve_row_schedule(ours._ROW_PROGRAMS_MIN_ROWS, 132)[:2] == (1, ours._ROW_PROGRAMS_MIN_ROWS)
    assert ours.resolve_block_programs(10**7, 132) == 132 * ours._BLOCK_PROGRAMS_PER_SM
    assert ours.resolve_block_programs(ours._BLOCK_ROWS, 132) == 1


def test_the_mirrored_launch_rules_are_ligers():
    assert liger_rms_norm._str_to_casting_mode["llama"] == ours._LLAMA_CASTING_MODE
    source = inspect.getsource(liger_rms_norm.rms_norm_backward)
    assert f"BLOCK_SIZE > {ours._BLOCK_KERNEL_MAX_COLS} or n_rows < 4096 * 8" in source
    assert ours._BLOCK_KERNEL_MIN_ROWS == 4096 * 8
    assert f"BLOCK_ROW = {ours._BLOCK_ROWS}" in source


def _args(**overrides):
    """What ``LigerRMSNormFunction.backward`` passes, as plain namespaces: ``_supports_call`` reads attributes only."""
    stand_in = lambda dtype=torch.bfloat16, cuda=True, shape=(8, 64), stride=1: SimpleNamespace(  # noqa: E731
        is_cuda=cuda, dtype=dtype, shape=shape, stride=lambda dim: stride
    )
    args = {
        "dY": stand_in(),
        "X": stand_in(),
        "W": stand_in(shape=(64,)),
        "RSTD": stand_in(dtype=torch.float32, shape=(8,)),
        "casting_mode": ours._LLAMA_CASTING_MODE,
        "block_size": 64,
    }
    return {**args, **overrides}


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({}, True),
        ({"dY": SimpleNamespace(is_cuda=False, dtype=torch.bfloat16, shape=(8, 64), stride=lambda dim: 1)}, False),
        ({"W": None}, False),
        ({"casting_mode": ours._LLAMA_CASTING_MODE + 1}, False),
        ({"block_size": 32}, False),
        ({"dY": SimpleNamespace(is_cuda=True, dtype=torch.float64, shape=(8, 64), stride=lambda dim: 1)}, False),
        ({"X": SimpleNamespace(is_cuda=True, dtype=torch.float64, shape=(8, 64), stride=lambda dim: 1)}, False),
        ({"RSTD": SimpleNamespace(is_cuda=True, dtype=torch.float32, shape=(8,), stride=lambda dim: 2)}, False),
    ],
)
def test_the_kernels_take_only_what_they_reproduce(change, expected):
    assert ours._supports_call(**_args(**change)) is expected


def test_a_call_the_kernels_do_not_take_runs_ligers_function(monkeypatch):
    seen = {}

    def fake(*args, **kwargs):
        seen["call"] = (args, kwargs)
        return "dx", "dw"

    monkeypatch.setattr(ours, "_liger_backward", fake)
    cpu = torch.zeros(4, 8)
    weight = torch.zeros(8)
    result = ours.rms_norm_backward(cpu, cpu, weight, torch.zeros(4), 0.0, 0, 8, 4, True, None, needs_dw=False)
    assert result == ("dx", "dw")
    args, kwargs = seen["call"]
    assert args[:3] == (cpu, cpu, weight) and args[8:10] == (True, None)
    assert kwargs == ({"needs_dw": False} if ours._LIGER_TAKES_NEEDS_DW else {})


def test_the_patch_binds_ligers_backward_once_and_honours_the_off_switch(monkeypatch):
    original = ours._liger_backward
    monkeypatch.setattr(liger_rms_norm, "rms_norm_backward", original)
    monkeypatch.setenv("HALO_RMS_NORM_BACKWARD", "0")
    ours.patch_liger_rms_norm_backward()
    assert liger_rms_norm.rms_norm_backward is original

    monkeypatch.delenv("HALO_RMS_NORM_BACKWARD")
    ours.patch_liger_rms_norm_backward()
    ours.patch_liger_rms_norm_backward()
    assert liger_rms_norm.rms_norm_backward is ours.rms_norm_backward


def test_both_liger_application_sites_bind_the_backward(monkeypatch):
    monkeypatch.setattr(liger_rms_norm, "rms_norm_backward", ours._liger_backward)
    monkeypatch.delenv("HALO_RMS_NORM_BACKWARD", raising=False)
    sanitize_liger_config({}, needs_ep_layers=False, model_config=Qwen3Config())
    assert liger_rms_norm.rms_norm_backward is ours.rms_norm_backward


def test_the_patch_refuses_to_stack_on_another_patch(monkeypatch):
    monkeypatch.setattr(liger_rms_norm, "rms_norm_backward", lambda *args, **kwargs: None)
    with pytest.raises(RuntimeError, match="replaced by another patch"):
        ours.patch_liger_rms_norm_backward()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
