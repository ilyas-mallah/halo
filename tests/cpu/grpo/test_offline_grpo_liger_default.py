#!/usr/bin/env python
"""Offline GRPO takes a family's Liger roles by default where its YAML leaves Liger off: only on Hopper, only for a run
the unpadded step may take, role by role under the switches, and loudly either way."""

import logging
from types import SimpleNamespace

import pytest
from transformers import LlamaConfig, MuseGlimmerConfig

from halo.trainers.grpo.offline import liger_default
from halo.trainers.grpo.offline.liger_default import LIGER_DEFAULT_ENV, ROLE_ENVS, apply_offline_grpo_liger_default
from halo.trainers.grpo.offline.unpadded_rows import MIN_SHARE_ENV, UNPADDED_ENV, may_take_unpadded_step

ROLES = {"rms_norm": True, "swiglu": True, "rope": True}
PLAIN = SimpleNamespace(is_pp_mode=False, is_cp_mode=False)


@pytest.fixture
def run(monkeypatch):
    """A Hopper run of eight rows a batch on a family whose checkpoint config is ``fetched[0]``; ``fetched`` counts the
    checkpoint-config reads."""
    fetched = []

    def fetch(model_config, *, tag):
        fetched.append(tag)
        return fetch.config

    fetch.config = MuseGlimmerConfig()
    monkeypatch.setattr(liger_default, "fetch_checkpoint_config", fetch)
    monkeypatch.setattr(liger_default, "is_hopper_gpu", lambda: True)
    for env in (UNPADDED_ENV, MIN_SHARE_ENV, LIGER_DEFAULT_ENV, *ROLE_ENVS.values()):
        monkeypatch.delenv(env, raising=False)
    config = SimpleNamespace(use_liger_kernel=False, liger_kernel_config=None, per_device_train_batch_size=8)
    return SimpleNamespace(config=config, fetched=fetched, fetch=fetch, pc=PLAIN)


def _apply(run) -> None:
    apply_offline_grpo_liger_default(run.config, SimpleNamespace(), run.pc)


def test_a_glimmer_run_takes_the_three_roles_and_keeps_the_loss_eager(run, caplog):
    with caplog.at_level(logging.WARNING):
        _apply(run)
    assert run.config.use_liger_kernel is True
    assert run.config.liger_kernel_config == {"cross_entropy": False, **ROLES}
    (message,) = [r.getMessage() for r in caplog.records if "Liger roles ON" in r.getMessage()]
    assert "muse_glimmer" in message and LIGER_DEFAULT_ENV in message and "rms_norm, swiglu, rope" in message


def test_one_role_switch_turns_one_role_off(run, monkeypatch):
    for flag, env in ROLE_ENVS.items():
        monkeypatch.setenv(env, "0")
        run.config.use_liger_kernel, run.config.liger_kernel_config = False, None
        _apply(run)
        assert run.config.liger_kernel_config == {"cross_entropy": False, **ROLES, flag: False}
        monkeypatch.delenv(env)


@pytest.mark.parametrize("off_by", ["master", "all roles"])
def test_the_switches_leave_the_run_eager_and_say_so(run, monkeypatch, caplog, off_by):
    switches = [LIGER_DEFAULT_ENV] if off_by == "master" else list(ROLE_ENVS.values())
    for env in switches:
        monkeypatch.setenv(env, "0")
    with caplog.at_level(logging.WARNING):
        _apply(run)
    assert run.config.use_liger_kernel is False and run.config.liger_kernel_config is None
    assert any("Liger roles NOT applied to muse_glimmer" in r.getMessage() for r in caplog.records)


def test_a_run_off_hopper_stays_eager_and_says_so(run, monkeypatch, caplog):
    monkeypatch.setattr(liger_default, "is_hopper_gpu", lambda: False)
    with caplog.at_level(logging.WARNING):
        _apply(run)
    assert run.config.use_liger_kernel is False and run.config.liger_kernel_config is None
    assert any("enabled on Hopper only" in r.getMessage() for r in caplog.records)


def test_an_explicit_liger_key_wins(run):
    run.config.liger_kernel_config = {"rope": False}
    _apply(run)
    assert run.config.liger_kernel_config == {"cross_entropy": False, **ROLES, "rope": False}


def test_a_family_with_no_default_is_left_alone_and_silent(run, caplog):
    run.fetch.config = LlamaConfig()
    with caplog.at_level(logging.WARNING):
        _apply(run)
    assert run.config.use_liger_kernel is False and run.config.liger_kernel_config is None
    assert not caplog.records


@pytest.mark.parametrize(
    "refusal",
    ["yaml opts in", "batch of one", "padded toggle off", "context parallel", "pipeline parallel"],
)
def test_a_run_the_unpadded_step_cannot_take_is_not_touched_and_reads_no_config(run, monkeypatch, refusal):
    if refusal == "yaml opts in":
        run.config.use_liger_kernel = True
    elif refusal == "batch of one":
        run.config.per_device_train_batch_size = 1
    elif refusal == "padded toggle off":
        monkeypatch.setenv(UNPADDED_ENV, "0")
    else:
        run.pc = SimpleNamespace(is_pp_mode=refusal == "pipeline parallel", is_cp_mode=refusal == "context parallel")
    before = (run.config.use_liger_kernel, run.config.liger_kernel_config)
    _apply(run)
    assert (run.config.use_liger_kernel, run.config.liger_kernel_config) == before
    assert not run.fetched


def test_the_unpadded_gate_is_the_one_the_attention_default_reads(monkeypatch):
    monkeypatch.delenv(UNPADDED_ENV, raising=False)
    rows8, rows1 = SimpleNamespace(per_device_train_batch_size=8), SimpleNamespace(per_device_train_batch_size=1)
    assert may_take_unpadded_step(rows8, PLAIN)
    assert not may_take_unpadded_step(rows1, PLAIN)
    assert not may_take_unpadded_step(rows8, SimpleNamespace(is_pp_mode=True, is_cp_mode=False))
    monkeypatch.setenv(UNPADDED_ENV, "0")
    assert not may_take_unpadded_step(rows8, PLAIN)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
