#!/usr/bin/env python
"""The token-count aware SM pin: the estimator's count is one static number, so the pin only follows the step when
``HALO_DEEPEP_NUM_SMS_TOKENS_PER_SM`` sizes it from the capacity the forward resolved. Ranks must land on one pin, so
the pin reads the all-reduced capacity and never this rank's own row count.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest

from halo.distributed.expert_parallel.deepep import backends as backends_mod
from halo.distributed.expert_parallel.deepep import settings as settings_mod
from halo.distributed.expert_parallel.deepep.sms import DEFAULT_MIN_NUM_SMS, pin_num_sms

_THEORETICAL = 96


class _Buffer:
    """DeepEP's estimator: a static count from the expert count and the top-k, or a zero division on some
    cross-NVLink-domain Blackwell topologies."""

    def __init__(self, theoretical: int = _THEORETICAL, divide_by_zero: bool = False) -> None:
        self.theoretical = theoretical
        self.divide_by_zero = divide_by_zero

    def get_theoretical_num_sms(self, num_experts: int, num_topk: int) -> int:
        assert (num_experts, num_topk) == (128, 6)
        if self.divide_by_zero:
            raise ZeroDivisionError
        return self.theoretical


def _backend(rows: int, buffer: _Buffer | None = None) -> SimpleNamespace:
    """The three attributes the resolver reads, so no buffer, arena or process group is built."""
    return SimpleNamespace(
        buffer=buffer or _Buffer(),
        _d=SimpleNamespace(num_experts=128, num_topk=6),
        _arena=SimpleNamespace(capacity=rows),
        _num_topk=6,
        _resolved_num_sms=0,
    )


@pytest.fixture(autouse=True)
def _clean_knobs():
    """The two knobs are read through the module, so a test sets them there and this puts them back."""
    backends_mod.DEEPEP_NUM_SMS = 0
    backends_mod.DEEPEP_NUM_SMS_TOKENS_PER_SM = 0
    yield
    backends_mod.DEEPEP_NUM_SMS = 0
    backends_mod.DEEPEP_NUM_SMS_TOKENS_PER_SM = 0


def _resolve(rows: int, tokens_per_sm: int, buffer: _Buffer | None = None) -> int:
    backends_mod.DEEPEP_NUM_SMS_TOKENS_PER_SM = tokens_per_sm
    return backends_mod._ElasticBackend._resolve_num_sms(_backend(rows, buffer), 6, rows)


def test_off_is_the_estimator_count_at_every_step_size() -> None:
    """The shipped behaviour: a 1k and a 32k step take the same static count."""
    assert _resolve(1024, 0) == _THEORETICAL
    assert _resolve(32768, 0) == _THEORETICAL


def test_pin_follows_the_rows_within_the_estimator_count() -> None:
    """One SM per 64 rows, between the 8 SM floor and the estimator's 96."""
    for rows, expected in ((0, DEFAULT_MIN_NUM_SMS), (256, DEFAULT_MIN_NUM_SMS), (1024, 16), (2048, 32), (6144, 96)):
        assert pin_num_sms(_THEORETICAL, rows, 64) == expected, rows


def test_more_rows_never_take_a_smaller_pin() -> None:
    """The capacity is the step's padded high-water mark, so a surplus of rows only ever raises the pin."""
    assert pin_num_sms(_THEORETICAL, 3000, 64) > pin_num_sms(_THEORETICAL, 2048, 64)
    assert pin_num_sms(_THEORETICAL, 4096, 64) == 64


def test_pin_never_leaves_the_floor_or_the_estimator() -> None:
    for rows in (0, 8, 64, 1 << 20):
        assert DEFAULT_MIN_NUM_SMS <= pin_num_sms(_THEORETICAL, rows, 64) <= _THEORETICAL
    # A card whose estimator count is under the floor keeps the estimator count, never the floor.
    assert pin_num_sms(4, 65536, 64) == 4


def test_an_explicit_pin_wins_over_the_token_count() -> None:
    """`HALO_DEEPEP_NUM_SMS` is the operator's number, so the token rule never overrides it."""
    backends_mod.DEEPEP_NUM_SMS = 8
    assert _resolve(1024, 64) == 8


def test_the_pin_is_read_from_the_reduced_capacity() -> None:
    """The resolver takes the forward's capacity and not a per-rank row count, so two ranks holding different
    numbers of rows still dispatch with one pin."""
    assert list(inspect.signature(backends_mod._ElasticBackend._resolve_num_sms).parameters) == [
        "self",
        "num_topk",
        "rows",
    ]
    assert {_resolve(1024, 64) for _ in range(3)} == {16}


def test_a_zero_division_topology_still_takes_the_token_rule() -> None:
    """The inter-node fallback is a count like any other, so the pin scales it too and stops at it."""
    fallback = settings_mod.DEEPEP_DEFAULT_INTERNODE_NUM_SMS
    assert _resolve(1024, 64, _Buffer(divide_by_zero=True)) == 16
    assert _resolve(1 << 20, 64, _Buffer(divide_by_zero=True)) == fallback


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
