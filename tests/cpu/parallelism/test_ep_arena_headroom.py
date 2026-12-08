#!/usr/bin/env python
"""The elastic DeepEP arena is built and grown with headroom, held to the limits the dispatch check enforces, so a
rising high-water mark rebuilds it a few times per run instead of on every step that sets a new maximum."""

import math
from types import SimpleNamespace

import pytest

from halo.distributed.expert_parallel.deepep import backends as backends_mod
from halo.distributed.expert_parallel.deepep import capacity as capacity_mod
from halo.distributed.expert_parallel.deepep.backends import _ElasticBackend
from halo.distributed.expert_parallel.deepep.capacity import (
    ARENA_HEADROOM,
    EP_CAPACITY_ALIGN,
    aligned_dispatch_ceiling,
    arena_capacity,
    arena_headroom,
    capacity_scope,
    ep_dispatch_capacity,
    max_dispatch_capacity,
    reject_oversized_dispatch,
    set_arena_headroom_default,
)
from halo.distributed.rank_uniform_env import rank_uniform_settings

# Qwen3.5-35B-A3B wire shape; the logged grow sequence of a batch-32 run on it.
HIDDEN, TOP_K = 2048, 8
LOGGED_GROWS = (36096, 37120, 37632)


def _capacity(needed: int, *, spans_domains: bool = False) -> int:
    return arena_capacity(needed, spans_domains=spans_domains)


@pytest.mark.parametrize("needed", [256, 1280, 4608, 9216, 36096])
def test_headroom_is_the_factor_rounded_up_to_the_alignment(needed):
    got = _capacity(needed)
    assert got % EP_CAPACITY_ALIGN == 0
    assert needed * ARENA_HEADROOM <= got < needed * ARENA_HEADROOM + EP_CAPACITY_ALIGN
    assert got > needed


@pytest.mark.parametrize("needed", [30000, 1_000_000])
def test_headroom_within_a_domain_is_not_clamped(needed):
    """Only the Gin ceiling bounds an arena; a single-domain dispatch has none, however many tokens it carries."""
    assert max_dispatch_capacity(spans_domains=False) is None
    assert _capacity(needed) == ep_dispatch_capacity(math.ceil(needed * ARENA_HEADROOM)) > needed


def test_the_gin_ceiling_clamps_across_domains_only(monkeypatch):
    monkeypatch.setattr(capacity_mod, "GIN_MAX_TOKENS_PER_RANK", 8192)
    assert _capacity(8192, spans_domains=True) == 8192
    assert _capacity(6144, spans_domains=True) == 8192
    assert _capacity(4096, spans_domains=True) == 6144
    assert _capacity(8192, spans_domains=False) == 12288
    monkeypatch.setattr(capacity_mod, "GIN_MAX_TOKENS_PER_RANK", 0)
    assert _capacity(8192, spans_domains=True) == 12288, "0 disables the ceiling, as for the dispatch check"


@pytest.mark.parametrize("spans_domains", [False, True])
@pytest.mark.parametrize("needed", [256, 3840, 7424, 9216])
def test_headroom_never_exceeds_what_the_dispatch_check_allows(needed, spans_domains):
    limit = max_dispatch_capacity(spans_domains=spans_domains)
    if limit is not None and needed > limit:
        with pytest.raises(ValueError):
            reject_oversized_dispatch(needed, spans_domains=spans_domains)
        return
    reject_oversized_dispatch(arena_capacity(needed, spans_domains=spans_domains), spans_domains=spans_domains)


def test_the_aligned_ceiling_is_the_gin_limit_rounded_down_to_the_block():
    limit = max_dispatch_capacity(spans_domains=True)
    ceiling = aligned_dispatch_ceiling(spans_domains=True)
    assert ceiling % EP_CAPACITY_ALIGN == 0 and limit - EP_CAPACITY_ALIGN < ceiling <= limit
    reject_oversized_dispatch(ceiling, spans_domains=True)
    assert aligned_dispatch_ceiling(spans_domains=False) is None


class _Buffer:
    built: list = []

    def __init__(self, group, *, num_max_tokens_per_rank: int, **kwargs):
        self.capacity = num_max_tokens_per_rank
        _Buffer.built.append(num_max_tokens_per_rank)

    def get_theoretical_num_sms(self, num_experts, num_topk):
        return 24


@pytest.fixture
def backend(monkeypatch):
    _Buffer.built = []
    monkeypatch.setattr(backends_mod, "deep_ep", lambda: SimpleNamespace(ElasticBuffer=_Buffer))
    monkeypatch.setattr(backends_mod._Arena, "_registry", {})
    monkeypatch.setattr(backends_mod, "EP_CAPACITY_DEDUP", True)
    monkeypatch.setattr(backends_mod, "has_process_group", lambda: False)
    monkeypatch.setattr(backends_mod, "_deepep_env_configured", True)
    dispatcher = SimpleNamespace(
        hidden_dim=HIDDEN,
        dispatch_group=object(),
        spans_domains=False,
        ep_size=8,
        num_experts=256,
        ep_config=SimpleNamespace(expert_tp_size=1),
    )
    return _ElasticBackend(dispatcher)


def _replay(backend, needs) -> None:
    """One forward per entry: the first layer's all-reduce result, then the arena."""
    for needed in needs:
        capacity_scope.bump()
        capacity_scope.store(backend._d.dispatch_group, id(backend._d.dispatch_group), TOP_K, needed)
        backend.ensure(needed, TOP_K, deterministic=False)


def test_the_logged_grow_sequence_builds_the_arena_once(backend):
    _replay(backend, LOGGED_GROWS)
    assert _Buffer.built == [arena_capacity(LOGGED_GROWS[0], spans_domains=False)]
    assert max(LOGGED_GROWS) <= backend._arena.capacity


def test_a_batch_past_the_headroom_grows_it_once_more(backend):
    _replay(backend, (LOGGED_GROWS[0], 60000))
    assert len(_Buffer.built) == 2 and _Buffer.built[1] >= 60000


def test_exact_fit_regrows_on_the_logged_sequence(backend, monkeypatch):
    """Negative control: without headroom the same sequence rebuilds the arena at every new high-water mark."""
    monkeypatch.setattr(backends_mod, "arena_capacity", lambda needed, **wire: needed)
    _replay(backend, LOGGED_GROWS)
    assert _Buffer.built == list(LOGGED_GROWS)


def test_a_forward_past_the_gin_ceiling_is_refused_before_an_arena_is_built(backend):
    """A forward that carries more tokens than the Gin ceiling has no arena that holds it inside the validated limit, so
    ``ensure`` refuses it instead of building a dispatch that wedges in transit."""
    backend._d.spans_domains = True
    limit = max_dispatch_capacity(spans_domains=True)
    with pytest.raises(ValueError, match="proxy-GIN ceiling"):
        _replay(backend, (limit + EP_CAPACITY_ALIGN,))
    assert _Buffer.built == []
    _replay(backend, (limit,))
    assert _Buffer.built == [limit]


@pytest.fixture(autouse=True)
def unset_headroom(monkeypatch):
    """No override in the environment and the module default as the toolkit ships it, whatever an SMPO trainer built
    earlier in the process set."""
    monkeypatch.delenv("HALO_DEEPEP_ARENA_HEADROOM", raising=False)
    monkeypatch.setattr(capacity_mod, "_default_arena_headroom", ARENA_HEADROOM)


def test_the_headroom_is_one_and_a_half_unless_set(unset_headroom, monkeypatch):
    assert ARENA_HEADROOM == 1.5 and arena_headroom() == 1.5
    assert _capacity(4608) == 6912
    monkeypatch.setenv("HALO_DEEPEP_ARENA_HEADROOM", "")
    assert arena_headroom() == 1.5


def test_a_trainer_default_applies_until_the_environment_overrides_it(unset_headroom, monkeypatch):
    set_arena_headroom_default(3.0)
    assert arena_headroom() == 3.0 and _capacity(4608) == 13824
    monkeypatch.setenv("HALO_DEEPEP_ARENA_HEADROOM", "2")
    assert arena_headroom() == 2.0 and _capacity(4608) == 9216


@pytest.mark.parametrize("bad", ["0", "-1", "fast"])
def test_a_headroom_that_is_not_positive_falls_back_to_the_default(unset_headroom, monkeypatch, bad):
    monkeypatch.setenv("HALO_DEEPEP_ARENA_HEADROOM", bad)
    assert arena_headroom() == 1.5


def test_the_headroom_is_one_of_the_rank_uniform_settings(unset_headroom, monkeypatch):
    assert rank_uniform_settings()["HALO_DEEPEP_ARENA_HEADROOM"] == 1.5
    monkeypatch.setenv("HALO_DEEPEP_ARENA_HEADROOM", "3")
    assert rank_uniform_settings()["HALO_DEEPEP_ARENA_HEADROOM"] == 3.0


# Per-forward capacities of two logged runs of the Nemotron-H 4096 x 4 row, with and without rank balance: the first
# dispatch of each run and the grows its log shows (balance 6912 -> 11520 at step 59, control 10752 -> 16640 at step
# 91), as the capacity needed.
BALANCE_NEEDS = (4608, 5632, 7680)
CONTROL_NEEDS = (7168, 9216, 11008)


@pytest.mark.parametrize(
    ("needs", "default_builds"), [(BALANCE_NEEDS, [6912, 11520]), (CONTROL_NEEDS, [10752, 16640])]
)
def test_the_logged_regrows_are_one_build_with_the_smpo_headroom(backend, unset_headroom, needs, default_builds):
    _replay(backend, needs)
    assert _Buffer.built == default_builds, "the 1.5 default regrows mid-run, as the logs show"
    _Buffer.built.clear()
    backend._arena.release(free_buffer=True)
    backend._arena = None
    backend._num_topk = 0
    set_arena_headroom_default(3.0)
    _replay(backend, needs)
    assert _Buffer.built == [ep_dispatch_capacity(math.ceil(needs[0] * 3.0))]
    assert max(needs) <= backend._arena.capacity


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
