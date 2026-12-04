"""The launch table cache stages one pinned pair per launch group and refills it in place, so the step no longer
allocates a pinned block per group: 796 ``pin_memory`` calls and 12 to 13 ms of host time on the one-rank row. What a
refilled table holds is what a fresh build holds, or the kernel steps the wrong parameters."""

import pytest
import torch

from halo.optimizers import adamw_bf16
from halo.optimizers.adamw_bf16 import _fused_update, _launch_tables, _LaunchTableCache, _StagedTables

GROUP = {"lr": 1e-5, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.01}


class _Param:
    """A parameter with the three state tensors the table addresses, allocated once so a step's table is comparable."""

    def __init__(self, numel: int):
        self.p = torch.zeros(numel, dtype=torch.bfloat16)
        self.p.requires_grad_(True)
        self.p.grad = torch.zeros(numel, dtype=torch.bfloat16)
        self.exp_avg = torch.zeros(numel, dtype=torch.bfloat16)
        self.exp_avg_sq = torch.zeros(numel, dtype=torch.bfloat16)

    def update(self, name: str, step: int):
        return _fused_update(
            self.p, name, {"step": step, "exp_avg": self.exp_avg, "exp_avg_sq": self.exp_avg_sq}, GROUP
        )


class _CountingStage:
    """``_stage`` with its call count kept, and twins that are separate tensors as they are on CUDA."""

    def __init__(self):
        self.calls = 0

    def __call__(self, index, hparams, device):
        self.calls += 1
        return _StagedTables(index, hparams, index.clone(), hparams.clone(), _FakeEvent())


class _FakeEvent:
    """A stream event whose completion the test sets through ``_FakeEvent.complete``."""

    complete = True
    instances: list["_FakeEvent"] = []

    def __init__(self):
        self.records = 0
        self.synchronized = 0
        _FakeEvent.instances.append(self)

    def query(self) -> bool:
        return _FakeEvent.complete

    def synchronize(self) -> None:
        self.synchronized += 1

    def record(self, *args, **kwargs) -> None:
        self.records += 1


def test_a_group_keeps_one_pair_and_refills_it_to_the_fresh_build():
    param = _Param(8)
    cache = _LaunchTableCache()
    first_step = cache.tables([param.update("layer.0.weight", 1)])
    first_table = first_step[0].clone()  # the block is refilled in place, so the first step needs a copy to compare
    second_step = cache.tables([param.update("layer.0.weight", 2)])

    assert second_step[0] is first_step[0], "the index table moved, so the step allocates one per group again"
    assert second_step[1] is first_step[1], "the hparam table moved, so the step allocates one per group again"

    index, hparams, num_programs = _launch_tables([param.update("layer.0.weight", 2)])
    assert second_step[2] == num_programs
    assert torch.equal(second_step[0], index), "the refilled table is not what a fresh build holds"
    assert torch.equal(second_step[1], hparams), "the refilled hparams are not what a fresh build holds"
    assert not torch.equal(second_step[0], first_table), "the seed row did not move between steps"


def test_the_static_rows_hold_and_only_the_seed_row_moves():
    param = _Param(16)
    cache = _LaunchTableCache()
    first = cache.tables([param.update("layer.1.weight", 1)])[0].clone()
    second = cache.tables([param.update("layer.1.weight", 2)])[0].clone()

    static_rows = [0, 1, 3, 4, 5, 6]  # first program, element count, and the four role offsets
    assert torch.equal(second[static_rows], first[static_rows])
    assert not torch.equal(second[2], first[2]), "the seed row is the one row a step may not repeat"


def test_a_moved_state_tensor_rewrites_the_offsets():
    param = _Param(8)
    cache = _LaunchTableCache()
    first = cache.tables([param.update("layer.4.weight", 1)])[0]
    param.exp_avg = torch.zeros(8, dtype=torch.bfloat16)  # a reload, a reshard or a state swap moves the same shards
    second = cache.tables([param.update("layer.4.weight", 2)])[0]

    assert second is first
    assert torch.equal(second, _launch_tables([param.update("layer.4.weight", 2)])[0]), (
        "the reused table still addresses the moved moments"
    )


def test_two_groups_of_one_shape_keep_their_own_pair():
    left, right = _Param(8), _Param(16)
    cache = _LaunchTableCache()
    left_index, _, left_programs = cache.tables([left.update("left", 1)])
    right_index, _, right_programs = cache.tables([right.update("right", 1)])

    assert left_index is not right_index, "two groups share a table, so the second launch rewrites the first's"
    assert (int(left_index[1, 0]), int(right_index[1, 0])) == (8, 16)
    assert (left_programs, right_programs) == (1, 1)
    assert torch.equal(left_index, _launch_tables([left.update("left", 1)])[0])
    assert torch.equal(right_index, _launch_tables([right.update("right", 1)])[0])


def test_staging_runs_once_per_group_and_not_once_per_step(monkeypatch):
    stage = _CountingStage()
    monkeypatch.setattr(adamw_bf16, "_stage", stage)
    params = [_Param(8), _Param(8)]
    cache = _LaunchTableCache()

    for step in range(1, 6):
        for i, param in enumerate(params):
            cache.tables([param.update(f"layer.{i}.weight", step)])

    assert stage.calls == 2, f"{stage.calls} staging calls for two groups over five steps"


def test_a_refill_waits_only_while_its_own_copy_is_outstanding(monkeypatch):
    _FakeEvent.complete = True
    _FakeEvent.instances.clear()
    monkeypatch.setattr(adamw_bf16, "_stage", _CountingStage())
    param = _Param(8)
    cache = _LaunchTableCache()

    cache.tables([param.update("layer.2.weight", 1)])
    event = _FakeEvent.instances[0]
    assert (event.records, event.synchronized) == (0, 0), "the first step staged a fresh block, nothing to wait for"

    _FakeEvent.complete = False
    cache.tables([param.update("layer.2.weight", 2)])
    assert event.synchronized == 1, "the refill wrote a block a queued copy had not read yet"
    assert event.records == 1, "the refill left no record, so the next step cannot tell when its copy has run"

    _FakeEvent.complete = True
    cache.tables([param.update("layer.2.weight", 3)])
    assert event.synchronized == 1, "a completed copy still stalled the refill"
    assert event.records == 2


def test_a_churning_parameter_list_cannot_grow_the_cache_without_bound(monkeypatch):
    monkeypatch.setattr(adamw_bf16, "_MAX_STAGED_TABLES", 2)
    cache = _LaunchTableCache()
    params = [_Param(8) for _ in range(3)]

    first = cache.tables([params[0].update("layer.3.weight", 1)])[0]
    for i, param in enumerate(params[1:], start=1):
        cache.tables([param.update(f"layer.{i}.weight", 1)])

    assert len(cache._tables) <= 2
    again = cache.tables([params[0].update("layer.3.weight", 1)])[0]
    assert again is not first, "the dropped group was still cached"


@pytest.mark.parametrize("group_size", [1, 4])
def test_a_group_stages_one_pair_whatever_its_tensor_count(group_size):
    params = [_Param(8) for _ in range(group_size)]
    updates = [param.update(f"layer.{i}.weight", 1) for i, param in enumerate(params)]
    cache = _LaunchTableCache()
    index, hparams, _ = cache.tables(updates)

    assert index.shape == (7, group_size)
    assert hparams.shape == (8, group_size)
    refilled = cache.tables([param.update(f"layer.{i}.weight", 2) for i, param in enumerate(params)])
    assert refilled[0] is index and refilled[1] is hparams
    fresh = _launch_tables([param.update(f"layer.{i}.weight", 2) for i, param in enumerate(params)])[0]
    assert torch.equal(refilled[0], fresh)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
