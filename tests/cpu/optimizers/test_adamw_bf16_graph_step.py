#!/usr/bin/env python
"""The AdamWBF16 launches a CUDA graph replays: fixed device tables per launch position, written by every step."""

import pytest
import torch

from halo.optimizers import adamw_bf16
from halo.optimizers.adamw_bf16 import (
    _ROW_SEED,
    AdamWBF16,
    _FixedTables,
    _launch_tables,
    _tensors_per_launch,
)
from tests.cpu.optimizers.test_adamw_bf16_fused_launch import _CudaParameter


class _Event:
    """A CUDA event whose copy is outstanding until the test completes it."""

    def __init__(self, *args, **kwargs):
        self.done = False
        self.syncs = 0

    def record(self, stream=None):
        self.done = False

    def query(self):
        return self.done

    def synchronize(self):
        self.syncs += 1
        self.done = True


@pytest.fixture
def replay(monkeypatch):
    """One launch per tensor, pinned and device tables on the host, the launches recorded in place of sent."""
    _tensors_per_launch.cache_clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    monkeypatch.setattr(torch.Tensor, "to", lambda self, *args, **kwargs: self)
    launches = []
    monkeypatch.setattr(
        adamw_bf16,
        "_launch_fused",
        lambda updates, index, hparams, *args: launches.append((updates[:], index, hparams)),
    )
    events = []
    monkeypatch.setattr(torch.cuda, "Event", lambda *args, **kwargs: events.append(_Event()) or events[-1])
    yield launches, events
    _tensors_per_launch.cache_clear()


def _optimizer(sizes):
    params = [_CudaParameter(torch.zeros(n, dtype=torch.bfloat16)) for n in sizes]
    named = [(f"w{i}", p) for i, p in enumerate(params)]
    return AdamWBF16(named, lr=1e-2), params


def _gradients(params):
    for p in params:
        p.grad = torch.ones_like(p)


def test_capture_step_writes_the_fixed_tables_and_launches(replay):
    """The step a graph captures hands every launch its position's device tables, and launches as before."""
    launches, events = replay
    optimizer, params = _optimizer([32, 33])
    optimizer.replay_launches(False)
    _gradients(params)
    optimizer.step()

    assert [len(update) for update, _, _ in launches] == [1, 1]
    assert events == [], "a capture queues no copy out of the pinned tables"
    assert [tables.replay_only for tables in optimizer._fixed_tables] == [False, False]
    for (updates, index, hparams), tables in zip(launches, optimizer._fixed_tables, strict=True):
        assert index is tables.index and hparams is tables.hparams
        fresh_index, fresh_hparams, _ = _launch_tables(updates)
        assert torch.equal(tables.pinned_index, fresh_index)
        assert torch.equal(tables.pinned_hparams, fresh_hparams)


def test_replayed_step_launches_nothing_and_writes_its_tables(replay):
    """Under replay the step runs its host work: seeds and scalars of its own step count, no launch."""
    launches, events = replay
    optimizer, params = _optimizer([32, 33])
    optimizer.replay_launches()
    _gradients(params)
    for step in range(1, 4):
        launches.clear()
        optimizer.step()
        assert launches == []
        for tables in optimizer._fixed_tables:
            if tables.copied is not None:
                assert tables.copied.syncs == 0, "a copy the stream has taken is not waited for"
                tables.copied.done = True

    tables = optimizer._fixed_tables
    assert [state["step"] for state in optimizer.state.values()] == [3, 3]
    assert len(events) == 2
    for position, (fixed, param) in enumerate(zip(tables, params, strict=True)):
        update = adamw_bf16._fused_update(param, f"w{position}", optimizer.state[param], optimizer.param_groups[0])
        fresh_index, fresh_hparams, _ = _launch_tables([update])
        assert torch.equal(fixed.hparams, fresh_hparams), "the device table holds step 3's scalars"
        assert fixed.index[int(_ROW_SEED), 0].item() == update.seed, "the device table holds step 3's seed"


def test_replay_then_eager_step_launches_the_next_step(replay):
    """Back to launching, the step after replays reads the step count the replays kept."""
    launches, _ = replay
    optimizer, params = _optimizer([32])
    _gradients(params)
    optimizer.replay_launches()
    optimizer.step()
    optimizer.replay_launches(False)
    optimizer.step()
    assert len(launches) == 1
    (updates, index, hparams), tables = launches[0], optimizer._fixed_tables[0]
    fresh_index, fresh_hparams, _ = _launch_tables(updates)
    assert index is tables.index and hparams is tables.hparams, "the launch reads the fixed device tables"
    assert torch.equal(tables.pinned_index, fresh_index) and torch.equal(tables.pinned_hparams, fresh_hparams)
    assert optimizer.state[params[0]]["step"] == 2


def test_a_step_with_fewer_launches_than_the_graph_holds_is_refused(replay):
    """A replayed step must step the same tensors in the same launches."""
    launches, _ = replay
    optimizer, params = _optimizer([32, 33])
    optimizer.replay_launches()
    _gradients(params)
    optimizer.step()
    params[1].grad = None
    with pytest.raises(RuntimeError, match="1 fused launches where a replayed step takes 2"):
        optimizer.step()


def test_pinned_tables_wait_for_their_unread_copy(replay):
    """The host rewrites a pinned table only once the stream has taken its last copy."""
    launches, events = replay
    optimizer, params = _optimizer([32])
    optimizer.replay_launches()
    _gradients(params)
    optimizer.step()
    event = optimizer._fixed_tables[0].copied
    assert event is not None and event.syncs == 0
    event.done = False
    optimizer.step()
    assert event.syncs == 1
    event.done = True
    optimizer.step()
    assert event.syncs == 1, "a completed copy is not waited for"


def test_fixed_tables_refuse_a_changed_shape(replay):
    """A launch whose tables changed shape would read past them."""
    tables = _FixedTables(torch.zeros(2, 2, dtype=torch.int64), torch.zeros(2, 8), torch.device("cpu"))
    with pytest.raises(ValueError, match="tables changed shape"):
        tables.write(torch.zeros(2, 3, dtype=torch.int64), torch.zeros(2, 8))
    with pytest.raises(ValueError, match="tables changed shape"):
        tables.write(torch.zeros(2, 2, dtype=torch.int64), torch.zeros(3, 8))


def test_an_eager_step_allocates_no_fixed_tables(replay):
    """Until a trainer hands the launches over, the step copies fresh pinned tables."""
    launches, events = replay
    optimizer, params = _optimizer([32])
    _gradients(params)
    optimizer.step()
    assert optimizer._fixed_tables is None and events == []
    assert len(launches) == 1


def test_fixed_tables_replay_through_the_replayed_launch(replay):
    """A graph holds the launches: a replayed step writes tables the captured launch reads when it runs."""
    launches, _ = replay
    optimizer, params = _optimizer([32])
    optimizer.replay_launches(False)
    _gradients(params)
    optimizer.step()
    captured = launches.pop()
    optimizer.replay_launches()
    optimizer.step()
    assert launches == []
    updates, index, hparams = captured
    assert index is optimizer._fixed_tables[0].index
    seed = adamw_bf16.sr_seed_pair(adamw_bf16._SR_KEY, 2, adamw_bf16.sr_param_index("w0"))[0]
    assert optimizer._fixed_tables[0].pinned_index[int(_ROW_SEED), 0].item() == seed


def test_model_zero_grad_leaves_fixed_grads(replay):
    """A graph replays writes into fixed grad storage, so a step must not free it."""
    optimizer, params = _optimizer([32])
    _gradients(params)
    optimizer.zero_grad(set_to_none=False)
    assert all(p.grad is not None for p in params)
    optimizer.zero_grad()
    assert all(p.grad is None for p in params)


def test_each_deferred_scale_lands_in_one_fixed_buffer(replay):
    """A graph captures the launch over the scale tensor's address, so that address never moves."""
    _, _ = replay
    optimizer, params = _optimizer([32])
    _gradients(params)
    scales = []
    for _ in range(3):
        scale = torch.tensor(0.5, dtype=torch.float32)
        scales.append(scale)
        optimizer.defer_grad_scale(scale)
        launched = optimizer._grad_scale
        assert torch.equal(launched, scale)
        assert launched is not scale
        assert launched is optimizer._grad_scale_buffer
