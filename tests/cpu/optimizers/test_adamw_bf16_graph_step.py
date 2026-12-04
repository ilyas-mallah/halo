#!/usr/bin/env python
"""The AdamWBF16 step a CUDA graph holds: launches captured over one table buffer per kind, each replay's seeds and
scalars staged at the step about to run, and the host bookkeeping a replayed step keeps."""

import pytest
import torch

from halo.optimizers import adamw_bf16
from halo.optimizers.adamw_bf16 import (
    _DIVISIBILITY,
    AdamWBF16,
    _fused_update,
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
def graph(request, monkeypatch):
    """The device's launch width (sm90 by default), tables on the host, launches recorded in place of sent."""
    major_minor = getattr(request, "param", (9, 0))
    _tensors_per_launch.cache_clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: major_minor)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self.clone())
    launches = []
    monkeypatch.setattr(
        adamw_bf16,
        "_launch_fused",
        lambda updates, index, hparams, num_programs, scale, skip, width: launches.append(
            (updates[:], index, hparams, num_programs, scale, skip)
        ),
    )
    events = []
    monkeypatch.setattr(torch.cuda, "Event", lambda *args, **kwargs: events.append(_Event()) or events[-1])
    yield launches, events
    _tensors_per_launch.cache_clear()


def _optimizer(sizes, steps=1):
    """``steps`` eager steps taken, so every parameter holds state, as at a capture."""
    params = [_CudaParameter(torch.zeros(n, dtype=torch.bfloat16)) for n in sizes]
    optimizer = AdamWBF16([(f"w{i}", p) for i, p in enumerate(params)], lr=1e-2)
    for p in params:
        p.grad = torch.ones_like(p)
    for _ in range(steps):
        optimizer.step()
    return optimizer, params


def _fresh_tables(optimizer, params, step):
    """The tables an eager step at ``step`` would build, one launch per parameter."""
    group = optimizer.param_groups[0]
    tables = []
    for i, p in enumerate(params):
        update = _fused_update(p, f"w{i}", {**optimizer.state[p], "step": step}, group)
        tables.append(_launch_tables([update])[:2])
    return tables


def test_capture_launches_over_the_graph_tables_and_moves_no_state(graph):
    launches, _ = graph
    optimizer, params = _optimizer([32, 33])
    launches.clear()
    skip = torch.tensor(False)
    optimizer.capture_graph_step(skip)
    assert [optimizer.state[p]["step"] for p in params] == [1, 1], "a capture takes no step"
    tables = optimizer._graph_tables
    assert [[update.param for update in updates] for updates, *_ in launches] == [[params[0]], [params[1]]]
    for (updates, index, hparams, num_programs, scale, flag), (view_index, view_hparams), programs in zip(
        launches, tables.views, tables.num_programs, strict=True
    ):
        assert index is view_index and hparams is view_hparams, "the captured launch reads the graph tables"
        assert index.untyped_storage().data_ptr() == tables.index.untyped_storage().data_ptr()
        assert num_programs == programs == _launch_tables(updates)[2]
        assert flag is skip and scale is None


def test_each_launch_table_starts_16_byte_aligned(graph):
    """Triton specializes a pointer argument on its alignment; another specialization would compile mid-capture."""
    optimizer, _ = _optimizer([32, 33, 34])
    optimizer.capture_graph_step(torch.tensor(False))
    for index, hparams in optimizer._graph_tables.views:
        for table, buffer in ((index, optimizer._graph_tables.index), (hparams, optimizer._graph_tables.hparams)):
            offset = (table.data_ptr() - buffer.data_ptr()) % _DIVISIBILITY.value
            assert offset == 0 and table.is_contiguous()


@pytest.mark.parametrize("graph", [(9, 0), (10, 0)], indirect=True, ids=["sm90", "sm100"])
def test_staging_writes_the_tables_of_the_step_about_to_run(graph):
    """Before each replay the tables hold what an eager step at the next count would launch with."""
    launches, events = graph
    optimizer, params = _optimizer([32, 33, 32])
    optimizer.capture_graph_step(torch.tensor(False))
    captured = launches[-len(optimizer._graph_tables.views) :]
    for step in (2, 3):
        optimizer.stage_graph_step()
        events[-1].done = True
        for (updates, *_), (index, hparams) in zip(captured, optimizer._graph_tables.views, strict=True):
            group = optimizer.param_groups[0]
            names = {id(p): f"w{i}" for i, p in enumerate(params)}
            fresh = [
                _fused_update(u.param, names[id(u.param)], {**optimizer.state[u.param], "step": step}, group)
                for u in updates
            ]
            fresh_index, fresh_hparams, _ = _launch_tables(fresh)
            assert torch.equal(index, fresh_index), f"step {step}: seeds and addressing of the next count"
            assert torch.equal(hparams, fresh_hparams), f"step {step}: scalars of the next count"
        optimizer.replay_graph_steps()
        optimizer.step()
        assert [optimizer.state[p]["step"] for p in params] == [step] * 3


def test_a_replayed_step_moves_counts_and_versions_and_launches_nothing(graph):
    launches, _ = graph
    optimizer, params = _optimizer([32, 33])
    optimizer.capture_graph_step(torch.tensor(False))
    launches.clear()
    optimizer.replay_graph_steps()
    versions = [p._version for p in params]
    optimizer.step()
    assert launches == []
    assert [optimizer.state[p]["step"] for p in params] == [2, 2]
    assert [p._version for p in params] == [v + 1 for v in versions], "the graph's stores are invisible to ATen"


def test_a_skipped_replay_returns_its_counts_before_the_next_staging(graph):
    """The skip flag rides the captured launch; the host settles the counts, so the next stage repeats the count."""
    _, events = graph
    optimizer, params = _optimizer([32])
    optimizer.capture_graph_step(torch.tensor(False))
    optimizer.replay_graph_steps()
    optimizer.stage_graph_step()
    events[-1].done = True
    optimizer.skip_next_step_if(torch.tensor(True))
    optimizer.step()
    optimizer.settle_step(skipped=True)
    assert optimizer.state[params[0]]["step"] == 1
    optimizer.stage_graph_step()
    fresh_index, _ = _fresh_tables(optimizer, params, 2)[0]
    assert torch.equal(optimizer._graph_tables.views[0][0], fresh_index), "step 2 again"


def test_staging_waits_for_the_unread_copy_of_its_pinned_tables(graph):
    _, events = graph
    optimizer, _ = _optimizer([32])
    optimizer.capture_graph_step(torch.tensor(False))
    optimizer.stage_graph_step()
    event = events[-1]
    assert event.syncs == 0
    optimizer.stage_graph_step()
    assert event.syncs == 1, "the pinned tables were still being copied"
    event.done = True
    optimizer.stage_graph_step()
    assert event.syncs == 1, "a completed copy is not waited for"


def test_a_released_graph_step_launches_again(graph):
    launches, _ = graph
    optimizer, params = _optimizer([32])
    optimizer.capture_graph_step(torch.tensor(False))
    optimizer.replay_graph_steps()
    optimizer.step()
    optimizer.release_graph_step()
    launches.clear()
    optimizer.step()
    assert len(launches) == 1 and optimizer.state[params[0]]["step"] == 3
    assert optimizer._graph_tables is None, "the tables leave the graph's pool"


def test_replaying_without_a_capture_is_refused(graph):
    optimizer, _ = _optimizer([32])
    with pytest.raises(RuntimeError, match="no step was captured"):
        optimizer.replay_graph_steps()


def test_capture_refuses_a_parameter_off_the_fused_launch(graph):
    optimizer, params = _optimizer([32])
    fp32 = _CudaParameter(torch.zeros(4))
    optimizer.add_param_group({"params": [fp32], "param_names": ["fp32"]})
    fp32.grad = torch.ones_like(fp32)
    optimizer.state[fp32] = {"step": 1}
    with pytest.raises(RuntimeError, match="fp32 is torch.float32"):
        optimizer.capture_graph_step(torch.tensor(False))


def test_capture_takes_the_deferred_scale_from_its_fixed_buffer(graph):
    launches, _ = graph
    optimizer, _ = _optimizer([32])
    optimizer.defer_grad_scale(torch.tensor(0.5))
    launches.clear()
    optimizer.capture_graph_step(torch.tensor(False))
    (*_, scale, _) = launches[0]
    assert scale is optimizer._grad_scale_buffer and optimizer._grad_scale is None


def test_a_replayed_step_re_arms_the_scale_its_clip_deferred(graph):
    """The clip runs inside the graph on a replayed step, so the copy into the fixed buffer is what carries the
    coefficient, and the eager step that follows reads it from there once the replay hands it over again."""
    optimizer, _ = _optimizer([32])
    optimizer.defer_grad_scale(torch.tensor(0.5))
    assert optimizer._grad_scale is optimizer._grad_scale_buffer
    # What a replayed step's ``step`` leaves behind: the reference consumed.
    optimizer._grad_scale = None
    optimizer.rearm_deferred_grad_scale()
    assert optimizer._grad_scale is optimizer._grad_scale_buffer
    assert torch.equal(optimizer._grad_scale, torch.tensor(0.5))


def test_re_arming_without_a_deferred_scale_arms_nothing(graph):
    """A run whose clip never deferred, or one with clipping off, has no buffer and nothing to hand over."""
    optimizer, _ = _optimizer([32])
    optimizer.rearm_deferred_grad_scale()
    assert optimizer._grad_scale is None and optimizer._grad_scale_buffer is None


def test_each_deferred_scale_lands_in_one_fixed_buffer(graph):
    """A graph captures the launch over the scale tensor's address, so that address never moves."""
    optimizer, _ = _optimizer([32])
    for value in (0.5, 0.25):
        scale = torch.tensor(value)
        optimizer.defer_grad_scale(scale)
        assert optimizer._grad_scale is optimizer._grad_scale_buffer is not scale
        assert torch.equal(optimizer._grad_scale, scale)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
