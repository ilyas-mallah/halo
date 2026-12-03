from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from halo.callbacks import gradient_checkpointing_plan as planner
from tests.common.gloo import run_gloo_ranks


def _close_on_rank(rank):
    callback = planner.GradientCheckpointingPlanCallback(SimpleNamespace(num_layers=1), total_device_bytes=100)
    if rank == 0:
        close = Mock(side_effect=RuntimeError("probe event could not synchronize"))
    else:
        close = Mock(return_value=None)
    callback._probe = SimpleNamespace(close=close)
    with pytest.raises(RuntimeError, match="probe event could not synchronize"):
        callback.on_step_end(None, None, None)


def test_rank_local_probe_close_failure_reaches_peer():
    run_gloo_ranks(_close_on_rank, 2, pg_timeout=timedelta(seconds=5))


def test_probe_refuses_keep_after_any_microbatch_exceeds_bound():
    context = SimpleNamespace(num_layers=1, row_token_bound=8, ep_group_size=1)
    callback = planner.GradientCheckpointingPlanCallback(context, total_device_bytes=1000)
    layer = Mock(_gradient_checkpointing_func=lambda function, *args: function(*args))
    reader = planner.MemoryReader(lambda: 10, lambda: 10, lambda: 10, lambda: None, lambda: 0, lambda: 0, lambda *_: 1)
    with patch.object(planner, "plan_layers", return_value=[layer]):
        callback._probe = planner.StepMemoryProbe(None, reader)
    checkpoint = layer._gradient_checkpointing_func
    for tokens in (4, 12):
        hidden = torch.zeros(tokens, 1)
        with patch.object(planner, "in_backward_pass", return_value=False):
            checkpoint(lambda value: value, hidden)
        with patch.object(planner, "in_backward_pass", return_value=True):
            checkpoint(lambda value: value, hidden)
    with (
        patch.object(callback, "_settle") as settle,
        patch.object(planner, "is_global_main_process", return_value=False),
    ):
        callback.on_step_end(None, SimpleNamespace(global_step=2), None)
    assert settle.call_args.args[2] == frozenset()


@pytest.mark.parametrize("sizes", [(4, 12), (12, 4)])
def test_probe_keeps_the_smallest_input_storage_in_either_order(sizes):
    layer = Mock(_gradient_checkpointing_func=lambda function, *args: function(*args))
    reader = planner.MemoryReader(lambda: 10, lambda: 10, lambda: 10, lambda: None, lambda: 0, lambda: 0, lambda *_: 1)
    with patch.object(planner, "plan_layers", return_value=[layer]):
        probe = planner.StepMemoryProbe(None, reader)
    for tokens in sizes:
        hidden = torch.zeros(tokens, 1)
        with patch.object(planner, "in_backward_pass", return_value=False):
            layer._gradient_checkpointing_func(lambda value: value, hidden)
        with patch.object(planner, "in_backward_pass", return_value=True):
            layer._gradient_checkpointing_func(lambda value: value, hidden)
    reading = probe.close()
    assert (reading.layer_input_bytes, reading.tokens, reading.most_tokens) == (4 * 4, 4, 12)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
