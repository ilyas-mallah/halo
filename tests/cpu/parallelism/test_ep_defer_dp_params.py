#!/usr/bin/env python
"""``HALO_EP_DEFER_DP_PARAMS``: the router and replicated EP params' DP average moves from one blocking all-reduce per
parameter inside the backward to a few flat reduces in the post-backward sweep. Same sum, same exact divide."""

from __future__ import annotations

import datetime
import os
from contextlib import contextmanager
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode

from halo.distributed import grad_reduce
from halo.distributed.expert_parallel.config import DEFER_DP_PARAMS_ENV, EPConfig
from halo.distributed.expert_parallel.moe_layer.grad_sync import EPGradSyncMixin, build_dp_average_grad_hook
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from tests.common.gloo import run_gloo_ranks

WORLD = 4
PG_TIMEOUT = datetime.timedelta(seconds=120)
_GS_MOD = "halo.distributed.expert_parallel.moe_layer.grad_sync"
# One MoE layer of the judged row: the router, and the shared expert's up and down (Lightning has no latent proj).
HIDDEN, EXPERTS, SHARED = 2688, 128, 3712
LAYERS = 23


class _Layer(EPGradSyncMixin, nn.Module):
    """The layer's own router and replicated params, which is all the mixin's hook set reads."""

    def __init__(self, router_shape, up_shape, down_shape, *, dtype=torch.bfloat16, device="cpu"):
        super().__init__()
        self.gate = nn.Linear(router_shape[1], router_shape[0], bias=False, device=device, dtype=dtype)
        self.shared_up = nn.Linear(up_shape[1], up_shape[0], bias=False, device=device, dtype=dtype)
        self.shared_down = nn.Linear(down_shape[1], down_shape[0], bias=False, device=device, dtype=dtype)
        self.experts = nn.Linear(2, 2, bias=False, device=device, dtype=dtype)

    def _dp_averaged_named_params(self) -> list:
        return [
            ("gate.weight", self.gate.weight),
            ("shared_up.weight", self.shared_up.weight),
            ("shared_down.weight", self.shared_down.weight),
        ]


def _model(layers: int, shapes, *, device="cpu") -> nn.ModuleList:
    return nn.ModuleList(_Layer(*shapes, device=device) for _ in range(layers))


class _Config(SimpleNamespace):
    """The sweep's EPConfig fields; the switch is EPConfig's own property."""

    defers_dp_params = EPConfig.defers_dp_params


def _ep_config(*, world: int, fp32: bool = True, group=None, sweep: bool = False):
    return _Config(
        sweep_reduces_across_replicas=sweep,
        runs_post_backward_sweep=True,
        has_grad_sync_peers=True,
        expert_replica_group=None,
        is_deferred_dp=False,
        ep_group_size=world,
        stage_world_size=world,
        expert_tp_size=1,
        fp32_grad_reduce=fp32,
        dp_scope_group=group,
    )


def _sweep_host(model: nn.ModuleList, ep_config):
    experts = {id(layer.experts.weight) for layer in model}
    ep_ids = {id(p) for p in model.parameters()}
    host = SimpleNamespace(
        _ep_config=ep_config,
        state=SimpleNamespace(global_step=0),
        _deferred_sweep_last_step=None,
        _ep_layers=lambda: list(model),
        _get_sharded_expert_param_ids=lambda: experts,
        _get_ep_param_ids=lambda: ep_ids,
        _top_level_model=lambda: model,
    )
    for name in ("_classify_deferred_params", "_sweep_dp_averaged_params", "_defer_expert_grad_divide"):
        setattr(host, name, MethodType(getattr(DistributedTrainerMixin, name), host))
    return host


@contextmanager
def _env(value: str | None):
    saved = os.environ.get(DEFER_DP_PARAMS_ENV)
    if value is None:
        os.environ.pop(DEFER_DP_PARAMS_ENV, None)
    else:
        os.environ[DEFER_DP_PARAMS_ENV] = value
    try:
        yield
    finally:
        if saved is None:
            os.environ.pop(DEFER_DP_PARAMS_ENV, None)
        else:
            os.environ[DEFER_DP_PARAMS_ENV] = saved


@contextmanager
def _counting_all_reduce():
    """Every ``dist.all_reduce`` of the block: its element count and dtype."""
    calls: list[tuple[int, torch.dtype]] = []
    real = dist.all_reduce

    def counted(tensor, *args, **kwargs):
        calls.append((tensor.numel(), tensor.dtype))
        return real(tensor, *args, **kwargs)

    with patch.object(dist, "all_reduce", counted):
        yield calls


def _fill_grads(model: nn.ModuleList, rank: int, step: int) -> None:
    generator = torch.Generator().manual_seed(1000 * step + rank)
    for param in model.parameters():
        param.grad = torch.randn(param.shape, generator=generator).mul_(1e-2).to(param.dtype)


def _hook_path(model: nn.ModuleList, ep_config) -> list:
    """The shipped path: every param's hook fires inside the backward."""
    hook = build_dp_average_grad_hook(ep_config)
    with _env("0"), patch(f"{_GS_MOD}.should_sync_gradients", return_value=True):
        for layer in model:
            for param in layer.dp_averaged_trainable_params():
                hook(param)
    return [p.grad.clone() for layer in model for p in layer.dp_averaged_trainable_params()]


def _sweep_path(model: nn.ModuleList, ep_config) -> list:
    """The lever: the hooks fire as no-ops and the sweep reduces after the backward."""
    hook = build_dp_average_grad_hook(ep_config)
    with _env("1"), patch(f"{_GS_MOD}.should_sync_gradients", return_value=True):
        for layer in model:
            for param in layer.dp_averaged_trainable_params():
                hook(param)
        DistributedTrainerMixin._run_deferred_grad_sweep(_sweep_host(model, ep_config))
    return [p.grad.clone() for layer in model for p in layer.dp_averaged_trainable_params()]


def _parity_worker(rank: int, fp32: bool) -> None:
    shapes = ((EXPERTS, 64), (96, 64), (64, 96))
    model_hook, model_sweep = _model(5, shapes), _model(5, shapes)
    ep_config = _ep_config(world=WORLD, fp32=fp32)
    for step in range(3):
        _fill_grads(model_hook, rank, step)
        _fill_grads(model_sweep, rank, step)
        with _counting_all_reduce() as hook_calls:
            from_hook = _hook_path(model_hook, ep_config)
        with _counting_all_reduce() as sweep_calls:
            from_sweep = _sweep_path(model_sweep, ep_config)
        assert len(hook_calls) == 15, hook_calls
        assert len(sweep_calls) < len(hook_calls), (len(sweep_calls), len(hook_calls))
        for a, b in zip(from_hook, from_sweep, strict=True):
            assert a.dtype == b.dtype == torch.bfloat16
            if fp32:
                assert torch.equal(a, b), (step, (a.float() - b.float()).abs().max().item())
            else:
                # A bf16 reduce rounds at every hop, so the sum order the flat buffer changes moves a value one ulp.
                torch.testing.assert_close(a.float(), b.float(), rtol=0.0, atol=2**-7 * a.float().abs().max().item())
        # Every rank holds the same averaged value, the sweep's own contract.
        gathered = [torch.empty_like(from_sweep[0]) for _ in range(WORLD)]
        dist.all_gather(gathered, from_sweep[0])
        assert all(torch.equal(gathered[0], other) for other in gathered)


@pytest.mark.parametrize("fp32", [True, False])
def test_the_sweep_gives_the_hooks_averaged_grads(fp32):
    """Four gloo ranks, three steps of rank dependent grads: the in-backward hooks and the post-backward sweep leave
    identical bf16 grads under the fp32 reduce the judged row sets, and within one bf16 ulp of the largest grad without
    it. Gloo sums in one fixed rank order; NCCL's ring order depends on the element's position in the buffer, so this
    equality is a gloo fact, not a promise for NCCL."""
    run_gloo_ranks(_parity_worker, WORLD, fp32, pg_timeout=PG_TIMEOUT)


def _absent_grad_worker(rank: int) -> None:
    shapes = ((EXPERTS, 64), (96, 64), (64, 96))
    model = _model(2, shapes)
    _fill_grads(model, rank, 0)
    # A param only rank 0 touched: the sweep agrees presence, so no rank sizes a bucket differently.
    weight = model[1].shared_up.weight
    weight.grad = torch.full(weight.shape, 4.0, dtype=torch.bfloat16) if rank == 0 else None
    _sweep_path(model, _ep_config(world=WORLD))
    zero_filled = model[1].shared_up.weight.grad
    assert zero_filled is not None
    assert torch.equal(zero_filled, torch.full_like(zero_filled, 1.0))  # 4.0 summed over the ranks, divided by 4


def test_a_param_only_some_ranks_have_a_grad_for_is_zero_filled_not_skipped():
    run_gloo_ranks(_absent_grad_worker, WORLD, pg_timeout=PG_TIMEOUT)


def test_the_switch_is_read_when_the_hook_fires():
    param = nn.Parameter(torch.zeros(2))
    param.grad = torch.ones(2)
    config = _ep_config(world=8)
    hook = build_dp_average_grad_hook(config)
    seen: list = []
    with (
        patch(f"{_GS_MOD}.reduce_grad", lambda grad, **kwargs: seen.append(grad)),
        patch(f"{_GS_MOD}.should_sync_gradients", return_value=True),
    ):
        with _env(None):
            assert config.defers_dp_params
            hook(param)
        with _env("1"):
            assert config.defers_dp_params
            hook(param)
        with _env("0"):
            assert not config.defers_dp_params
            hook(param)
    assert len(seen) == 1, "the hook sits out with the switch unset or on and syncs with 0"


def test_the_sweep_leaves_the_params_to_the_hooks_when_the_switch_is_zero():
    model = _model(1, ((EXPERTS, 8), (6, 8), (8, 6)))
    _fill_grads(model, 0, 0)
    before = [p.grad.clone() for p in model.parameters()]
    with _env("0"), patch.object(dist, "all_reduce") as reduce:
        DistributedTrainerMixin._run_deferred_grad_sweep(_sweep_host(model, _ep_config(world=8)))
    assert not reduce.called
    assert all(torch.equal(a, p.grad) for a, p in zip(before, model.parameters(), strict=True) if p.numel() != 4)


def _launches(func) -> bool:
    """False for a view, which dispatches but launches no kernel."""
    return not any(r.alias_info is not None and not r.alias_info.is_write for r in func._schema.returns)


class _OpCounter(TorchDispatchMode):
    """The dispatcher ops of a block, and the ones that launch a kernel on CUDA."""

    def __init__(self):
        super().__init__()
        self.ops: list[str] = []
        self.launching: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops.append(str(func))
        if _launches(func):
            self.launching.append(str(func))
        return func(*args, **(kwargs or {}))


def _judged_shapes_run(path):
    """The 23 MoE layers' router and shared expert grads at the judged row's shapes, on the meta device so no bytes move:
    the collectives and the kernels the host launches are counted."""
    model = _model(LAYERS, ((EXPERTS, HIDDEN), (SHARED, HIDDEN), (HIDDEN, SHARED)), device="meta")
    for param in model.parameters():
        param.grad = torch.empty_like(param)

    class _Work:
        def wait(self):
            return None

    calls: list[tuple[int, torch.dtype]] = []

    def all_reduce(tensor, *args, **kwargs):
        calls.append((tensor.numel(), tensor.dtype))
        return _Work()

    ep_config = _ep_config(world=8)
    with (
        patch.object(dist, "all_reduce", all_reduce),
        patch("halo.distributed.grad_reduce.dist.all_reduce", all_reduce),
        patch(f"{_GS_MOD}.should_sync_gradients", return_value=True),
        patch("halo.distributed.grad_reduce.collective_device", return_value=torch.device("meta")),
        _OpCounter() as counter,
    ):
        path(model, ep_config)
    return calls, counter


def _meta_hook_path(model, ep_config):
    hook = build_dp_average_grad_hook(ep_config)
    with _env("0"):
        for layer in model:
            for param in layer.dp_averaged_trainable_params():
                hook(param)


def _meta_sweep_path(model, ep_config):
    hook = build_dp_average_grad_hook(ep_config)
    with _env("1"):
        for layer in model:
            for param in layer.dp_averaged_trainable_params():
                hook(param)
        # The presence mask reads its values on the host, which a meta tensor cannot give: every rank has every grad.
        with patch("halo.trainers.parallelism.grad_sync.agree_grad_presence", lambda params, group=None: list(params)):
            DistributedTrainerMixin._run_deferred_grad_sweep(_sweep_host(model, ep_config))


def test_the_judged_row_goes_from_69_blocking_all_reduces_to_a_handful_of_flat_ones():
    """23 MoE layers of router, shared up and shared down: 69 all-reduces a step today (72 with the clip's two and the
    bias counter, the f32 AllReduce count of the J1 traces), 16 buckets of at most 64 MB of bf16 grads after."""
    hook_calls, hook_ops = _judged_shapes_run(_meta_hook_path)
    sweep_calls, sweep_ops = _judged_shapes_run(_meta_sweep_path)
    per_layer = EXPERTS * HIDDEN + 2 * SHARED * HIDDEN
    assert len(hook_calls) == 3 * LAYERS == 69
    assert sorted(n for n, _ in hook_calls)[-1] == SHARED * HIDDEN
    assert all(dtype == torch.float32 for _, dtype in hook_calls)
    assert len(sweep_calls) == 16, sweep_calls
    assert all(dtype == torch.float32 for _, dtype in sweep_calls)
    assert sum(n for n, _ in sweep_calls) == sum(n for n, _ in hook_calls) == LAYERS * per_layer, "same bytes moved"
    assert max(n for n, _ in sweep_calls) * 2 <= 64 * 1024 * 1024, "the flat bf16 buffer stays under the cap"
    # Host work: the hook path pays an upcast, the divide and the write back per param; the sweep pays a cat, an upcast,
    # a divide, a copy and a scatter copy per param's slice, so its launches fall by the copies it keeps.
    assert len(sweep_ops.launching) < len(hook_ops.launching), (len(sweep_ops.launching), len(hook_ops.launching))
    print(
        f"all_reduce calls {len(hook_calls)} -> {len(sweep_calls)}; dispatcher ops {len(hook_ops.ops)} -> "
        f"{len(sweep_ops.ops)}; kernel launching ops {len(hook_ops.launching)} -> {len(sweep_ops.launching)}"
    )


def test_a_larger_bucket_cap_means_fewer_calls():
    shapes = [(EXPERTS, HIDDEN), (SHARED, HIDDEN), (HIDDEN, SHARED)] * LAYERS
    grads = [torch.empty(s, dtype=torch.bfloat16, device="meta") for s in shapes]
    counts = {}
    for cap_mb in (64, 256):
        calls: list = []

        class _Work:
            def wait(self):
                return None

        with patch("halo.distributed.grad_reduce.dist.all_reduce", lambda t, **k: calls.append(t.numel()) or _Work()):
            grad_reduce.reduce_grads_bucketed(
                grads, op=dist.ReduceOp.SUM, divisor=8, fp32=True, max_bucket_bytes=cap_mb * 1024 * 1024
            )
        counts[cap_mb] = len(calls)
    assert counts == {64: 16, 256: 4}, counts


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))
