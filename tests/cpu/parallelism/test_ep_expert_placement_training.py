"""GPT OSS placement through the real trainer boundary and AdamWBF16 on two Gloo ranks."""

from __future__ import annotations

import copy
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_nn
from safetensors.torch import load_file, save_file
from torch.multiprocessing.spawn import spawn

from halo.checkpoint.format import EP_SHARD_KEY_INFIX
from halo.checkpoint.parallel.ep import _rank_shard
from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.distributed.expert_parallel.placement import placement_memory_plan
from halo.kernels.lowp.quantization import cached_fake_quant, fake_quant
from halo.model_loading.liger.dispatch import LIGER_APPLIED_CONFIG_ATTR
from halo.models.moe.family_specs import GPT_OSS
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.runtime.collectives import all_gather_cat
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from tests.cpu.parallelism.test_ep_vs_reference_equivalence_cpu import E, H, _gpt_oss

WORLD = 2
WARMUP = 4
ROUTES = torch.tensor([[0, 1, 2], [0, 1, 3], [0, 1, 4], [0, 1, 5], [0, 6, 7]])


class _GlooDispatch:
    """Fan out each route and sum its contribution at the sending rank, with autograd on both legs."""

    def __init__(self, _config, _experts, _hidden):
        pass

    def dispatch(self, x, ids, weights, *, owner):
        routes = ids.numel()
        global_ids = _gather(ids.reshape(-1))
        local = global_ids - owner.expert_start
        indices = torch.where((local >= 0) & (local < owner.experts_per_rank))[0]
        local_ids = local[indices]
        payload = torch.cat((x.repeat_interleave(ids.shape[1], dim=0), weights.reshape(-1, 1)), dim=-1)
        received = torch.cat(dist_nn.all_gather(payload))[indices]
        counts = tuple(local_ids.bincount(minlength=owner.experts_per_rank).tolist())
        return received[:, :-1].to(x.dtype), local_ids[:, None], received[:, -1:], (indices, ids.shape, routes), counts

    def combine(self, x, weights, handle, *, owner):
        indices, shape, routes = handle
        values = x + weights.sum().to(x.dtype) * 0
        contributions = x.new_zeros((routes * WORLD, x.shape[-1])).index_copy(0, indices, values)
        combined = dist_nn.all_reduce(contributions).view(WORLD, *shape, x.shape[-1])
        return combined[dist.get_rank()].sum(1)


def _gather(tensor):
    return all_gather_cat(tensor.detach(), 0, dist.group.WORLD, WORLD)


def _cpu_grouped_mm(_self, x, weights, *, offs, lowp=True):
    ends = offs.tolist()
    starts = [0, *ends[:-1]]
    return torch.cat([x[start:end] @ weight for start, end, weight in zip(starts, ends, weights, strict=True)])


class _Backward:
    def training_step(self, model, inputs, num_items_in_batch=None):
        output = model(inputs)[0]
        loss = output.float().square().mean()
        loss.backward()
        return loss.detach()


class _Trainer(DistributedTrainerMixin, _Backward):
    def __init__(self, layer, *, card_gib=141):
        self.layer = layer
        self._ep_config = layer.ep_config
        self.optimizer = AdamWBF16(
            [{"params": list(layer.parameters()), "param_names": list(dict(layer.named_parameters()))}],
            lr=0.01,
            use_triton=False,
        )
        self.state = SimpleNamespace(global_step=0)
        self.accelerator = SimpleNamespace(sync_gradients=False)
        self._pp_runner = None
        self._accumulate_unmasked_output_tokens = lambda local_count: None
        self._extract_output_token_count = lambda inputs: 0
        self._accumulate_attention_flops = lambda inputs: None
        self._warn_once_on_thin_memory_margin = lambda: None
        self._set_window_end = lambda is_last: None
        self._finish_fsdp2_backward = lambda model: None
        self.card_gib = card_gib

    def _expert_placement_memory_plan(self, ep_config, layers):
        return placement_memory_plan(8192, 2, self.card_gib * 1024**3, 0, 0, 0)

    def _ep_layers(self):
        return [self.layer]

    def step(self, step, micro, routes=ROUTES):
        self.state.global_step = step
        self.layer._forced_topk_indices = routes
        rng = torch.Generator().manual_seed(100 * step + 10 * dist.get_rank() + micro)
        dtype = self.layer.get_parameter("router.weight").dtype
        x = torch.randn(1, len(routes), H, generator=rng, dtype=dtype).requires_grad_()
        loss = self.training_step(self.layer, x)
        return loss, x.grad

    def update(self):
        self.optimizer.step()
        self.optimizer.zero_grad()


def _layer(block, warmup, *, lazy=False):
    cfg = EPConfig(ep_size=WORLD, stage_world_size=WORLD, nvlink_domain_size=WORLD, experts_fsdp_managed=False)
    cfg.finalize_expert_assignment(E)
    cfg.warmup_placement_steps = warmup
    with (
        patch("halo.distributed.expert_parallel.moe_layer.layer.DeepEPDispatcher", _GlooDispatch),
        patch("halo.distributed.expert_parallel.config.supports_grouped_mm", return_value=True),
        patch.object(EPGptOssMoELayer, "_install_gradient_sync_hooks"),
    ):
        return EPGptOssMoELayer(block, cfg, weights_already_sharded=lazy)


def _block(dtype):
    torch.manual_seed(21)
    block = _gpt_oss().to(dtype)
    for parameter in block.parameters():
        torch.nn.init.normal_(parameter, std=0.2)
    return block


def _assert_experts_match(base, placed, *, state=False, exact=False):
    a, b = base.layer, placed.layer
    ids = torch.arange(E)
    inverse = ids if b._placement is None else b._placement.slot_ids(ids)
    rtol, atol = (0, 0) if exact else (4e-5, 1e-6)
    for (name, p), (_, q) in zip(a.expert_named_params(), b.expert_named_params(), strict=True):
        if state:
            for key, value in base.optimizer.state[p].items():
                other = placed.optimizer.state[q][key]
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(
                        _gather(value), _gather(other)[inverse], rtol=rtol, atol=atol, msg=f"{name}.{key}"
                    )
                else:
                    assert value == other, (name, key)
        else:
            assert p.grad is not None and q.grad is not None, name
            torch.testing.assert_close(_gather(p.grad), _gather(q.grad)[inverse], rtol=rtol, atol=atol, msg=name)


def _training(_directory, *, empty_receive=False):
    block = _block(torch.float32)
    base = _Trainer(_layer(copy.deepcopy(block), WARMUP if empty_receive else 0))
    base._ep_placement_finalized = True
    placed = _Trainer(_layer(block, WARMUP))
    original_params = dict(placed.layer.named_parameters())
    fitted = None
    for step in range(8):
        if step == WARMUP:
            for trainer in (base, placed):
                for _, param in trainer.layer.expert_named_params():
                    trainer.optimizer.state[param]["master"] = param.detach().clone()
        routes = ROUTES if not empty_receive or step <= WARMUP else ROUTES[0].expand_as(ROUTES)
        for micro in range(2):
            expected, dx = base.step(step, micro, routes)
            actual, dy = placed.step(step, micro, routes)
            torch.testing.assert_close(actual, expected, rtol=4e-5, atol=1e-6, msg=f"loss at step {step + 1}")
            torch.testing.assert_close(dy, dx, rtol=4e-5, atol=1e-6)
            base_router = base.layer.get_submodule("router")
            placed_router = placed.layer.get_submodule("router")
            for (name, p), (_, q) in zip(
                base_router.named_parameters(), placed_router.named_parameters(), strict=True
            ):
                torch.testing.assert_close(p.grad, q.grad, rtol=4e-5, atol=1e-6, msg=name)
            if step >= WARMUP:
                if fitted is None:
                    fitted = placed.layer._placement
                    assert fitted is not None
                    assert fitted.slot_ids(torch.arange(E))[1] >= E // WORLD
                assert placed.layer._placement is fitted
        _assert_experts_match(base, placed)
        base.update()
        placed.update()
    assert all(original_params[name] is p for name, p in placed.layer.named_parameters())
    _assert_experts_match(base, placed, state=True)


def _at_boundary(dtype):
    block = _block(dtype)
    base = _Trainer(_layer(copy.deepcopy(block), 0))
    placed = _Trainer(_layer(block, WARMUP))
    for step in range(WARMUP):
        base.step(step, 0)
        placed.step(step, 0)
        base.update()
        placed.update()
    return base, placed


def _checkpoint(directory):
    base, placed = _at_boundary(torch.bfloat16)
    placed.step(WARMUP, 0)
    expected = base.layer.gather_layer_state_dict("moe")
    saved = placed.layer.gather_layer_state_dict("moe")
    path = Path(directory) / f"model-{dist.get_rank()}.safetensors"
    save_file(saved, path)
    reloaded = load_file(path)
    for key in expected:
        torch.testing.assert_close(reloaded[key], expected[key], rtol=0, atol=0, msg=key)

    for trainer in (base, placed):
        trainer.layer._forced_topk_indices = ROUTES
    rank = dist.get_rank()
    model = torch.nn.ModuleDict({"moe": placed.layer})
    shard = _rank_shard(model, [("moe", placed.layer)], rank, keep_live_dtype=True)
    for name, param in base.layer.expert_named_params():
        torch.testing.assert_close(shard[f"moe.{name}{EP_SHARD_KEY_INFIX}{rank}"], param, rtol=0, atol=0)

    block = _block(torch.bfloat16)
    for key, tensor in reloaded.items():
        name = key.removeprefix("moe.")
        if name.startswith("experts."):
            tensor = tensor.chunk(WORLD)[rank].clone()
        block.get_submodule(name.rpartition(".")[0]).register_parameter(
            name.rpartition(".")[2], torch.nn.Parameter(tensor)
        )
    resumed = _Trainer(_layer(block, WARMUP, lazy=True))
    base.optimizer.zero_grad()
    placed.optimizer.zero_grad()
    _assert_experts_match(base, placed, state=True, exact=True)
    with placed._canonical_expert_optimizer():
        opt_path = Path(directory) / f"optimizer-{rank}.pt"
        torch.save(placed.optimizer.state_dict(), opt_path)
    resumed.optimizer.load_state_dict(torch.load(opt_path, weights_only=True))
    _assert_experts_match(base, resumed, state=True, exact=True)
    _assert_experts_match(base, placed, state=True, exact=True)
    expected_loss, expected_grad = base.step(WARMUP, 0)
    actual_loss, actual_grad = resumed.step(WARMUP, 0)
    torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
    torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)
    resumed.step(WARMUP, 1)
    assert resumed.layer._placement is None


def _cache(_directory):
    _, placed = _at_boundary(torch.float32)
    bank = placed.layer.down_proj
    before = cached_fake_quant(bank, "mxfp4", axis=1).detach()
    version = bank._version
    placed.step(WARMUP, 0)
    after = cached_fake_quant(bank, "mxfp4", axis=1).detach()
    expected = fake_quant(bank, "mxfp4", axis=1).detach()
    assert not torch.equal(before, expected)
    torch.testing.assert_close(after, expected, rtol=0, atol=0)
    assert placed.layer.down_proj is bank and bank._version > version


def _worker(rank, rendezvous, scenario):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", rank=rank, world_size=WORLD, init_method=f"file://{rendezvous}", timeout=timedelta(seconds=30)
    )
    try:
        with patch.object(EPGptOssMoELayer, "_grouped_mm", _cpu_grouped_mm):
            scenario(rendezvous.parent)
    finally:
        dist.destroy_process_group()


def _empty_receive(directory):
    _training(directory, empty_receive=True)


def _one_rank_refuses(_directory):
    block = _block(torch.float32)
    base = _Trainer(_layer(copy.deepcopy(block), 0))
    gated = _Trainer(_layer(block, WARMUP), card_gib=80 if dist.get_rank() == 1 else 141)
    params = dict(gated.layer.named_parameters())
    for step in range(WARMUP + 3):
        expected, dx = base.step(step, 0)
        actual, dy = gated.step(step, 0)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(dy, dx, rtol=0, atol=0)
        _assert_experts_match(base, gated, exact=True)
        base.update()
        gated.update()
        if step >= WARMUP:
            assert gated.layer._placement is None
            assert gated.layer._placement_loads is None
            assert gated.layer.ep_config.warmup_placement_steps == 0
        else:
            assert gated.layer._placement_loads is not None
    for name, param in gated.layer.named_parameters():
        assert param is params[name]
        torch.testing.assert_close(param, base.layer.get_parameter(name), rtol=0, atol=0)
    _assert_experts_match(base, gated, state=True, exact=True)


def test_runtime_memory_plan_uses_card_capacity_and_optimizer_transient():
    gib = 1024**3
    param = torch.nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))
    moment = torch.zeros(4, dtype=torch.float32)
    layer = SimpleNamespace(
        FAMILY=GPT_OSS, hidden_dim=2880, num_experts=32, expert_named_params=lambda: [("bank", param)]
    )
    args = SimpleNamespace(
        max_length=8191, pad_to_multiple_of=8, per_device_train_batch_size=2, eval_strategy="no", eval_on_start=False
    )
    liger = SimpleNamespace()
    trainer = SimpleNamespace(
        args=args,
        model=SimpleNamespace(config=liger),
        optimizer=SimpleNamespace(state={param: {"moment": moment}}),
        FORWARD_ROWS_PER_EXAMPLE=1,
        declared_row_length=DistributedTrainerMixin.declared_row_length,
    )
    config = SimpleNamespace(ep_size=8, stage_world_size=8, expert_tp_size=1)
    for total, fused in ((80 * gib, False), (141 * gib, True), (180 * gib, False), (141 * gib, False)):
        setattr(liger, LIGER_APPLIED_CONFIG_ATTR, {"fused_linear_cross_entropy": fused})
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "current_device", return_value=3),
            patch.object(
                torch.cuda, "get_device_properties", return_value=SimpleNamespace(total_memory=total)
            ) as props,
            patch.object(torch.cuda, "mem_get_info", return_value=(total - 25 * gib, total)),
            patch.object(torch.cuda, "memory_reserved", return_value=23 * gib),
            patch.object(torch.cuda, "max_memory_reserved", return_value=24 * gib),
        ):
            actual = DistributedTrainerMixin._expert_placement_memory_plan(
                cast(DistributedTrainerMixin, trainer), cast(EPConfig, config), [cast(EPMoELayerBase, layer)] * 24
            )
        props.assert_called_once_with(3)
        assert actual == placement_memory_plan(
            8192, 2, total, 24 * gib, 2 * gib, 4 * moment.nbytes, fused_head=fused, lpt=True
        )


@pytest.mark.parametrize(
    "scenario", [_training, _checkpoint, _cache, _empty_receive, _one_rank_refuses], ids=lambda run: run.__name__
)
def test_gptoss_placement_training(tmp_path, scenario):
    spawn(_worker, args=(tmp_path / "rendezvous", scenario), nprocs=WORLD)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
