#!/usr/bin/env python
"""A tiny Nemotron-H with graphed layers trains like the eager one: same loss and gradients through reentrant
checkpointing, with every layer kept unchecked, after an in-place parameter update, for a second row shape, past the
shape limit, and when two forwards run before their backwards. No capture may fail."""

import logging

import torch
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from transformers import NemotronHConfig, NemotronHForCausalLM

from halo.callbacks.layer_graphs import graph_model_layers
from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.gradient_checkpointing_plan import apply_checkpointing_policy
from tests.common.harness import gpu_test_main
from tests.common.models import TINY_NEMOTRON_H_CONFIG
from tests.common.rank_log import log

_SEED = 7
_MAX_SHAPES = 2
_MAX_TOKENS = 100
# A graphed layer hands autograd its input gradient already summed, so bf16 adds the contributions in another order:
# about 3e-3 per layer. A stale or crossed graph is off by orders more.
_TOLERANCE = 2e-2


def build(graphed: bool, fsdp: bool = False):
    torch.manual_seed(_SEED)
    apply_nemotron_h_patches()
    config = NemotronHConfig(
        **{**TINY_NEMOTRON_H_CONFIG, "moe_latent_size": None, "mamba_head_dim": 16, "ssm_state_size": 16}
    )
    model = NemotronHForCausalLM(config).to(device="cuda", dtype=torch.bfloat16)
    for block in model.model.layers:
        if block.block_type == "moe":
            ep = EPConfig(
                ep_size=1, stage_world_size=1, nvlink_domain_size=1, experts_fsdp_managed=False, use_grouped_gemm=False
            )
            ep.finalize_expert_assignment(config.n_routed_experts)
            block.mixer = EPNemotronHMoELayer(block.mixer, ep)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    model.train()
    if fsdp:
        mesh = init_device_mesh("cuda", (1,))
        for block in model.model.layers:
            fully_shard(block, mesh=mesh)
        fully_shard(model, mesh=mesh)
    if graphed:
        graph_model_layers(model, _MAX_SHAPES, _MAX_TOKENS)
    return model


def local(tensor):
    return tensor.to_local() if hasattr(tensor, "to_local") else tensor


def step(model, ids):
    model.zero_grad(set_to_none=True)
    loss = model(input_ids=ids, labels=ids, use_cache=False).loss
    loss.backward()
    return loss.detach(), [local(p.grad).clone() for p in model.parameters() if p.grad is not None]


def rel_error(a, b) -> float:
    """Largest relative L2 error over the loss and every gradient."""
    pairs = [(a[0], b[0]), *zip(a[1], b[1], strict=True)]
    return max(float((x.float() - y.float()).norm() / (y.float().norm() + 1e-12)) for x, y in pairs)


def same(a, b) -> bool:
    error = rel_error(a, b)
    log(f"    relative error {error:.2e}")
    return error <= _TOLERANCE


def graphs_captured(model) -> int:
    return sum(len(vars(m)["graph_pool_mib"]) for m in model.modules() if "graph_pool_mib" in vars(m))


class _Failures(logging.Handler):
    """Counts the warnings a failed capture logs."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.count = 0

    def emit(self, record):
        self.count += 1


def run(ctx):
    failures = _Failures()
    logging.getLogger("halo.runtime.layer_graphs").addHandler(failures)
    eager, graphed = build(False), build(True)
    moe_layers = sum(isinstance(module, EPNemotronHMoELayer) for module in eager.modules())
    ids = {n: torch.randint(0, 128, (1, n), device="cuda") for n in (32, 48, 64, 128)}
    checks = {}
    rerun = build(False)
    log(f"  eager against a second eager build: {rel_error(step(eager, ids[32]), step(rerun, ids[32])):.2e}")
    for _ in range(2):
        checks["first_shape"] = same(step(eager, ids[32]), step(graphed, ids[32]))
    # A checkpointed block runs eagerly, so only each MoE layer's static half replays, in the forward without grad.
    checks["graphs_captured"] = graphs_captured(graphed) == moe_layers
    with torch.no_grad():
        for model in (eager, graphed):
            for p in model.parameters():
                p.add_(0.01)
    checks["in_place_update"] = same(step(eager, ids[32]), step(graphed, ids[32]))
    checks["second_shape"] = same(step(eager, ids[64]), step(graphed, ids[64]))
    before = graphs_captured(graphed)
    for name, rows in (("past_shape_limit", 48), ("past_token_limit", 128)):
        checks[name] = same(step(eager, ids[rows]), step(graphed, ids[rows])) and graphs_captured(graphed) == before
    sharded_eager, sharded = build(False, fsdp=True), build(True, fsdp=True)
    for _ in range(2):
        checks["fsdp2"] = same(step(sharded_eager, ids[32]), step(sharded, ids[32]))
    checks["fsdp2_graphs_captured"] = graphs_captured(sharded) > 0
    kept_eager, kept = build(False), build(True)
    for model in (kept_eager, kept):
        apply_checkpointing_policy(model, frozenset(range(len(model.model.layers))))
    for _ in range(3):
        checks["kept_layers"] = same(step(kept_eager, ids[32]), step(kept, ids[32]))
    checks["kept_layers_all_graphed"] = all(
        len(vars(m)["graph_pool_mib"]) == 1 for m in kept.modules() if "graph_pool_mib" in vars(m)
    )
    with torch.no_grad():
        for model in (kept_eager, kept):
            for p in model.parameters():
                p.add_(0.01)
    checks["kept_layers_in_place_update"] = same(step(kept_eager, ids[32]), step(kept, ids[32]))
    checks["no_failed_capture"] = failures.count == 0
    two_forwards = []
    for model in (eager, graphed):
        model.zero_grad(set_to_none=True)
        losses = [model(input_ids=ids[32], labels=ids[32], use_cache=False).loss for _ in range(2)]
        torch.stack(losses).sum().backward()
        two_forwards.append([p.grad.clone() for p in model.parameters() if p.grad is not None])
    checks["two_forwards_before_backward"] = same(
        (torch.zeros(()), two_forwards[0]), (torch.zeros(()), two_forwards[1])
    )
    log(
        f"  graphs captured: {graphs_captured(graphed)}, pool MiB {sum(sum(vars(m)['graph_pool_mib'].values()) for m in graphed.modules() if 'graph_pool_mib' in vars(m)):.1f}"
    )
    return {"checks": checks}


main = gpu_test_main(min_world_size=1, prefix="layer_graphs", partial_state=False)(run)

if __name__ == "__main__":
    main()
