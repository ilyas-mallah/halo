#!/usr/bin/env python
"""The Mistral stack's bit exact switches all on, on two gloo ranks and the tiny Mistral4 config: the steps run, every loss is
finite, and step 1's loss is bit equal to the all off run's. Each rank is a data parallel replica with EP layers of
``ep_size=1``; the switches are set in the parent, so every module reads them at import as a launch would."""

from __future__ import annotations

import logging
import os
import warnings
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor
from transformers import Mistral4Config
from transformers.models.mistral4.modeling_mistral4 import Mistral4ForCausalLM

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.families.mistral4 import EPMistral4MoELayer, install_mistral4_split_checkpoint
from halo.distributed.expert_parallel.moe_layer import grad_sync
from halo.distributed.fsdp import (
    IdentityParamSet,
    apply_fsdp2_per_layer,
    mark_text_only_run,
    mixed_precision_policy,
)
from halo.distributed.grad_reduce import finish_async_grad_reduces
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.optimizers.remainder_master import REMAINDER_KEY, is_remainder_master
from halo.trainers.construction.optimizer_selection import mark_ep_expert_masters
from tests.common.gloo import run_gloo_ranks

WORLD = 2
STEPS = 3
LR = 5e-6
# Every switch of the stack. The values are read at import or at the first use, so the parent sets them.
STACK_ON = {
    "HALO_BF16_REMAINDER_MASTER": "1",
    "HALO_ASYNC_HOOK_REDUCE": "1",
    "HALO_FSDP_FORWARD_PREFETCH": "1",
    "HALO_LM_HEAD_OWN_FSDP_UNIT": "1",
    "HALO_EP_SHARED_OVERLAP": "1",
    "HALO_MEMO_GRAD_SWEEP": "1",
    "HALO_SKIP_PRESENCE_AGREEMENT": "1",
}
# HALO_MISTRAL_NATIVE_RMSNORM is in neither dict: on by default since B300 run 20261205-135656, it is not bit
# equal to Liger's, so it never rides a bit exact launch. Both runs here leave it alone and take the same kernel.
STACK_OFF = {name: "0" for name in STACK_ON}
# The retention gate is installed by the trainer under HALO_MISTRAL_SPLIT_CHECKPOINT_MIB; here it is installed as that
# switch does (a budget in bytes), and it has no device reading on CPU, so every layer retains.
RETENTION_BUDGET_BYTES = 2**30
# The packed document lengths each rank trains a step on in the unequal run: the offline row packs every rank's micro-batch
# into one varlen call, and the ranks' token counts and document counts differ at every step.
UNEQUAL_DOCS = {
    0: [(5, 4, 3), (9,), (2, 2, 2, 2, 2)],
    1: [(3, 3), (4, 4, 4), (11, 1)],
}


def _tiny_model() -> Mistral4ForCausalLM:
    torch.manual_seed(1234)
    config = Mistral4Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        kv_lora_rank=32,
        q_lora_rank=None,
        qk_nope_head_dim=16,
        qk_rope_head_dim=8,
        v_head_dim=16,
        num_local_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=512,
    )
    return Mistral4ForCausalLM(config).train().to(torch.bfloat16)


def _batch(rank: int, step: int, doc_lens=(5, 4, 3)):
    """One packed row per rank and step, the collator's shape, distinct across ranks."""
    g = torch.Generator().manual_seed(100 * step + rank)
    ids = torch.randint(4, 128, (1, sum(doc_lens)), generator=g)
    positions = torch.cat([torch.arange(n) for n in doc_lens]).unsqueeze(0)
    return ids, positions


def _worker(rank: int, out_dir: str, stack: bool, fsdp: bool, unequal: bool = False) -> None:
    ep = EPConfig(
        1,
        stage_world_size=WORLD,
        nvlink_domain_size=1,
        experts_fsdp_managed=False,
        use_grouped_gemm=False,
        fp32_experts=True,
    )
    # The row's topology is one EP group over every rank, whose router and shared expert gradients the in-backward
    # hooks average. Two replicas of ep_size 1 would hand them to the sweep, so the config is told the row's answer.
    ep.sweep_reduces_across_replicas = False
    assert ep.uses_backward_grad_hooks and ep.has_grad_sync_peers, (
        "the replicas must sync their router and shared expert gradients through the hooks"
    )
    reduces = []
    real_async = grad_sync.reduce_grad_async

    def counting_async(*args, **kwargs):
        reduces.append(1)
        return real_async(*args, **kwargs)

    model = _tiny_model()
    ep.finalize_expert_assignment(model.config.num_local_experts)
    # The hook looks the launcher up when it fires, so the count stays on for the whole run.
    patch.object(grad_sync, "reduce_grad_async", counting_async).start()
    for layer in model.model.layers:
        wrapped = EPMistral4MoELayer(layer.mlp, ep)
        layer.add_module("mlp", wrapped)
        wrapped._use_grouped_mm = True
        wrapped._expert_kernels_warmed = True
    experts = [p for layer in model.model.layers for _, p in layer.mlp.expert_named_params()]
    marked = mark_ep_expert_masters(model)
    if stack:
        assert marked == sum(p.numel() for p in experts) and all(is_remainder_master(p) for p in experts)
        gate = install_mistral4_split_checkpoint(model, RETENTION_BUDGET_BYTES)
        assert gate is not None
    else:
        assert marked == 0 and all(p.dtype == torch.float32 for p in experts)
        gate = None
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    wrap_lines: list[str] = []

    class _Lines(logging.Handler):
        def emit(self, record):
            wrap_lines.append(record.getMessage())

    wrap_logger = logging.getLogger("halo.distributed.fsdp")
    wrap_logger.addHandler(_Lines(logging.WARNING))
    mark_text_only_run(model)  # the entrypoint marks an offline GRPO run text-only before the wrap
    if fsdp:
        # The row's wrap: the EP layers (experts, router, shared expert) stay out, everything else is sharded.
        left_out = IdentityParamSet(p for layer in model.model.layers for p in layer.mlp.parameters())
        policy = mixed_precision_policy(torch.bfloat16, fp32_reduce=True, cast_forward_inputs=True)
        apply_fsdp2_per_layer(model, init_device_mesh("cpu", (WORLD,)), policy, False, left_out, layers_per_unit=1)
    optimizer = AdamWBF16(model.named_parameters(), lr=LR, weight_decay=0.0)
    expert_ids = {id(p) for p in experts}

    losses, norms, tokens = [], [], []
    for step in range(STEPS):
        ids, positions = _batch(rank, step, UNEQUAL_DOCS[rank][step] if unequal else (5, 4, 3))
        tokens.append(ids.numel())
        logits = model(input_ids=ids, position_ids=positions, use_cache=False).logits
        loss = logits.float().square().mean()
        loss.backward()
        # The trainer's sweep: finish the asynchronous hook reduces first, then average what the hooks left alone.
        finish_async_grad_reduces()
        for p in model.parameters():
            if p.grad is not None and id(p) in expert_ids:
                grad = p.grad.float()
                dist.all_reduce(grad)
                p.grad = (grad / WORLD).to(p.grad.dtype)
        norm = torch.sqrt(
            sum(
                (p.grad.to_local() if isinstance(p.grad, DTensor) else p.grad).float().square().sum()
                for p in model.parameters()
                if p.grad is not None
            )
        )
        optimizer.step()
        optimizer.zero_grad()
        losses.append(loss.detach().float().item())
        norms.append(norm.item())
    if stack:
        assert all(is_remainder_master(p) and REMAINDER_KEY in optimizer.state[p] for p in experts)
    # What the router, shared expert and expert gradient syncs must leave identical on every rank, whatever each trained on.
    synced = torch.stack(
        [
            value.detach().double().sum()
            for layer in model.model.layers
            for param in layer.mlp.parameters()
            for value in (param, optimizer.state[param].get(REMAINDER_KEY, torch.zeros(1)))
        ]
    )
    record = {
        "losses": losses,
        "norms": norms,
        "tokens": tokens,
        "synced": synced,
        "async_reduces": len(reduces),
        "retained_layers": gate.retained_layers if gate is not None else 0,
        "wrap_lines": wrap_lines,
    }
    torch.save(record, os.path.join(out_dir, f"{rank}.pt"))


def _run(tmp_path, monkeypatch, env: dict[str, str], stack: bool, fsdp: bool, unequal: bool = False) -> list[dict]:
    out = tmp_path / ("on" if stack else "off")
    out.mkdir()
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_gloo_ranks(_worker, WORLD, str(out), stack, fsdp, unequal)
    return [torch.load(out / f"{rank}.pt") for rank in range(WORLD)]


@pytest.mark.parametrize("fsdp", [False, True], ids=["replicas", "fsdp2-dense"])
def test_the_whole_stack_runs_and_matches_the_all_off_loss_at_step_one(tmp_path, monkeypatch, fsdp):
    off = _run(tmp_path, monkeypatch, STACK_OFF, stack=False, fsdp=fsdp)
    on = _run(tmp_path, monkeypatch, STACK_ON, stack=True, fsdp=fsdp)
    for rank in range(WORLD):
        assert len(on[rank]["losses"]) == STEPS
        assert all(torch.isfinite(torch.tensor(on[rank]["losses"] + on[rank]["norms"])))
        assert all(torch.isfinite(torch.tensor(off[rank]["losses"])))
        # Each lever took its own path on the on run and none on the off run.
        assert on[rank]["async_reduces"] > 0 and off[rank]["async_reduces"] == 0
        assert on[rank]["retained_layers"] == 2 and off[rank]["retained_layers"] == 0
        if fsdp:
            # The two FSDP switches each said what they did at the wrap: scheduled or armed, never silent.
            said = " | ".join(on[rank]["wrap_lines"])
            assert "HALO_FSDP_FORWARD_PREFETCH=1: " in said and "HALO_LM_HEAD_OWN_FSDP_UNIT=1: " in said, said
            assert "not armed" not in said, said
            assert not off[rank]["wrap_lines"] or "HALO_" not in " ".join(off[rank]["wrap_lines"])
        # Bit equal at step 1: every switch on leaves the forward of the first step unchanged.
        assert on[rank]["losses"][0] == off[rank]["losses"][0], (on[rank]["losses"], off[rank]["losses"])
        # Later steps follow the all off run closely (the remainder master keeps bf16 expert gradients).
        assert on[rank]["losses"] == pytest.approx(off[rank]["losses"], rel=5e-2)


@pytest.mark.parametrize("fsdp", [False, True], ids=["replicas", "fsdp2-dense"])
def test_ranks_packing_different_token_counts_every_step_stay_in_step(tmp_path, monkeypatch, fsdp):
    """The per rank token count of the packed forward differs at every step: no collective of the stack waits on
    a shape the peers do not have, and the synced parameters end bit equal on both ranks."""
    runs = _run(tmp_path, monkeypatch, STACK_ON, stack=True, fsdp=fsdp, unequal=True)
    assert all(a != b for a, b in zip(runs[0]["tokens"], runs[1]["tokens"], strict=True)), [r["tokens"] for r in runs]
    for run in runs:
        assert len(run["losses"]) == STEPS and all(torch.isfinite(torch.tensor(run["losses"] + run["norms"])))
        assert run["async_reduces"] > 0
    assert torch.equal(runs[0]["synced"], runs[1]["synced"])
    assert runs[0]["losses"] != runs[1]["losses"], "the ranks trained on different tokens"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
