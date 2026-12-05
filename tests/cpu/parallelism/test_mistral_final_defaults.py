#!/usr/bin/env python
"""The final Mistral head's code defaults. With none of the eight stack switches set, the tree takes the stack's all on
path: the same losses, gradient norms and gradient sums as the run that sets each switch to its stack value, and the same
optimizer build lines. Each switch set to ``0`` restores the stock path of its own lever and leaves the others on; all
eight ``0`` is the earlier r2 path, whose step 1 loss is bit equal. The native RMSNorm is the one lever that is not bit
equal to its stock path, so the comparisons that assert bit equal arithmetic hold it off on both sides and cover the
other seven. Two gloo ranks, the tiny Mistral4 config, three steps, every launch a fresh process pair so each module
reads its switch at import as a run would."""

from __future__ import annotations

import logging
import os
import warnings
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor
from transformers import Mistral4Config
from transformers.models.mistral4.modeling_mistral4 import Mistral4ForCausalLM

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.families.mistral4 import EPMistral4MoELayer
from halo.distributed.expert_parallel.families.mistral4_retention import split_checkpoint_budget_mib
from halo.distributed.expert_parallel.moe_layer import grad_sync
from halo.distributed.fsdp import (
    IdentityParamSet,
    _early_head_reduce_enabled,
    _forward_prefetch_enabled,
    _presence_skip_media,
    apply_fsdp2_per_layer,
    mark_text_only_run,
    mixed_precision_policy,
)
from halo.distributed.grad_reduce import async_hook_reduce_enabled, finish_async_grad_reduces
from halo.model_loading.liger.family_specs import mistral4_rms_norm_kernel
from halo.models.attention.mistral4_query_scale import install_query_scale_skip, positions_below
from halo.optimizers.remainder_master import REMAINDER_KEY, is_remainder_master, remainder_master_enabled
from halo.trainers.construction.optimizer_selection import build_optimizer
from halo.trainers.parallelism.ep_layers import EPLayersMixin
from halo.trainers.parallelism.grad_sync import memo_grad_sweep_enabled
from tests.common.gloo import run_gloo_ranks
from tests.common.parallelism import make_parallelism_config

WORLD = 2
STEPS = 3
# What each switch holds when the stack job set it, which is the code default of the final head.
STACK_VALUES = {
    "HALO_BF16_REMAINDER_MASTER": "1",
    "HALO_MISTRAL_SPLIT_CHECKPOINT_MIB": "24576",
    "HALO_ASYNC_HOOK_REDUCE": "1",
    "HALO_FSDP_FORWARD_PREFETCH": "1",
    "HALO_LM_HEAD_OWN_FSDP_UNIT": "1",
    "HALO_MEMO_GRAD_SWEEP": "1",
    "HALO_SKIP_PRESENCE_AGREEMENT": "1",
    "HALO_MISTRAL_NATIVE_RMSNORM": "1",
}
SWITCH_OFF = {name: "0" for name in STACK_VALUES}
# The one default on lever whose path is not bit equal to its stock path: the native norm shifts the step 1 forward, so
# a comparison of the bit exact levers pins it off on both sides rather than pretending the two agree.
NOT_BIT_EQUAL = ("HALO_MISTRAL_NATIVE_RMSNORM",)
BIT_EXACT = tuple(name for name in STACK_VALUES if name not in NOT_BIT_EQUAL)
LIGER_NORM = {name: "0" for name in NOT_BIT_EQUAL}
# Levers the final head keeps off by default; a developer's shell must not turn them on under these tests.
OFF_BY_DEFAULT = (
    "HALO_SHARED_EXPERT_AFTER_ROUTED",
    "HALO_BF16_MOMENTS",
    "HALO_FAST_DW_CAST",
    "HALO_FUSED_CLIP_NORM",
    "HALO_MISTRAL_BF16_EXPERT_GRADS",
)
# Which launch shows each switch, as a key of the worker's record and the value it holds when the switch is on.
MARKERS = {
    "HALO_BF16_REMAINDER_MASTER": "remainder",
    "HALO_MISTRAL_SPLIT_CHECKPOINT_MIB": "retained_layers",
    "HALO_ASYNC_HOOK_REDUCE": "async_reduces",
    "HALO_FSDP_FORWARD_PREFETCH": "prefetch_said",
    "HALO_LM_HEAD_OWN_FSDP_UNIT": "head_reduce_said",
    "HALO_MEMO_GRAD_SWEEP": "memo",
    "HALO_SKIP_PRESENCE_AGREEMENT": "skip_presence",
    "HALO_MISTRAL_NATIVE_RMSNORM": "native_norm",
}
NEEDS_FSDP = ("HALO_FSDP_FORWARD_PREFETCH", "HALO_LM_HEAD_OWN_FSDP_UNIT")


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


class _Lines(logging.Handler):
    def __init__(self, level: int):
        super().__init__(level)
        self.lines: list[str] = []

    def emit(self, record):
        self.lines.append(record.getMessage())


class _Host(EPLayersMixin):
    """The trainer's gradient checkpointing install, which reads the retention budget from the environment."""

    def __init__(self, model, ep_config):
        self.model = model
        self._ep_config = ep_config
        self.parallelism_config = make_parallelism_config(world_size=WORLD, ep_size=WORLD, gpus_per_node=WORLD)
        self.args = SimpleNamespace(gradient_checkpointing=True, gradient_checkpointing_kwargs=None)

    def _top_level_model(self):
        return self.model


def _worker(rank: int, out_dir: str, fsdp: bool) -> None:
    ep = EPConfig(
        1,
        stage_world_size=WORLD,
        nvlink_domain_size=1,
        experts_fsdp_managed=False,
        use_grouped_gemm=False,
        fp32_experts=True,
    )
    # The row's topology: one EP group over every rank, whose router and shared expert gradients the hooks average.
    ep.sweep_reduces_across_replicas = False
    reduces = []
    real_async = grad_sync.reduce_grad_async

    def counting_async(*args, **kwargs):
        reduces.append(1)
        return real_async(*args, **kwargs)

    grad_sync.reduce_grad_async = counting_async
    model = _tiny_model()
    ep.finalize_expert_assignment(model.config.num_local_experts)
    for layer in model.model.layers:
        wrapped = EPMistral4MoELayer(layer.mlp, ep)
        layer.add_module("mlp", wrapped)
        wrapped._use_grouped_mm = True
        wrapped._expert_kernels_warmed = True
    experts = [p for layer in model.model.layers for _, p in layer.mlp.expert_named_params()]
    mark_text_only_run(model)
    # The trainer's own installs: the retention gate under gradient checkpointing, then the FSDP2 wrap.
    host = _Host(model, ep)
    host._install_ep_gradient_checkpointing()
    gate = host._retention_gate
    installed = install_query_scale_skip()
    fsdp_lines = _Lines(logging.WARNING)
    logging.getLogger("halo.distributed.fsdp").addHandler(fsdp_lines)
    if fsdp:
        left_out = IdentityParamSet(p for layer in model.model.layers for p in layer.mlp.parameters())
        policy = mixed_precision_policy(torch.bfloat16, fp32_reduce=True, cast_forward_inputs=True)
        apply_fsdp2_per_layer(model, init_device_mesh("cpu", (WORLD,)), policy, False, left_out, layers_per_unit=1)
    build_lines = _Lines(logging.INFO)
    build_logger = logging.getLogger("halo.optimizers.adamw_bf16")
    build_logger.setLevel(logging.INFO)
    build_logger.addHandler(build_lines)
    args = SimpleNamespace(
        optim="adamw_torch_fused",
        learning_rate=5e-6,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
        weight_decay=0.0,
        gradient_accumulation_steps=1,
    )
    decay = [name for name, _ in model.named_parameters()]
    optimizer = build_optimizer(
        model,
        args,
        decay,
        bf16_optimizer=True,
        config=SimpleNamespace(fp32_non_ep_params=False),
        has_ep_layers=True,
        get_optimizer_cls_and_kwargs=None,
    )
    expert_ids = {id(p) for p in experts}

    losses, norms, grad_sums = [], [], []
    for step in range(STEPS):
        ids, positions = _batch(rank, step)
        kwargs = positions_below(positions.max().item() + 1) if installed else {}
        loss = model(input_ids=ids, position_ids=positions, use_cache=False, **kwargs).logits.float().square().mean()
        loss.backward()
        # The trainer's sweep: finish the asynchronous hook reduces first, then average what the hooks left alone.
        finish_async_grad_reduces()
        for p in model.parameters():
            if p.grad is not None and id(p) in expert_ids:
                grad = p.grad.float()
                dist.all_reduce(grad)
                p.grad = (grad / WORLD).to(p.grad.dtype)
        grads = [
            (p.grad.to_local() if isinstance(p.grad, DTensor) else p.grad).double()
            for p in model.parameters()
            if p.grad is not None
        ]
        norms.append(torch.sqrt(sum(g.square().sum() for g in grads)).item())
        grad_sums.append(sum(g.abs().sum() for g in grads).item())
        optimizer.step()
        optimizer.zero_grad()
        losses.append(loss.detach().float().item())
    said = " | ".join(fsdp_lines.lines)
    record = {
        "losses": losses,
        "norms": norms,
        "grad_sums": grad_sums,
        "build_lines": [line for line in build_lines.lines if "AdamWBF16 optimizer:" in line],
        "expert_dtypes": sorted({str(p.dtype) for p in experts}),
        "remainder": all(is_remainder_master(p) and REMAINDER_KEY in optimizer.state[p] for p in experts),
        "retained_layers": gate.retained_layers if gate is not None else 0,
        "async_reduces": len(reduces),
        "prefetch_said": "HALO_FSDP_FORWARD_PREFETCH=1: " in said,
        "head_reduce_said": "HALO_LM_HEAD_OWN_FSDP_UNIT=1: " in said and "not armed" not in said,
        "memo": memo_grad_sweep_enabled(),
        "skip_presence": _presence_skip_media(model) is not None,
        "native_norm": mistral4_rms_norm_kernel() == "native",
    }
    torch.save(record, os.path.join(out_dir, f"{rank}.pt"))


_LAUNCHES: dict[tuple, list[dict]] = {}


def _launch(tmp_path_factory, label: str, env: dict[str, str], fsdp: bool) -> list[dict]:
    """The records of the two ranks for one environment, run once per test session."""
    key = (label, fsdp)
    if key not in _LAUNCHES:
        out = tmp_path_factory.mktemp(f"{label}-{'fsdp' if fsdp else 'replicas'}")
        with pytest.MonkeyPatch.context() as patch, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for name in (*STACK_VALUES, *OFF_BY_DEFAULT):
                patch.delenv(name, raising=False)
            for name, value in env.items():
                patch.setenv(name, value)
            run_gloo_ranks(_worker, WORLD, str(out), fsdp)
        _LAUNCHES[key] = [torch.load(out / f"{rank}.pt") for rank in range(WORLD)]
    return _LAUNCHES[key]


def _switch_is_on(record: dict, name: str):
    marker = record[MARKERS[name]]
    return bool(marker)


@pytest.mark.parametrize("fsdp", [False, True], ids=["replicas", "fsdp2-dense"])
def test_the_default_tree_takes_the_stack_all_on_path(tmp_path_factory, fsdp):
    default = _launch(tmp_path_factory, "default", {}, fsdp)
    stack = _launch(tmp_path_factory, "stack", STACK_VALUES, fsdp)
    for rank in range(WORLD):
        for name in STACK_VALUES:
            if fsdp or name not in NEEDS_FSDP:
                assert _switch_is_on(default[rank], name), f"{name} is not on with nothing set (rank {rank})"
        assert default[rank]["retained_layers"] == 2 and default[rank]["async_reduces"] > 0
        assert default[rank]["expert_dtypes"] == [str(torch.bfloat16)]
        # The same arithmetic as the run that sets every switch to the stack's value, to the bit.
        for key in ("losses", "norms", "grad_sums", "expert_dtypes", "async_reduces", "retained_layers"):
            assert default[rank][key] == stack[rank][key], (key, rank)
        assert all(torch.isfinite(torch.tensor(default[rank]["losses"] + default[rank]["norms"])))
    # The optimizer's build lines (main process only) say the remainder master took the experts.
    assert default[0]["build_lines"] == stack[0]["build_lines"]
    assert any("expert params are bf16 weights with an int16 remainder" in line for line in default[0]["build_lines"])


@pytest.mark.parametrize("name", list(STACK_VALUES))
def test_a_switch_set_to_zero_restores_its_own_stock_path(tmp_path_factory, name):
    fsdp = name in NEEDS_FSDP
    # The norm is held off on both sides, so every lever compared here is one of the bit exact seven.
    default = _launch(tmp_path_factory, "default-liger-norm", LIGER_NORM, fsdp)
    run = _launch(tmp_path_factory, f"off-{name}", {**LIGER_NORM, name: "0"}, fsdp)
    for rank in range(WORLD):
        assert not _switch_is_on(run[rank], name), f"{name}=0 left its lever on (rank {rank})"
        for other in BIT_EXACT:
            if other != name and (fsdp or other not in NEEDS_FSDP):
                assert _switch_is_on(run[rank], other), f"{name}=0 also turned {other} off (rank {rank})"
        # Step 1's forward is the default's, whichever bit exact lever is off; later steps stay close.
        if name in BIT_EXACT:
            assert run[rank]["losses"][0] == default[rank]["losses"][0]
        assert run[rank]["losses"] == pytest.approx(default[rank]["losses"], rel=5e-2)
    if name == "HALO_BF16_REMAINDER_MASTER":
        assert run[0]["expert_dtypes"] == [str(torch.float32)]
        assert not any("int16 remainder" in line for line in run[0]["build_lines"])


@pytest.mark.parametrize("fsdp", [False, True], ids=["replicas", "fsdp2-dense"])
def test_all_eight_switches_at_zero_are_the_r2_path(tmp_path_factory, fsdp):
    default = _launch(tmp_path_factory, "default-liger-norm", LIGER_NORM, fsdp)
    r2 = _launch(tmp_path_factory, "r2", SWITCH_OFF, fsdp)
    for rank in range(WORLD):
        assert not any(_switch_is_on(r2[rank], name) for name in STACK_VALUES)
        assert r2[rank]["expert_dtypes"] == [str(torch.float32)]
        assert r2[rank]["async_reduces"] == 0 and r2[rank]["retained_layers"] == 0
        assert r2[rank]["losses"][0] == default[rank]["losses"][0]
        assert r2[rank]["losses"] == pytest.approx(default[rank]["losses"], rel=5e-2)
    assert not any("int16 remainder" in line for line in r2[0]["build_lines"])


def test_the_unset_defaults_and_the_levers_kept_off(monkeypatch):
    for name in (*STACK_VALUES, *OFF_BY_DEFAULT):
        monkeypatch.delenv(name, raising=False)
    readers = {
        "HALO_BF16_REMAINDER_MASTER": remainder_master_enabled,
        "HALO_ASYNC_HOOK_REDUCE": async_hook_reduce_enabled,
        "HALO_FSDP_FORWARD_PREFETCH": _forward_prefetch_enabled,
        "HALO_LM_HEAD_OWN_FSDP_UNIT": _early_head_reduce_enabled,
        "HALO_MEMO_GRAD_SWEEP": memo_grad_sweep_enabled,
    }
    for name, read in readers.items():
        assert read() is True, f"{name} is not on with nothing set"
        monkeypatch.setenv(name, "0")
        assert read() is False, f"{name}=0 does not turn it off"
        monkeypatch.setenv(name, "1")
        assert read() is True
        monkeypatch.delenv(name)
    assert split_checkpoint_budget_mib() == 24576
    monkeypatch.setenv("HALO_MISTRAL_SPLIT_CHECKPOINT_MIB", "0")
    assert split_checkpoint_budget_mib() == 0
    assert mistral4_rms_norm_kernel() == "native", "the native RMSNorm is on with nothing set"
    monkeypatch.setenv("HALO_MISTRAL_NATIVE_RMSNORM", "0")
    assert mistral4_rms_norm_kernel() == "liger", "HALO_MISTRAL_NATIVE_RMSNORM=0 must restore Liger"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
