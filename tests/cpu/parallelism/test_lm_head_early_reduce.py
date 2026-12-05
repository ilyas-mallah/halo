#!/usr/bin/env python
"""``HALO_LM_HEAD_OWN_FSDP_UNIT``: the ``lm_head`` gradient reduce-scatters when it is complete in the backward, not in the
root's final callback. On two gloo ranks the weights, gradients and loss are bit equal to the stock wrap, whether the head
is called as a module or its weight is read directly (the chunked log-prob and fused-loss paths), the head's reduce moves
from last to first, and a root group that holds more than the head's weight, a tied head or a frozen one leave the schedule
alone with a warning."""

from __future__ import annotations

import datetime
import hashlib
import json
import logging
import os
from types import MethodType, SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.fsdp._fully_shard import _fsdp_param_group
from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState
from torch.distributed.tensor import DTensor
from transformers.modeling_outputs import CausalLMOutputWithPast

from halo.distributed import fsdp
from halo.distributed.fsdp import IdentityParamSet, apply_fsdp2_per_layer, mark_text_only_run, mixed_precision_policy
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from tests.common.gloo import run_gloo_ranks
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

SWITCH = "HALO_LM_HEAD_OWN_FSDP_UNIT"
WORLD = 2
VOCAB = 128
LAYERS = 4
STEPS = 2
LR = 0.05
CASES = [
    {"name": "module-reentrant", "direct": False, "gc": "reentrant"},
    {"name": "direct-reentrant", "direct": True, "gc": "reentrant"},
    {"name": "direct-nonreentrant", "direct": True, "gc": "nonreentrant"},
    {"name": "direct-nogc", "direct": True, "gc": "off"},
]
UNARMED = [
    {"name": "frozen", "direct": False, "gc": "off", "frozen": True},
    {"name": "root-holds-more", "direct": False, "gc": "off", "extra": True},
]
# A tied head shares its weight with the embedding, whose backward ends the pass: the hook may arm, and then fires there.
# The head's gradient completes while its group is not PRE_BACKWARD: the hook stays out, and says so once.
OPAQUE = {"name": "opaque-output", "direct": "opaque", "gc": "off"}
TIED = {"name": "tied", "direct": False, "gc": "off", "tie": True}


def _direct_forward(self, input_ids, **_kwargs):
    """The head's weight read directly, as the chunked log-prob sweep and the fused loss read it: ``lm_head.forward`` never
    runs, so only the root's pre-forward hook has gathered the weight."""
    hidden = self.model(input_ids=input_ids).last_hidden_state
    return CausalLMOutputWithPast(logits=F.linear(hidden, self.lm_head.weight))


def _opaque_forward(self, input_ids, **_kwargs):
    """The same, returned in a container FSDP2 cannot see tensors in, so the root never registers its pre-backward hook and
    its group is not ``PRE_BACKWARD`` when the head's gradient completes."""
    hidden = self.model(input_ids=input_ids).last_hidden_state
    return SimpleNamespace(logits=F.linear(hidden, self.lm_head.weight))


def _digest(tensor: torch.Tensor) -> str:
    local = (tensor.to_local() if isinstance(tensor, DTensor) else tensor).detach().contiguous().reshape(-1)
    return hashlib.sha256(local.view(torch.uint8).numpy().tobytes()).hexdigest()[:16]


class _Records(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def _train(case: dict, switch: str, mesh) -> dict:
    os.environ[SWITCH] = switch
    torch.manual_seed(0)
    overrides = {"num_hidden_layers": LAYERS, "vocab_size": VOCAB, "tie_word_embeddings": case.get("tie", False)}
    model = tiny_family_model(TINY_DENSE_FAMILIES["qwen3"], overrides=overrides)
    model.train()
    mark_text_only_run(model)
    if case["gc"] != "off":
        kwargs = {"use_reentrant": case["gc"] == "reentrant", "every_n_layers": 1}
        enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs=kwargs)
    if case.get("frozen"):
        model.lm_head.weight.requires_grad_(False)
    if case.get("extra"):
        model.register_parameter("extra", torch.nn.Parameter(torch.zeros(4)))
    if case["direct"]:
        model.forward = MethodType(_opaque_forward if case["direct"] == "opaque" else _direct_forward, model)
    records = _Records()
    logger = logging.getLogger(fsdp.logger.name)
    logger.addHandler(records)
    policy = mixed_precision_policy(torch.bfloat16, fp32_reduce=True, cast_forward_inputs=True)
    apply_fsdp2_per_layer(model, mesh, policy, False, IdentityParamSet(), layers_per_unit=2)

    head_numel = model.lm_head.weight.numel()
    order: list[int] = []
    real = _fsdp_param_group.foreach_reduce

    def spy(fsdp_params, unsharded_grads, *args, **kwargs):
        order.append(sum(grad.numel() for grad in unsharded_grads))
        return real(fsdp_params, unsharded_grads, *args, **kwargs)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=LR)
    record = {"loss": [], "grads": [], "weights": [], "orders": [], "head_numel": head_numel, "log": records.messages}
    _fsdp_param_group.foreach_reduce = spy
    try:
        for step in range(STEPS):
            generator = torch.Generator().manual_seed(10_000 * step + dist.get_rank())
            ids = torch.randint(0, VOCAB, (1, 10), generator=generator)
            logits = model(input_ids=ids).logits.float()
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), ids[:, 1:].reshape(-1))
            loss.backward()
            record["loss"].append(float(loss))
            record["grads"].append([_digest(p.grad) if p.grad is not None else None for p in params])
            record["orders"].append(list(order))
            order.clear()
            optimizer.step()
            model.zero_grad()
            record["weights"].append([_digest(p) for p in params])
    finally:
        _fsdp_param_group.foreach_reduce = real
        logger.removeHandler(records)
    return record


def _worker(rank: int, out: str) -> None:
    mesh = init_device_mesh("cpu", (WORLD,))
    results = {}
    for case in [*CASES, *UNARMED, TIED, OPAQUE]:
        for switch in ("0", "1"):
            try:
                results[f"{case['name']}|{switch}"] = _train(case, switch, mesh)
            except Exception as error:  # every rank builds the same structure, so a raise is on all
                results[f"{case['name']}|{switch}"] = {"error": f"{type(error).__name__}: {error}"}
    with open(f"{out}.{rank}", "w") as fh:
        json.dump(results, fh)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("head") / "runs")
    run_gloo_ranks(_worker, WORLD, out, pg_timeout=datetime.timedelta(seconds=120))
    per_rank = []
    for rank in range(WORLD):
        with open(f"{out}.{rank}") as fh:
            per_rank.append(json.load(fh))
    return per_rank


def _pair(rank_runs: dict, name: str) -> tuple[dict, dict]:
    for arm in ("0", "1"):
        if "error" in rank_runs[f"{name}|{arm}"]:
            pytest.fail(f"{name}|{arm} raised: {rank_runs[f'{name}|{arm}']['error']}")
    return rank_runs[f"{name}|0"], rank_runs[f"{name}|1"]


@pytest.mark.parametrize("case", [*CASES, *UNARMED, TIED, OPAQUE], ids=lambda case: case["name"])
def test_the_switch_trains_bit_for_bit_like_the_stock_wrap(runs, case):
    for rank_runs in runs:
        stock, fast = _pair(rank_runs, case["name"])
        for key in ("loss", "grads", "weights"):
            assert fast[key] == stock[key], f"{case['name']}: {key} differs with the head reduce on"
        assert [sorted(order) for order in fast["orders"]] == [sorted(order) for order in stock["orders"]], (
            "the same reduce-scatters ran, in another order"
        )


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["name"])
def test_the_head_reduces_first_with_the_switch_and_after_every_layer_unit_without(runs, case):
    for rank_runs in runs:
        stock, fast = _pair(rank_runs, case["name"])
        head = stock["head_numel"]
        for step in range(STEPS):
            before, after = stock["orders"][step], fast["orders"][step]
            units = [size for size in before if size != head and size > head * 4]
            assert before.count(head) == 1 and after.count(head) == 1, (before, after)
            # Stock: the head's reduce comes with the root's final callback, behind every layer unit.
            assert before.index(head) > max(i for i, size in enumerate(before) if size in units), before
            # On: it starts before the first layer unit's.
            assert after.index(head) < min(i for i, size in enumerate(after) if size in units), after


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["name"])
def test_on_is_loud_once_and_off_is_silent(runs, case):
    for rank_runs in runs:
        stock, fast = _pair(rank_runs, case["name"])
        assert not [m for m in stock["log"] if SWITCH in m]
        assert (
            len([m for m in fast["log"] if f"{SWITCH}=1" in m]) == 1 and "as soon as it is complete" in fast["log"][-1]
        )


def test_a_group_that_is_not_pre_backward_keeps_the_stock_order_and_says_so_once(runs):
    for rank_runs in runs:
        stock, fast = _pair(rank_runs, OPAQUE["name"])
        assert fast["orders"] == stock["orders"]
        skipped = [m for m in fast["log"] if "not PRE_BACKWARD" in m]
        assert len(skipped) == 1, fast["log"]


@pytest.mark.parametrize("case", UNARMED, ids=lambda case: case["name"])
def test_a_root_that_is_not_only_the_head_says_so_and_keeps_the_stock_order(runs, case):
    for rank_runs in runs:
        stock, fast = _pair(rank_runs, case["name"])
        messages = [m for m in fast["log"] if f"{SWITCH}=1" in m]
        assert len(messages) == 1 and "not armed" in messages[0], messages
        assert fast["orders"] == stock["orders"]


@pytest.fixture
def single_rank_mesh(tmp_path):
    dist.init_process_group("gloo", rank=0, world_size=1, init_method=f"file://{tmp_path / 'pg'}")
    try:
        yield init_device_mesh("cpu", (1,))
    finally:
        dist.destroy_process_group()


def test_the_group_internals_the_hook_drives_exist(single_rank_mesh):
    """The FSDP2 members ``_install_early_head_reduce`` reads, on the installed torch."""
    head = torch.nn.Linear(4, 4, bias=False)
    root = torch.nn.Sequential(head)
    fully_shard(root, mesh=single_rank_mesh)
    group = root._get_fsdp_state()._fsdp_param_group
    assert len(group.fsdp_params) == 1 and group.fsdp_params[0]._module_info.module is head
    assert callable(group.post_backward) and isinstance(group._training_state, TrainingState)
    assert group.fsdp_params[0].sharded_param.requires_grad
    assert callable(_fsdp_param_group.foreach_reduce)


class _FsdpStub(nn.Module):
    """A root with an FSDP2 state holding a group, and an ``lm_head``; the group's contents are never read."""

    def __init__(self):
        super().__init__()
        self.lm_head = nn.Linear(2, 2)

    def _get_fsdp_state(self):
        return SimpleNamespace(_fsdp_param_group=object())


def _fsdp_stub(*, text_only: bool = False) -> nn.Module:
    model = _FsdpStub()
    if text_only:
        fsdp.mark_text_only_run(model)
    return model


def test_a_run_not_marked_text_only_is_not_armed_and_says_so(caplog):
    with caplog.at_level(logging.WARNING, logger=fsdp.logger.name):
        assert fsdp._install_early_head_reduce(_fsdp_stub()) is False
    assert [m for m in caplog.messages if "not armed" in m and "not marked text-only" in m]


def test_a_model_with_an_mtp_head_is_not_armed_and_says_so(monkeypatch, caplog):
    model = _fsdp_stub(text_only=True)
    monkeypatch.setattr(fsdp, "find_mtp_head", lambda wrapped: object())
    with caplog.at_level(logging.WARNING, logger=fsdp.logger.name):
        assert fsdp._install_early_head_reduce(model) is False
    assert [m for m in caplog.messages if "not armed" in m and "MTP head" in m]


def test_a_root_that_is_not_an_fsdp2_module_is_not_armed_and_says_so(caplog):
    with caplog.at_level(logging.WARNING, logger=fsdp.logger.name):
        assert fsdp._install_early_head_reduce(SimpleNamespace(lm_head=nn.Linear(2, 2))) is False
    assert [m for m in caplog.messages if "not armed" in m and "not an FSDP2 module" in m]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
