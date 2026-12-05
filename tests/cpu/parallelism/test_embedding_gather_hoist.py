#!/usr/bin/env python
"""The head embedding tables' all-gather moves to the optimizer step's tail (``hoist_embedding_gathers``) on a tiny
Gemma 4: the group carrying both tables is the one hoisted, the gather leaves the forward, and no arithmetic changes."""

import contextlib
import datetime
import hashlib
import json
import os
import types
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp._fully_shard import _fsdp_param_group
from torch.distributed.tensor import DTensor

from halo.distributed import fsdp
from halo.distributed.fsdp import (
    EMBEDDING_GATHER_HOIST,
    IdentityParamSet,
    apply_fsdp2_per_layer,
    head_embedding_param_groups,
    hoist_embedding_gathers,
    mixed_precision_policy,
)
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from tests.common.gloo import run_gloo_ranks
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

WORLD = 2
VOCAB = 128
LAYERS = 2
STEPS = 3
LR = 0.05
PG_TIMEOUT = datetime.timedelta(seconds=120)


def _build() -> tuple[torch.nn.Module, list, torch.optim.Optimizer]:
    """The row's shape: per-layer FSDP2 with ``reshard_after_forward`` off, the tables gathered once a step."""
    torch.manual_seed(0)
    model = tiny_family_model(
        TINY_MOE_FAMILIES["gemma4_text"], overrides={"num_hidden_layers": LAYERS, "vocab_size": VOCAB}
    )
    model.train()
    policy = mixed_precision_policy(torch.bfloat16, fp32_reduce=True, cast_forward_inputs=True)
    apply_fsdp2_per_layer(model, init_device_mesh("cpu", (WORLD,)), policy, False, IdentityParamSet())
    params = [param for param in model.parameters() if param.requires_grad]
    return model, fsdp.fsdp2_param_groups(model), torch.optim.SGD(params, lr=LR)


def _ids(step: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(1_000 + step)
    return torch.randint(0, VOCAB, (1, 8), generator=generator)


def _loss(model: torch.nn.Module, step: int) -> torch.Tensor:
    logits = model(input_ids=_ids(step)).logits.float()
    return F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), _ids(step)[:, 1:].reshape(-1))


def _digest(tensor: torch.Tensor) -> str:
    """This rank's piece of a parameter, bit for bit."""
    local = (tensor.to_local() if isinstance(tensor, DTensor) else tensor).detach().contiguous().reshape(-1)
    return hashlib.sha256(local.view(torch.uint8).numpy().tobytes()).hexdigest()[:16]


@contextlib.contextmanager
def _watch_gathers():
    """Every all-gather issued, as the first parameter of the group that issued it."""
    real = _fsdp_param_group.foreach_all_gather
    issued: list[object] = []

    def foreach_all_gather(fsdp_params, *args, **kwargs):
        issued.append(fsdp_params[0])
        return real(fsdp_params, *args, **kwargs)

    with patch.object(_fsdp_param_group, "foreach_all_gather", foreach_all_gather):
        yield issued


def _head_gathers(issued: list, head_params: list) -> int:
    """How many of the issued all-gathers belong to a head embedding group."""
    return sum(any(param is head for param in head_params) for head in issued)


def _run(hoist: bool) -> dict:
    """Three steps, recording where the head group's gather is issued and what the step produced."""
    model, groups, optimizer = _build()
    tables = [model.get_input_embeddings(), model.get_per_layer_input_embeddings()]
    head = head_embedding_param_groups(model)
    if hoist:
        assert hoist_embedding_gathers(model, optimizer) == len(head)
    head_params = [group.fsdp_params[0] for group in head]
    record = {
        "tables": [list(table.weight.shape) for table in tables],
        "groups": len(fsdp.fsdp2_param_groups(model)),
        # Each table gathered by exactly one group, and these are the groups the hoist was given.
        "table_groups": [
            sum(any(param.sharded_param is table.weight for param in group.fsdp_params) for group in head)
            for table in tables
        ],
        "head_groups": len(head),
        "params": [param for param in model.parameters() if param.requires_grad],
        "loss": [],
        "forward_gathers": [],
        "after_step_gathers": [],
        "weights": [],
    }
    with _watch_gathers() as issued:
        for step in range(STEPS):
            loss = _loss(model, step)
            loss.backward()
            fsdp.complete_fsdp2_post_backward(groups)
            fsdp.reject_unfinished_fsdp2_backward(groups)
            record["forward_gathers"].append(_head_gathers(issued, head_params))
            issued.clear()
            optimizer.step()
            record["after_step_gathers"].append(_head_gathers(issued, head_params))
            issued.clear()
            model.zero_grad()
            record["loss"].append(float(loss))
            record["weights"].append([_digest(param) for param in record["params"]])
    record.pop("params")
    return record


def _worker(rank: int, out: str) -> None:
    results = {
        "plain": _run(hoist=False),
        "hoisted": _run(hoist=True),
        "install": _install_case(),
    }
    with open(f"{out}.{rank}", "w") as fh:
        json.dump(results, fh)


def _install_case() -> dict:
    """The trainer's install is off unless the flag asks, and registers one hook however often it is reached."""
    installed = {}
    for flag in ("on", "off", "unset"):
        model, _groups, optimizer = _build()
        trainer = types.SimpleNamespace(model=model, optimizer=optimizer)
        with patch.dict("os.environ", {EMBEDDING_GATHER_HOIST: "1" if flag == "on" else "0"}):
            if flag == "unset":
                os.environ.pop(EMBEDDING_GATHER_HOIST)
            DistributedTrainerMixin._install_embedding_gather_hoist(trainer)
            DistributedTrainerMixin._install_embedding_gather_hoist(trainer)
        installed[flag] = len(optimizer._optimizer_step_post_hooks)
    return installed


def _spawn(tmp_path_factory) -> list[dict]:
    out = str(tmp_path_factory.mktemp("hoist") / "runs")
    run_gloo_ranks(_worker, WORLD, out, pg_timeout=PG_TIMEOUT)
    per_rank = []
    for rank in range(WORLD):
        with open(f"{out}.{rank}") as fh:
            per_rank.append(json.load(fh))
    return per_rank


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    return _spawn(tmp_path_factory)


def test_both_head_tables_are_found_and_gathered_once_each(runs):
    for rank in runs:
        # The token table is tied to lm_head and reserved for the root group, so the two land in two groups.
        assert rank["hoisted"]["head_groups"] == 2
        assert rank["hoisted"]["table_groups"] == [1, 1]
        assert rank["hoisted"]["tables"] == rank["plain"]["tables"]


def test_the_hoist_moves_the_head_gather_out_of_the_forward(runs):
    for rank in runs:
        # Nothing hoisted yet before the first step's forward, so that one still gathers; every later forward does not.
        assert rank["plain"]["forward_gathers"] == [2, 2, 2]
        assert rank["plain"]["after_step_gathers"] == [0, 0, 0]
        assert rank["hoisted"]["forward_gathers"] == [2, 0, 0]
        assert rank["hoisted"]["after_step_gathers"] == [2, 2, 2]


def test_the_hoist_changes_no_loss_and_no_parameter(runs):
    for rank in runs:
        assert rank["hoisted"]["loss"] == rank["plain"]["loss"]
        assert rank["hoisted"]["weights"] == rank["plain"]["weights"]


def test_a_gemma_without_per_layer_embeddings_hoists_the_token_table_only():
    """The 26B-A4B has no per layer embedding (``hidden_size_per_layer_input`` is 0), so its accessor raises
    ``AttributeError``, which the table search must read as no second table."""
    from halo.distributed.fsdp import _head_embedding_tables

    model = tiny_family_model(
        TINY_MOE_FAMILIES["gemma4_text"],
        overrides={"num_hidden_layers": LAYERS, "vocab_size": VOCAB, "hidden_size_per_layer_input": 0},
    )
    with pytest.raises(AttributeError):
        model.get_per_layer_input_embeddings()
    assert _head_embedding_tables(model) == [model.get_input_embeddings()]


def test_the_hoist_is_off_unset_and_the_install_runs_once(runs):
    for rank in runs:
        assert rank["install"] == {"on": 1, "off": 0, "unset": 0}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
