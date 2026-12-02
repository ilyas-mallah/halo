#!/usr/bin/env python
"""Identical parameters and gradients after a step with the explicit forward prefetch on and off, on two gloo ranks.
The chain issues each decoder unit's all-gather at the previous unit's pre-forward, so the proof is that the earlier
issue moves the same bytes: every parameter, gradient and loss must match the default path bitwise, across unit sizes,
both reshard modes and reentrant checkpointing."""

import datetime
import json
import os

import pytest
import torch
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor

from halo.distributed.fsdp import (
    FORWARD_PREFETCH_ENV,
    IdentityParamSet,
    apply_fsdp2_per_layer,
    forward_prefetch_enabled,
    fsdp2_modules,
    mixed_precision_policy,
)
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from tests.common.gloo import run_gloo_ranks
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

WORLD = 2
PG_TIMEOUT = datetime.timedelta(seconds=120)
SEED = 0
VOCAB = 128
LAYERS = 4
LR = 0.05
STEPS = 2
# A same-path comparison, not one against a reference: bitwise or the arm is wrong.
SHAPES = {
    f"units{units}-raf{raf}-reentrant{reentrant}": (units, raf, reentrant)
    for units in (1, 2)
    for raf in (False, True)
    for reentrant in (False, True)
}


def _rows(rank: int, step: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(10_000 * step + rank)
    length = 5 + 3 * step
    return torch.randint(0, VOCAB, (1, length), generator=generator)


def _loss(model: torch.nn.Module, rows: torch.Tensor) -> torch.Tensor:
    logits = model(input_ids=rows).logits
    return F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), rows[:, 1:].reshape(-1), reduction="sum")


def _full(tensor: torch.Tensor) -> torch.Tensor:
    """COLLECTIVE for a DTensor."""
    return (tensor.full_tensor() if isinstance(tensor, DTensor) else tensor).detach().float().clone()


def _links(model: torch.nn.Module) -> int:
    """One count per distinct FSDP state: a multi-layer unit shares one state across its modules."""
    states = {id(state): state for state in (m._get_fsdp_state() for m in fsdp2_modules(model))}
    return sum(len(state._states_to_forward_prefetch) for state in states.values())


def _max_diff(left: list, right: list) -> float:
    return (torch.tensor(left) - torch.tensor(right)).abs().max().item()


def _run_case(rank: int, mesh, units: int, raf: bool, reentrant: bool) -> dict:
    """One seeded model, two steps; parameters after the last update and gradients after its backward."""
    torch.manual_seed(SEED)
    model = tiny_family_model(TINY_DENSE_FAMILIES["qwen3"], overrides={"num_hidden_layers": LAYERS, "vocab_size": VOCAB})
    if reentrant:
        enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    model = model.train()
    policy = mixed_precision_policy(torch.float32, fp32_reduce=True, cast_forward_inputs=True)
    apply_fsdp2_per_layer(model, mesh, policy, raf, IdentityParamSet(), layers_per_unit=units)
    params = list(model.parameters())
    optimizer = torch.optim.SGD(params, lr=LR)
    record: dict = {"loss": [], "params": [], "grads": []}
    for step in range(STEPS):
        loss = _loss(model, _rows(rank, step))
        loss.backward()
        if step == STEPS - 1:
            record["grads"] = [_full(p.grad).tolist() for p in params if p.grad is not None]
        optimizer.step()
        optimizer.zero_grad()
        record["loss"].append(loss.detach().item())
    record["params"] = [_full(p).tolist() for p in params]
    record["links"] = _links(model)
    return record


def _case_with_knob(rank: int, mesh, out: dict, name: str, units: int, raf: bool, reentrant: bool) -> None:
    try:
        os.environ.pop(FORWARD_PREFETCH_ENV, None)
        assert not forward_prefetch_enabled()
        off = _run_case(rank, mesh, units, raf, reentrant)
        os.environ[FORWARD_PREFETCH_ENV] = "1"
        assert forward_prefetch_enabled()
        on = _run_case(rank, mesh, units, raf, reentrant)
        out[name] = {
            "param_max": max((_max_diff(a, b) for a, b in zip(on["params"], off["params"], strict=True)), default=0.0),
            "grad_max": max((_max_diff(a, b) for a, b in zip(on["grads"], off["grads"], strict=True)), default=0.0),
            "loss_off": off["loss"],
            "loss_on": on["loss"],
            "links_off": off["links"],
            "links_on": on["links"],
        }
    except Exception as error:
        out[name] = {"error": f"{type(error).__name__}: {error}"}
    finally:
        os.environ.pop(FORWARD_PREFETCH_ENV, None)


def _worker(rank: int, out: str) -> None:
    mesh = init_device_mesh("cpu", (WORLD,))
    results: dict = {}
    for name, (units, raf, reentrant) in SHAPES.items():
        _case_with_knob(rank, mesh, results, name, units, raf, reentrant)
    with open(f"{out}.{rank}", "w") as fh:
        json.dump(results, fh)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("forward-prefetch") / "runs")
    run_gloo_ranks(_worker, WORLD, out, pg_timeout=PG_TIMEOUT)
    per_rank = []
    for rank in range(WORLD):
        with open(f"{out}.{rank}") as fh:
            per_rank.append(json.load(fh))
    return per_rank


def test_every_shape_matches_the_default_path_bitwise(runs):
    for rank, results in enumerate(runs):
        for name, record in results.items():
            assert "error" not in record, f"rank {rank} {name}: {record.get('error')}"
            assert record["param_max"] == 0.0, f"rank {rank} {name}: parameters differ"
            assert record["grad_max"] == 0.0, f"rank {rank} {name}: gradients differ"
            assert record["loss_on"] == record["loss_off"], f"rank {rank} {name}: loss differs"


def test_the_chain_is_armed_only_with_the_knob(runs):
    for rank, results in enumerate(runs):
        for name, record in results.items():
            assert "error" not in record, f"rank {rank} {name}: {record.get('error')}"
            units, _, _ = SHAPES[name]
            expected = LAYERS // units
            assert record["links_off"] == 0, f"rank {rank} {name}: links armed with the knob off"
            assert record["links_on"] == expected, f"rank {rank} {name}: {record['links_on']} links, {expected} wanted"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
