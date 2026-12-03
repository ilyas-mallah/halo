#!/usr/bin/env python
"""W5 on a per-expert checkpoint: the fuser stacks each rank's experts in placement slot order, so the router's slot
lookup finds the expert it routed to. With no table, or a row the contiguous split already is, the banks are the
ascending stack the fuser always built."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForCausalLM

import halo.model_loading.parallel.ep as ep_lazy_loader
from halo.distributed.expert_parallel.placement import ExpertPlacementTable
from halo.model_loading.parallel.ep import load_ep_model_lazy
from halo.model_loading.parallel.expert_fuser import ExpertFuser
from tests.common.models import TINY_NEMOTRON_H_CONFIG
from tests.common.nemotron_h import write_tiny_lightning_checkpoint
from tests.common.parallelism import single_process_ep_config, stubbed_rank_ep_config

E = TINY_NEMOTRON_H_CONFIG["n_routed_experts"]
EP_SIZE = 2
PER_RANK = E // EP_SIZE
MOE_BLOCKS = tuple(i for i, kind in enumerate(TINY_NEMOTRON_H_CONFIG["layers_block_type"]) if kind == "moe")
# One row per MoE block: reversed, rotated, and a shuffle no sort or shift reproduces.
ROWS = {
    MOE_BLOCKS[0]: tuple(reversed(range(E))),
    MOE_BLOCKS[1]: tuple((slot + 3) % E for slot in range(E)),
    MOE_BLOCKS[2]: (5, 2, 7, 0, 3, 6, 1, 4),
}
_UP, _DOWN = "experts.up_proj", "experts.down_proj"


def _expert(up: torch.Tensor, down: torch.Tensor, token: torch.Tensor) -> torch.Tensor:
    return (torch.relu(token @ up.T) ** 2) @ down.T


@pytest.fixture(autouse=True)
def _no_ep_layers(monkeypatch):
    """EP patching needs DeepEP at ``ep_size > 1``, and the banks are compared as the loader leaves them."""
    monkeypatch.setattr(ep_lazy_loader, "apply_ep_layers", lambda model, *a, **k: model)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory) -> str:
    directory = tmp_path_factory.mktemp("w5_lightning")
    write_tiny_lightning_checkpoint(directory)
    return str(directory)


def _load(path: str, config) -> dict[str, torch.Tensor]:
    return load_ep_model_lazy(
        path,
        config,
        AutoConfig.from_pretrained(path),
        dtype=torch.bfloat16,
        trust_remote_code=False,
        model_class=AutoModelForCausalLM,
    ).state_dict()


def _banks(state: dict[str, torch.Tensor]) -> dict[tuple[int, str], torch.Tensor]:
    """``(block index, "experts.up_proj" or "experts.down_proj")`` to the loaded bank."""
    banks = {}
    for key, tensor in state.items():
        for name in (_UP, _DOWN):
            if key.endswith(name):
                banks[(int(key.split("layers.")[1].split(".")[0]), name)] = tensor
    return banks


def _rank_state(path: str, rank: int, table: ExpertPlacementTable | None):
    config = stubbed_rank_ep_config(EP_SIZE, EP_SIZE, rank, E)
    config.expert_placement = table
    return _banks(_load(path, config))


def test_each_rank_loads_its_slots_in_placement_order(checkpoint):
    control = _banks(_load(checkpoint, single_process_ep_config(E)))
    table = ExpertPlacementTable(ROWS, E, EP_SIZE)
    assert len(control) == 2 * len(MOE_BLOCKS)
    for rank in range(EP_SIZE):
        placed = _rank_state(checkpoint, rank, table)
        assert placed.keys() == control.keys()
        for (block, name), bank in placed.items():
            ids = ROWS[block][rank * PER_RANK : (rank + 1) * PER_RANK]
            assert torch.equal(bank, control[(block, name)][list(ids)]), (rank, block, name, ids)


def test_a_routed_token_reaches_its_own_experts_weights_through_the_slot_lookup(checkpoint):
    """Rank exchange on CPU: the token routed to expert ``e`` goes to the rank and local slot the table names."""
    control = _banks(_load(checkpoint, single_process_ep_config(E)))
    table = ExpertPlacementTable(ROWS, E, EP_SIZE)
    ranks = [_rank_state(checkpoint, rank, table) for rank in range(EP_SIZE)]
    hidden = TINY_NEMOTRON_H_CONFIG["hidden_size"]
    generator = torch.Generator().manual_seed(11)
    for block in MOE_BLOCKS:
        placement = table.resolve(f"model.layers.{block}.mixer")
        for expert in range(E):
            token = torch.randn(1, hidden, generator=generator).to(torch.bfloat16)
            slot = int(placement.slot_ids(torch.tensor([expert]))[0])
            held = ranks[slot // PER_RANK]
            got = _expert(held[(block, _UP)][slot % PER_RANK], held[(block, _DOWN)][slot % PER_RANK], token)
            want = _expert(control[(block, _UP)][expert], control[(block, _DOWN)][expert], token)
            assert torch.equal(got, want), (block, expert, slot)


def test_a_table_that_lists_no_block_loads_the_contiguous_banks(checkpoint):
    """``unlisted_contiguous`` runs every block contiguous, so the banks are the ascending slices."""
    control = _banks(_load(checkpoint, single_process_ep_config(E)))
    table = ExpertPlacementTable({99: tuple(range(E))}, E, EP_SIZE, unlisted_contiguous=True)
    for rank in range(EP_SIZE):
        for key, bank in _rank_state(checkpoint, rank, table).items():
            assert torch.equal(bank, control[key][rank * PER_RANK : (rank + 1) * PER_RANK]), (rank, key)


def _fuse(tmp_path, fuser: ExpertFuser, tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The two gateless banks of block 1 the fuser builds from ``tensors``, whose disk keys spell ``backbone``."""
    save_file(tensors, tmp_path / "shard.safetensors")
    experts, mixer, layer, root = nn.Module(), nn.Module(), nn.Module(), nn.Module()
    experts.up_proj = nn.Parameter(torch.empty(PER_RANK, 6, 8))
    experts.down_proj = nn.Parameter(torch.empty(PER_RANK, 8, 6))
    mixer.experts = experts
    layer.mixer = mixer
    root.model = nn.Module()
    root.model.layers = nn.ModuleList([nn.Module(), layer])
    tasks = fuser.detect_tasks(
        dict.fromkeys(tensors, "shard.safetensors"),
        {key: key.replace("backbone.", "model.", 1) for key in tensors},
        {"model.layers.1.mixer.experts.up_proj", "model.layers.1.mixer.experts.down_proj"},
    )
    fuser.execute(tasks, root, str(tmp_path), torch.float32, "cpu")
    return {"up": experts.up_proj.data, "down": experts.down_proj.data}


def test_no_table_stacks_the_ascending_range_bit_for_bit(tmp_path):
    torch.manual_seed(0)
    up = {e: torch.randn(6, 8) for e in range(E)}
    down = {e: torch.randn(8, 6) for e in range(E)}
    tensors = {f"backbone.layers.1.mixer.experts.{e}.up_proj.weight": up[e] for e in up} | {
        f"backbone.layers.1.mixer.experts.{e}.down_proj.weight": down[e] for e in down
    }
    identity = ExpertPlacementTable({1: tuple(range(E))}, E, EP_SIZE)
    for rank in range(EP_SIZE):
        ids = range(rank * PER_RANK, (rank + 1) * PER_RANK)
        for label, table in (("none", None), ("identity row", identity)):
            fused = _fuse(tmp_path, ExpertFuser(ids.start, ids.stop, table), tensors)
            assert torch.equal(fused["up"], torch.stack([up[e] for e in ids])), (rank, label)
            assert torch.equal(fused["down"], torch.stack([down[e] for e in ids])), (rank, label)


def test_a_placed_row_missing_an_experts_tensors_is_refused_before_any_read(tmp_path):
    tensors = {
        f"backbone.layers.1.mixer.experts.{e}.{name}.weight": torch.zeros(6, 8)
        for e in range(E)
        if e != 3
        for name in ("up_proj", "down_proj")
    }
    table = ExpertPlacementTable({1: (3, 1, 2, 0, 4, 5, 6, 7)}, E, EP_SIZE)
    with pytest.raises(RuntimeError, match=r"absent"):
        _fuse(tmp_path, ExpertFuser(0, PER_RANK, table), tensors)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
