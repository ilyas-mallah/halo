#!/usr/bin/env python
"""W5 table keys: a row is found by the block index, so the prefix a checkpoint or a model spells never decides whether
a MoE block is placed. Every MoE block of a Nemotron-H style model finds its row, a block the table omits falls back
and says so, and a table that matches no block of the model is refused."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest
import torch

from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.expert_parallel.placement import ExpertPlacementTable, block_index
from tests.common.models import TINY_NEMOTRON_H_CONFIG
from tests.common.parallelism import single_process_ep_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

E = TINY_NEMOTRON_H_CONFIG["n_routed_experts"]
# The tiny model's MoE blocks: layers_block_type is mamba, moe, attention, moe, mamba, moe.
MOE_BLOCKS = [i for i, kind in enumerate(TINY_NEMOTRON_H_CONFIG["layers_block_type"]) if kind == "moe"]
FALLBACK_WARNING = "running the contiguous layout"
TABLE_FILE = Path(__file__).parents[3] / "competition" / "notes" / "W5" / "nemotron-lightning-ep8.json"
LIGHTNING_CONFIG = Path(__file__).parents[2] / "common" / "nemotron_h_lightning_config.json"


def _row(seed: int) -> tuple[int, ...]:
    """A permutation of the tiny model's experts that differs from every other seed's and from the identity."""
    return tuple(torch.randperm(E, generator=torch.Generator().manual_seed(seed)).tolist())


def _tiny_nemotron_h() -> torch.nn.Module:
    torch.manual_seed(0)
    return tiny_family_model(TINY_MOE_FAMILIES["nemotron_h"])


def _patched(table: ExpertPlacementTable) -> dict[str, torch.nn.Module]:
    """The EP layers of a tiny Nemotron-H model patched under ``table``, by the module path the patch gave them."""
    model = _tiny_nemotron_h()
    config = single_process_ep_config(E)
    config.expert_placement = table
    apply_ep_layers(model, config)
    return {name: module for name, module in model.named_modules() if hasattr(module, "_placement")}


@pytest.mark.parametrize(
    ("path", "index"),
    [
        ("model.layers.7.mixer", 7),
        ("backbone.layers.7.mixer", 7),
        ("model.layers.12.mixer.experts.gate_up_proj", 12),
        ("language_model.model.layers.3.mixer", 3),
        ("layers.0", 0),
        ("model.embed_tokens.weight", None),
        ("model.mylayers.7.mixer", None),
    ],
)
def test_the_block_index_ignores_the_prefix(path, index):
    assert block_index(path) == index


def test_every_moe_block_finds_its_row_and_none_falls_back(caplog):
    rows = {index: _row(index + 1) for index in MOE_BLOCKS}
    with caplog.at_level(logging.WARNING):
        layers = _patched(ExpertPlacementTable(rows, E, 1))

    assert len(layers) == len(MOE_BLOCKS), f"the patch wrapped {sorted(layers)}, expected one layer per MoE block"
    assert not [r for r in caplog.records if FALLBACK_WARNING in r.getMessage()], "a covered block fell back"
    for path, layer in layers.items():
        assert path.startswith("model.layers."), f"the live model names its blocks {path!r}"
        expected = rows[block_index(path)]
        assert layer._placement is not None, f"{path} did not find its row"
        assert layer._placement.local_rows(0) == expected, f"{path} holds a permutation that is not the table's"
        assert expected != tuple(range(E)), "the test row is the contiguous order, which proves nothing"


def test_a_block_the_table_omits_runs_contiguous_and_warns_once(caplog):
    omitted = MOE_BLOCKS[1]
    rows = {index: _row(index + 1) for index in MOE_BLOCKS if index != omitted}
    with caplog.at_level(logging.WARNING):
        layers = _patched(ExpertPlacementTable(rows, E, 1, unlisted_contiguous=True))

    warned = [r.getMessage() for r in caplog.records if FALLBACK_WARNING in r.getMessage()]
    assert len(warned) == 1 and f"model.layers.{omitted}.mixer" in warned[0], warned
    for path, layer in layers.items():
        if block_index(path) == omitted:
            assert layer._placement is None, f"{path} has no row and must stay contiguous"
        else:
            assert layer._placement.local_rows(0) == rows[block_index(path)]


def test_a_table_that_matches_no_block_is_refused():
    wrong = ExpertPlacementTable({100: _row(1), 101: _row(2)}, E, 1, unlisted_contiguous=True)
    with pytest.raises(ValueError, match="placed none of this model's 3 MoE blocks"):
        _patched(wrong)


def test_a_table_keyed_by_module_path_is_refused(tmp_path):
    path = tmp_path / "placement.json"
    layers = {"backbone.layers.1.mixer": list(_row(1))}
    path.write_text(
        json.dumps({"format": "halo-ep-expert-placement-v2", "num_experts": E, "ep_size": 1, "layers": layers})
    )
    with pytest.raises(ValueError, match="not a block index"):
        ExpertPlacementTable.from_file(str(path))
    path.write_text(
        json.dumps({"format": "halo-ep-expert-placement-v1", "num_experts": E, "ep_size": 1, "layers": layers})
    )
    with pytest.raises(ValueError, match="format is"):
        ExpertPlacementTable.from_file(str(path))


def test_a_path_with_no_block_index_is_refused():
    table = ExpertPlacementTable({0: _row(1)}, E, 1, unlisted_contiguous=True)
    with pytest.raises(ValueError, match="no 'layers.<index>' segment"):
        table.resolve("model.router")


def test_the_loader_and_the_layer_resolve_one_block_to_one_row():
    """The planner reads a tensor key and the layer a module path, and either spelling reaches the same row."""
    table = ExpertPlacementTable({7: _row(7)}, E, 1)
    spellings = ["model.layers.7.mixer", "backbone.layers.7.mixer", "model.layers.7.mixer.experts.gate_up_proj"]
    assert {table.resolve(spelling).local_rows(0) for spelling in spellings} == {_row(7)}


def test_the_checked_in_table_covers_every_moe_block_of_the_release():
    """The table the next run names holds one row for each MoE block of Nemotron 3.5 Lightning and nothing else."""
    kinds = json.loads(LIGHTNING_CONFIG.read_text())["layers_block_type"]
    release_blocks = [index for index, kind in enumerate(kinds) if kind == "moe"]
    table = ExpertPlacementTable.from_file(str(TABLE_FILE))
    stored = json.loads(TABLE_FILE.read_text())["layers"]
    table.check(128, 8)
    assert len(table) == len(release_blocks) == 23
    for index in release_blocks:
        placement = table.resolve(f"model.layers.{index}.mixer")
        assert placement is not None, f"MoE block {index} has no row in the checked in table"
        applied = tuple(expert for rank in range(8) for expert in placement.local_rows(16 * rank))
        assert applied == tuple(stored[str(index)]), f"block {index} applies a permutation that is not the file's"
    assert {int(key) for key in stored} == set(release_blocks)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
