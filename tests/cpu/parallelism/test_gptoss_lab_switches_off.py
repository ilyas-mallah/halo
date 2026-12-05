"""With none of the lab switches set, the lab branch takes the head's path: greedy placement, the config's expert layout,
the head's gate line, one AdamW tensor a launch on Hopper, no recompute, no slot table cache."""

import random
from types import SimpleNamespace

import pytest
import torch

from halo.distributed.expert_parallel import placement as placement_module
from halo.distributed.expert_parallel.layout_select import ENV_LAYOUT, requested_layout
from halo.distributed.expert_parallel.moe_layer import layer as layer_module
from halo.distributed.expert_parallel.placement import ENV_FIT, place_greedily, placement_fit
from halo.model_loading.liger.cross_entropy import ROWS_GATHER_ENV, rows_gather_mode
from halo.optimizers import adamw_bf16
from halo.env import env_flag

LAB_ENV = (
    ENV_FIT,
    ENV_LAYOUT,
    ROWS_GATHER_ENV,
    placement_module.ENV_GATE_CREDIT,
    placement_module.ENV_SLOT_CACHE,
    "HALO_EP_RECOMPUTE_EXPERT_ACT",
    adamw_bf16._HOPPER_MULTI_TENSOR_ENV,
    adamw_bf16._MULTI_TENSOR_ENV,
)


@pytest.fixture(autouse=True)
def _no_lab_env(monkeypatch):
    for name in LAB_ENV:
        monkeypatch.delenv(name, raising=False)


def test_every_lab_switch_reads_the_heads_value_when_unset():
    assert placement_fit() == "greedy"
    assert requested_layout() == "ep8"
    assert rows_gather_mode() == "auto"
    assert not env_flag("HALO_EP_RECOMPUTE_EXPERT_ACT", False)


def test_the_gate_line_is_the_heads_with_no_credit():
    total = 141 * 1024**3
    per_1k = placement_module._HEAD_GIB_PER_1K_TOKENS - placement_module._FUSED_HEAD_GIB_SAVED_PER_1K_TOKENS
    for tokens in (1024, 8192, 20480, 49152):
        expected = int((placement_module._HEAD_FIXED_GIB + per_1k * tokens / 1024) * 1024**3) + total * 16 // 100
        assert placement_module._head_reserved_bytes(tokens, total, True) == expected


def test_the_slot_table_is_copied_on_every_call_by_default():
    placement = placement_module.ExpertPlacement((0, 3, 5, 7, 1, 2, 4, 6), 2)
    placement.slot_ids(torch.tensor([[1, 2]]))
    assert placement._slots_on == {}


@pytest.mark.parametrize("major_minor", [(9, 0), (12, 0)], ids=["sm90", "sm120"])
def test_hopper_and_others_step_one_tensor_a_launch_by_default(monkeypatch, major_minor):
    adamw_bf16._tensors_per_launch.cache_clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: major_minor)
    assert adamw_bf16._tensors_per_launch(torch.device("cuda", 0)) == 1
    adamw_bf16._tensors_per_launch.cache_clear()


def test_blackwell_keeps_the_many_tensor_launch_by_default(monkeypatch):
    adamw_bf16._tensors_per_launch.cache_clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 3))
    assert adamw_bf16._tensors_per_launch(torch.device("cuda", 0)) == adamw_bf16._MAX_TENSORS_PER_LAUNCH
    adamw_bf16._tensors_per_launch.cache_clear()


def test_finalize_with_no_env_places_each_layer_alone_as_the_head_does(monkeypatch):
    class Layer:
        def __init__(self, loads):
            self._placement, self._placement_loads = None, torch.tensor(loads)
            self.ep_size, self.num_experts = 8, 32
            self.ep_config = SimpleNamespace(dispatch_ep_group=object(), dp_scope_group=object())
            self.rows = None

        def parameters(self):
            return iter([torch.zeros(1)])

        def apply_placement(self, placement, optimizer):
            self.rows = tuple(placement._row.tolist())

    monkeypatch.setattr(layer_module.dist, "all_reduce", lambda tensor, group=None: tensor)
    rng = random.Random(3)
    counts = [[float(rng.randint(1, 1000)) for _ in range(32)] for _ in range(6)]
    layers = [Layer(c) for c in counts]
    layer_module.finalize_expert_placement(layers, None)
    assert [layer.rows for layer in layers] == [place_greedily(c, 8) for c in counts]
