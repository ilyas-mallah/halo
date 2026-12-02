"""AdamWBF16 steps the parameters of its overlap readers through one launch per reader, in forward order, after the
rest of the step, and the result is the serial step's. The stream is stubbed: the stream half is tests/gpu."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from halo.optimizers import adamw_bf16
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.loop.step_guard import NonFiniteStepGuardMixin
from halo.trainers.parallelism.ep_layers import EPLayersMixin

LAYERS = 3


class _Immediate:
    """``UpdateOverlap`` without a stream: each update runs at launch, and the launches are kept."""

    def __init__(self, readers, device):
        self.reader_of = {id(p): i for i, (_, params) in enumerate(readers) for p in params}
        self.launches, self.joins = [], 0

    def launch(self, updates, held):
        self.launches.append(([reader for reader, _ in updates], list(held)))
        for _, update in updates:
            update()

    def join(self):
        self.joins += 1

    def close(self):
        pass


@pytest.fixture(autouse=True)
def immediate_overlap(monkeypatch):
    monkeypatch.setattr(adamw_bf16, "UpdateOverlap", _Immediate)


def _params(seed: int = 0):
    generator = torch.Generator().manual_seed(seed)
    make = lambda *shape: nn.Parameter(torch.randn(*shape, generator=generator).bfloat16())  # noqa: E731
    dense = [make(8, 4), make(5)]
    banks = [(make(2, 6, 4), make(2, 4, 6)) for _ in range(LAYERS)]
    return dense, banks


def _optimizer(dense, banks, *, overlap: bool, bank_order=None):
    named = [(f"dense{i}", p) for i, p in enumerate(dense)]
    for layer in bank_order or range(LAYERS):
        named += [(f"layer{layer}.up", banks[layer][0]), (f"layer{layer}.down", banks[layer][1])]
    optimizer = AdamWBF16(named, lr=1e-2)
    if overlap:
        optimizer.overlap_updates([(nn.Module(), list(layer_banks)) for layer_banks in banks])
    return optimizer


def _give_grads(params, step: int):
    generator = torch.Generator().manual_seed(100 + step)
    for p in params:
        p.grad = torch.randn(p.shape, generator=generator).bfloat16()


def _run(overlap: bool, steps: int = 4, **kwargs):
    dense, banks = _params()
    optimizer = _optimizer(dense, banks, overlap=overlap, **kwargs)
    params = [*dense, *(p for pair in banks for p in pair)]
    for step in range(steps):
        _give_grads(params, step)
        optimizer.defer_grad_scale(torch.tensor(0.37 + step / 10))
        optimizer.step()
    return optimizer, params


def test_overlapped_steps_are_bitwise_the_serial_steps():
    serial, serial_params = _run(overlap=False)
    overlapped, overlapped_params = _run(overlap=True)
    for a, b in zip(serial_params, overlapped_params, strict=True):
        assert torch.equal(a, b)
        for key in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(serial.state[a][key], overlapped.state[b][key])
        assert serial.state[a]["step"] == overlapped.state[b]["step"] == 4


def test_banks_launch_by_reader_in_forward_order_after_the_dense_update():
    dense, banks = _params()
    optimizer = _optimizer(dense, banks, overlap=True, bank_order=reversed(range(LAYERS)))
    _give_grads([*dense, *(p for pair in banks for p in pair)], 0)
    optimizer.defer_grad_scale(torch.tensor(0.5))
    seen, launch = [], optimizer._overlap.launch

    def launch_after_noting_state(updates, held):
        seen.append((optimizer.state[dense[0]]["step"], bool(optimizer.state[banks[0][0]])))
        launch(updates, held)

    optimizer._overlap.launch = launch_after_noting_state
    optimizer.step()
    readers, held = optimizer._overlap.launches[0]
    assert seen == [(1, False)], "the dense update is done and no bank has a state yet"
    assert readers == list(range(LAYERS))
    assert len(held) == 1 + 2 * LAYERS, "the clip scale and every bank gradient"


def test_a_bank_without_a_gradient_still_counts_its_step():
    dense, banks = _params()
    optimizer = _optimizer(dense, banks, overlap=True)
    _give_grads([*dense, *banks[1], *banks[2]], 0)
    optimizer.step()
    assert optimizer.state[banks[0][0]]["step"] == 1
    assert not optimizer.state[banks[0][0]]["exp_avg"].any()


def test_state_dict_load_and_in_place_zeroing_join_the_side_stream():
    dense, banks = _params()
    optimizer = _optimizer(dense, banks, overlap=True)
    optimizer.zero_grad()
    assert optimizer._overlap.joins == 0
    optimizer.zero_grad(set_to_none=False)
    state = optimizer.state_dict()
    optimizer.load_state_dict(state)
    assert optimizer._overlap.joins == 3
    optimizer.join_updates()
    assert optimizer._overlap.joins == 4


def test_the_step_guard_joins_through_accelerates_wrapper_and_tolerates_other_optimizers():
    optimizer = _optimizer(*_params(), overlap=True)
    join = NonFiniteStepGuardMixin._join_optimizer_updates
    join(SimpleNamespace(optimizer=optimizer))
    join(SimpleNamespace(optimizer=SimpleNamespace(optimizer=optimizer)))
    join(SimpleNamespace(optimizer=torch.optim.SGD([nn.Parameter(torch.zeros(1))])))
    assert optimizer._overlap.joins == 2


class _CudaParameter(nn.Parameter):
    is_cuda = True


def _trainer(*, fsdp_managed=False, **overrides):
    layers = [
        SimpleNamespace(
            ep_config=SimpleNamespace(experts_fsdp_managed=fsdp_managed),
            expert_named_params=lambda: [("up", _CudaParameter(torch.zeros(1))), ("gone", None)],
        )
        for _ in range(2)
    ]
    readers = []
    attributes = {
        "optimizer": SimpleNamespace(overlap_updates=readers.extend),
        "SYNCS_TO_EXTERNAL_GENERATOR": False,
        "_pp_runner": None,
        "_ep_layers": lambda: layers,
    }
    return SimpleNamespace(**{**attributes, **overrides}), readers


@pytest.mark.parametrize(
    "change",
    [{}, {"SYNCS_TO_EXTERNAL_GENERATOR": True}, {"_pp_runner": object()}, {"fsdp_managed": True}, {"optimizer": None}],
)
def test_only_a_trainer_whose_readers_are_all_behind_hooks_overlaps(change, monkeypatch):
    monkeypatch.setenv("HALO_EXPERT_UPDATE_OVERLAP", "1")
    host, readers = _trainer(**change)
    EPLayersMixin._overlap_expert_updates(host)
    assert len(readers) == (2 if not change else 0), "a reader per layer, its banks only"


def test_the_environment_switch_is_off_unless_set(monkeypatch):
    monkeypatch.delenv("HALO_EXPERT_UPDATE_OVERLAP", raising=False)
    host, readers = _trainer()
    EPLayersMixin._overlap_expert_updates(host)
    assert readers == []


def test_no_readers_is_the_plain_step():
    dense, banks = _params()
    optimizer = _optimizer(dense, banks, overlap=False)
    optimizer.join_updates()
    assert optimizer._overlap is None
    assert optimizer._split_by_reader()[1] == {}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
