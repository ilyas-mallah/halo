"""``HALO_MEMO_GRAD_SWEEP=1`` walks the model once for the deferred sweep's three parameter lists and reuses them. The
sweep's grads are bit equal with the memo off and on, the memo is dropped by everything that can change the lists (the FSDP2
wrap's cache clear, a new optimizer, a new trainer state as a resume has, a new EP config, a parameter that stops
training), and the default walks every step."""

import logging
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from halo.trainers.parallelism import grad_sync
from halo.trainers.parallelism.ep_layers import EPLayersMixin
from halo.trainers.parallelism.grad_sync import MEMO_GRAD_SWEEP_ENV, GradientSyncMixin
from tests.common.ep_stubs import StubEPLayerBase

E, H, M = 2, 4, 8
WORLD = 8


class _StubEPLayer(StubEPLayerBase):
    def __init__(self):
        super().__init__()
        self.ep_config = SimpleNamespace(
            fsdp_shard_ep1_experts=False,
            ep_group_size=2,
            experts_fsdp_managed=False,
            sweep_reduces_across_replicas=False,
        )
        self.gate = nn.Linear(H, E, bias=False)  # The base's default _ROUTER_ATTR.
        self.gate_proj = nn.Parameter(torch.randn(E, H, M))
        self.down_proj = nn.Parameter(torch.randn(E, M, H))


def _ep_config() -> SimpleNamespace:
    """One EP group: the experts take only the divide, with no collective."""
    return SimpleNamespace(
        runs_post_backward_sweep=True,
        sweep_reduces_across_replicas=False,
        stage_world_size=WORLD,
        expert_tp_size=1,
        is_deferred_dp=False,
        fp32_grad_reduce=False,
        expert_replica_group=None,
    )


class _Trainer(EPLayersMixin, GradientSyncMixin):
    def __init__(self):
        self.model = nn.Sequential(nn.Linear(H, H), _StubEPLayer(), nn.Linear(H, H))
        self.model[2].weight.requires_grad_(False)  # a frozen parameter joins no list
        self._param_id_caches = {}
        self._ep_config = _ep_config()
        self.optimizer = object()
        self.state = SimpleNamespace(global_step=0)
        self.walks = 0

    def _top_level_model(self) -> nn.Module:
        return self.model

    def _classify_deferred_params(self, ep_cfg):
        self.walks += 1
        return super()._classify_deferred_params(ep_cfg)

    def grads(self) -> list[list[float] | None]:
        return [None if p.grad is None else p.grad.tolist() for p in self.model.parameters()]

    def step(self, seed: int) -> None:
        """One optimizer step's sweep over fresh grads, then the step counter the once-per-step claim reads."""
        torch.manual_seed(seed)
        for param in self.model.parameters():
            param.grad = torch.randn_like(param) if param.requires_grad else None
        self._run_deferred_grad_sweep()
        self.state.global_step += 1


def _lists(trainer: _Trainer):
    return trainer._classify_deferred_params(trainer._ep_config)


@pytest.mark.parametrize("value", [None, "", "1"], ids=["unset", "blank", "one"])
def test_the_default_walks_the_model_once(monkeypatch, value):
    if value is None:
        monkeypatch.delenv(MEMO_GRAD_SWEEP_ENV, raising=False)
    else:
        monkeypatch.setenv(MEMO_GRAD_SWEEP_ENV, value)
    trainer = _Trainer()
    for seed in range(3):
        trainer.step(seed)
    assert trainer.walks == 1
    assert any(key.startswith("deferred") for key in trainer._param_id_caches)


@pytest.mark.parametrize("value", ["0", "off", "false"])
def test_a_false_spelling_walks_the_model_every_step(monkeypatch, value):
    monkeypatch.setenv(MEMO_GRAD_SWEEP_ENV, value)
    trainer = _Trainer()
    for seed in range(3):
        trainer.step(seed)
    assert trainer.walks == 3
    assert not any(key.startswith("deferred") for key in trainer._param_id_caches)


def test_the_memo_walks_once_and_every_grad_is_bit_equal_to_the_walk_each_step(monkeypatch):
    monkeypatch.setenv(MEMO_GRAD_SWEEP_ENV, "0")
    plain = _Trainer()
    torch.manual_seed(7)
    memo = _Trainer()
    memo.model.load_state_dict(plain.model.state_dict())
    monkeypatch.setenv(MEMO_GRAD_SWEEP_ENV, "1")
    for seed in range(4):
        monkeypatch.setenv(MEMO_GRAD_SWEEP_ENV, "0")
        plain.step(seed)
        monkeypatch.setenv(MEMO_GRAD_SWEEP_ENV, "1")
        memo.step(seed)
        assert memo.grads() == plain.grads(), f"step {seed}"
    assert plain.walks == 4 and memo.walks == 1


def test_the_memo_lists_equal_the_walk_in_content_and_order(monkeypatch):
    monkeypatch.setenv(MEMO_GRAD_SWEEP_ENV, "1")
    trainer = _Trainer()
    walked = _lists(trainer)
    memoized = grad_sync.memoized_deferred_classification(trainer, trainer._ep_config)
    assert [[id(p) for p in group] for group in memoized] == [[id(p) for p in group] for group in walked]
    experts, world, replica = memoized
    assert {id(p) for p in experts} == {id(trainer.model[1].gate_proj), id(trainer.model[1].down_proj)}
    assert id(trainer.model[2].weight) not in {id(p) for p in world}, "a frozen parameter must join no list"
    assert replica == []
    assert grad_sync.memoized_deferred_classification(trainer, trainer._ep_config) is memoized


def test_a_host_with_no_cache_store_walks_every_time():
    walks = []
    host = SimpleNamespace(_classify_deferred_params=lambda cfg: walks.append(cfg) or ([], [], []))
    for _ in range(2):
        assert grad_sync.memoized_deferred_classification(host, "cfg") == ([], [], [])
    assert walks == ["cfg", "cfg"]


def test_the_memo_lives_in_the_one_store_the_wrap_clears(monkeypatch):
    monkeypatch.setenv(MEMO_GRAD_SWEEP_ENV, "1")
    trainer = _Trainer()
    before = set(vars(trainer))
    trainer.step(0)
    assert set(vars(trainer)) - before <= {"_ep_layers_of", "_deferred_sweep_last_step"}  # the sweep's own marker
    assert any(key.startswith("deferred") for key in trainer._param_id_caches)


def _rewrap_parameters(model: nn.Module) -> list[nn.Parameter]:
    """Returns the displaced Parameters, which the caller must keep: CPython recycles freed addresses."""
    displaced = []
    for module in model.modules():
        for name, param in list(module.named_parameters(recurse=False)):
            displaced.append(param)
            setattr(module, name, nn.Parameter(param.detach().clone(), requires_grad=param.requires_grad))
    return displaced


def test_the_wraps_cache_clear_drops_the_memo_and_the_new_parameters_are_classified(monkeypatch):
    monkeypatch.setenv(MEMO_GRAD_SWEEP_ENV, "1")
    trainer = _Trainer()
    trainer.step(0)
    old_ids = {id(p) for group in _lists(trainer) for p in group}
    displaced = _rewrap_parameters(trainer.model)  # noqa: F841 — held so the ids cannot be recycled
    trainer._ep_layers_of = (None, None)
    trainer._param_id_caches.clear()  # what _configure_wrapped_model does after the wrap
    trainer.step(1)
    experts, world, _ = grad_sync.memoized_deferred_classification(trainer, trainer._ep_config)
    new_ids = {id(p) for p in [*experts, *world]}
    assert new_ids and not (new_ids & old_ids)
    assert new_ids == {id(p) for p in trainer.model.parameters() if p.requires_grad}


@pytest.mark.parametrize("change", ["optimizer", "state", "ep_config", "model"])
def test_a_new_optimizer_state_ep_config_or_model_rebuilds(monkeypatch, change):
    monkeypatch.setenv(MEMO_GRAD_SWEEP_ENV, "1")
    trainer = _Trainer()
    trainer.step(0)
    trainer.step(1)
    assert trainer.walks == 1
    if change == "optimizer":
        trainer.optimizer = object()
    elif change == "state":
        trainer.state = SimpleNamespace(global_step=trainer.state.global_step)  # a resume's fresh state
    elif change == "ep_config":
        trainer._ep_config = _ep_config()
    else:
        trainer.model = nn.Sequential(trainer.model[0], trainer.model[1], trainer.model[2])
        trainer._ep_layers_of = (None, None)
        trainer._param_id_caches.pop("sharded_experts", None)
        trainer._param_id_caches.pop("ep", None)
    trainer.step(2)
    assert trainer.walks == 2
    trainer.step(3)
    assert trainer.walks == 2


def test_a_memoized_parameter_that_stops_training_rebuilds_the_lists_with_a_warning(monkeypatch, caplog):
    monkeypatch.setenv(MEMO_GRAD_SWEEP_ENV, "1")
    trainer = _Trainer()
    trainer.step(0)
    first = trainer.model[0].weight
    first.requires_grad_(False)
    with caplog.at_level(logging.WARNING, logger=grad_sync.logger.name):
        trainer.step(1)
    assert trainer.walks == 2
    assert "no longer requires a gradient" in caplog.text
    world = grad_sync.memoized_deferred_classification(trainer, trainer._ep_config)[1]
    assert id(first) not in {id(p) for p in world}


def test_switching_on_is_loud_once(monkeypatch, caplog):
    monkeypatch.setenv(MEMO_GRAD_SWEEP_ENV, "1")
    trainer = _Trainer()
    with caplog.at_level(logging.WARNING, logger=grad_sync.logger.name):
        for seed in range(3):
            trainer.step(seed)
    lines = [record for record in caplog.records if MEMO_GRAD_SWEEP_ENV in record.getMessage()]
    assert len(lines) == 1 and "classifies the model's parameters once" in lines[0].getMessage()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
