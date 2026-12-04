"""The clip a one-rank run installs: no collective and no grad sweep, and the coefficient handed to the optimizer when
it is going to step exactly the clipped parameters, in place otherwise. The mode ladder reaches it only where nothing
else installed a clip."""

from types import MethodType, SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from accelerate import Accelerator

from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.parallelism import mode_setup
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin, clip_coefficient

MAX_NORM = 0.5


class _SingleRankTrainer(GradientClippingMixin):
    """One rank, no mesh, no FSDP wrap, no EP group: the state ``_compute_global_grad_norm`` reads on that path."""

    def __init__(self, optimizer, accelerator=None):
        self.optimizer = optimizer
        self.accelerator = accelerator or SimpleNamespace(clip_grad_norm_=None, unscale_gradients=lambda: None)
        self._device_mesh = None
        self._fsdp_wrapped = False
        self._ep_config = None
        self._pp_chain_group = None
        self._install_single_rank_clip()

    @staticmethod
    def _get_sharded_expert_param_ids() -> set[int]:
        return set()

    @staticmethod
    def _tp_sharded_plain_param_ids() -> set[int]:
        return set()


def _params(count: int = 3, seed: int = 0, dtype: torch.dtype = torch.float32) -> list[nn.Parameter]:
    generator = torch.Generator().manual_seed(seed)
    params = [nn.Parameter(torch.randn(8, 4, generator=generator).to(dtype)) for _ in range(count)]
    for param in params:
        param.grad = (torch.randn(param.shape, generator=generator) * 3).to(dtype)  # Well past MAX_NORM.
    return params


def _named(params: list[nn.Parameter]) -> list[tuple[str, nn.Parameter]]:
    return [(f"p{index}", param) for index, param in enumerate(params)]


def _reference_norm(params: list[nn.Parameter]) -> torch.Tensor:
    return torch.linalg.vector_norm(
        torch.stack([torch.linalg.vector_norm(param.grad, dtype=torch.float32) for param in params])
    )


def test_the_coefficient_goes_to_an_optimizer_stepping_exactly_the_clipped_params():
    params = _params()
    grads_before = [param.grad.clone() for param in params]
    optimizer = AdamWBF16(_named(params), lr=1e-2)

    norm = _SingleRankTrainer(optimizer).accelerator.clip_grad_norm_(params, MAX_NORM)

    assert torch.equal(norm, _reference_norm(params))
    # A scale applied twice, or left pending on a step that never reads it, trains wrong with no other symptom.
    assert torch.equal(optimizer._grad_scale, clip_coefficient(MAX_NORM, norm).reshape(()))
    for param, before in zip(params, grads_before, strict=True):
        assert torch.equal(param.grad, before), "the deferred path must not also scale the gradients"


def test_the_coefficient_is_deferred_through_accelerates_optimizer_wrapper():
    """``accelerate`` holds the optimizer in an ``AcceleratedOptimizer``, whose ``param_groups`` are the wrapped
    ones."""
    params = _params()
    optimizer = AdamWBF16(_named(params), lr=1e-2)
    trainer = _SingleRankTrainer(SimpleNamespace(optimizer=optimizer, param_groups=optimizer.param_groups))

    norm = trainer.accelerator.clip_grad_norm_(params, MAX_NORM)

    assert torch.equal(optimizer._grad_scale, clip_coefficient(MAX_NORM, norm).reshape(()))


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16), ids=("fp32", "bf16"))
def test_a_deferred_step_matches_clipping_the_gradients_first(dtype):
    """bf16 rounds the in-place multiply, so the deferred scale has to round the same way."""
    params = _params(dtype=dtype)
    reference = _params(dtype=dtype)
    coefficient = clip_coefficient(MAX_NORM, _reference_norm(reference))
    for param in reference:
        param.grad.mul_(coefficient)
    deferred = AdamWBF16(_named(params), lr=1e-2)
    clipped = AdamWBF16(_named(reference), lr=1e-2)

    _SingleRankTrainer(deferred).accelerator.clip_grad_norm_(params, MAX_NORM)
    deferred.step()
    clipped.step()

    for param, want in zip(deferred.param_groups[0]["params"], clipped.param_groups[0]["params"], strict=True):
        assert torch.equal(param.detach(), want.detach())
        assert torch.equal(deferred.state[param]["exp_avg"], clipped.state[want]["exp_avg"])


def _expected_clip(params: list[nn.Parameter]) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """The norm and the scaled gradients the per-tensor path would leave, taken before the clip mutates them."""
    norm = _reference_norm(params)
    coefficient = clip_coefficient(MAX_NORM, norm)
    return norm, [param.grad * coefficient for param in params]


def test_an_optimizer_stepping_another_set_scales_the_gradients_in_place():
    """Deferring to an optimizer over a subset would leave the rest unclipped, so the clip scales them itself."""
    params = _params()
    optimizer = AdamWBF16(_named(params[:2]), lr=1e-2)
    trainer = _SingleRankTrainer(optimizer)
    want_norm, want_grads = _expected_clip(params)

    norm = trainer.accelerator.clip_grad_norm_(params, MAX_NORM)

    assert optimizer._grad_scale is None
    assert torch.equal(norm, want_norm)
    for param, want in zip(params, want_grads, strict=True):
        assert torch.equal(param.grad, want)


def test_a_plain_optimizer_takes_the_in_place_scale():
    params = _params()
    trainer = _SingleRankTrainer(torch.optim.SGD(_named(params), lr=1e-2))
    want_norm, want_grads = _expected_clip(params)

    norm = trainer.accelerator.clip_grad_norm_(params, MAX_NORM)

    assert torch.equal(norm, want_norm)
    for param, want in zip(params, want_grads, strict=True):
        assert torch.equal(param.grad, want)


def test_a_single_rank_clip_issues_no_collective(monkeypatch):
    params = _params()
    trainer = _SingleRankTrainer(AdamWBF16(_named(params), lr=1e-2))

    def refuse(*args, **kwargs):
        raise AssertionError("a one-rank clip must not reduce across ranks")

    monkeypatch.setattr(dist, "all_reduce", refuse)
    monkeypatch.setattr(dist, "get_world_size", refuse)

    trainer.accelerator.clip_grad_norm_(params, MAX_NORM)


def _fp16_accelerator(optimizer, scale: float) -> SimpleNamespace:
    """The state accelerate's own ``unscale_gradients`` reads under fp16: a GradScaler that has scaled a loss."""
    scaler = torch.amp.GradScaler("cpu", init_scale=scale)
    scaler.scale(torch.ones(()))
    accelerator = SimpleNamespace(
        clip_grad_norm_=None, native_amp=True, mixed_precision="fp16", scaler=scaler, _optimizers=[optimizer]
    )
    accelerator.unscale_gradients = MethodType(Accelerator.unscale_gradients, accelerator)
    return accelerator


def test_the_gradscaler_scale_is_removed_before_the_norm_is_taken():
    """The accelerate method this clip replaces unscales first; on the scaled gradients the norm and the coefficient
    come out 1024 times off and the scaler then unscales gradients already clipped by that much."""
    scale = 1024.0
    params = _params()
    true_norm = _reference_norm(params)
    true_grads = [param.grad.clone() for param in params]
    for param in params:
        param.grad.mul_(scale)
    optimizer = AdamWBF16(_named(params), lr=1e-2)
    trainer = _SingleRankTrainer(optimizer, _fp16_accelerator(optimizer, scale))

    norm = trainer.accelerator.clip_grad_norm_(params, MAX_NORM)

    assert torch.equal(norm, true_norm)
    assert torch.equal(optimizer._grad_scale, clip_coefficient(MAX_NORM, true_norm).reshape(()))
    for param, want in zip(params, true_grads, strict=True):
        assert torch.equal(param.grad, want)


def test_an_unset_threshold_returns_the_norm_and_leaves_the_gradients():
    params = _params()
    grads_before = [param.grad.clone() for param in params]
    optimizer = AdamWBF16(_named(params), lr=1e-2)
    trainer = _SingleRankTrainer(optimizer)

    norm = trainer.accelerator.clip_grad_norm_(params, 0.0)

    assert torch.equal(norm, _reference_norm(params))
    assert optimizer._grad_scale is None
    for param, before in zip(params, grads_before, strict=True):
        assert torch.equal(param.grad, before)


def test_no_trainable_parameters_answers_with_a_device_resident_zero():
    trainer = _SingleRankTrainer(AdamWBF16(_named(_params()), lr=1e-2))

    norm = trainer.accelerator.clip_grad_norm_([], MAX_NORM)

    assert norm.shape == () and norm.item() == 0.0


def test_any_norm_but_l2_is_refused():
    trainer = _SingleRankTrainer(AdamWBF16(_named(_params()), lr=1e-2))

    with pytest.raises(ValueError, match="Single-rank"):
        trainer.accelerator.clip_grad_norm_(_params(), MAX_NORM, norm_type=3)


class _Ladder(mode_setup.ModeSetupMixin):
    """``_wrap_for_parallel_mode`` over a bare model, recording which clip branch ran."""

    _accelerate_manages_wrap = False
    _accelerate_manages_fsdp = False

    def __init__(self, stage_world_size: int):
        self.model = nn.Linear(4, 4)
        self.parallelism_config = SimpleNamespace(
            is_pp_mode=False,
            has_ep_group=False,
            is_tp_mode=False,
            is_cp_mode=False,
            needs_ep_layers=False,
            stage_world_size=stage_world_size,
            dp_replicate_size=1,
        )
        self._ep_config = None
        self.args = SimpleNamespace(bf16=False, fp16=False)
        self._param_id_caches = {}
        self.ran: list[str] = []

    def _top_level_model(self):
        return self.model

    def _ep_layers(self):
        return []

    def _fsdp_excluded_params(self):
        return set()

    def _apply_dp_fsdp2(self, *args, **kwargs):
        self.ran.append("dp")

    def _install_single_rank_clip(self) -> None:
        self.ran.append("single_rank")

    def _install_qlora_grad_sync(self, path: str) -> None:
        self.ran.append("qlora")


def test_a_one_rank_run_installs_its_own_clip_and_a_multi_rank_one_leaves_the_clip_it_reaches():
    """Without this branch a one-rank run keeps accelerate's per-tensor norm and a full pass over the gradients."""
    single = _Ladder(stage_world_size=1)
    single._wrap_for_parallel_mode()

    dp = _Ladder(stage_world_size=2)
    dp._wrap_for_parallel_mode()

    assert single.ran == ["single_rank"]
    assert dp.ran == ["dp"]


def test_a_multi_rank_run_without_a_stage_installs_no_clip_here(monkeypatch):
    """A world that accelerate or the launcher manages keeps their clip, which is collective-free only on one rank."""
    monkeypatch.setattr(mode_setup, "is_multi_rank_run", lambda: True)
    ladder = _Ladder(stage_world_size=1)

    ladder._wrap_for_parallel_mode()

    assert ladder.ran == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
