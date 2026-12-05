#!/usr/bin/env python
"""The SFT trainer's warm up: the first steps run the FP8 linears in bf16, the step graph's capture waits those steps
out, and an evaluation never inherits the switch."""

import types

import pytest

from halo.kernels.lowp import fp8_linear
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.loop.evaluation import EvaluationMixin
from halo.trainers.sft import DistributedSFTTrainer


class _Trainer(DistributedSFTTrainer):
    """The SFT class with its construction skipped: only the step counter the warm up reads exists."""

    def __init__(self):
        self.state = types.SimpleNamespace(global_step=0)


@pytest.fixture
def trainer(monkeypatch):
    """The chain past the SFT class records the flag it was handed, and the flag is left off however the test ends."""
    seen = []

    def record(self, model, inputs, num_items_in_batch=None):
        seen.append(fp8_linear.fp8_warmup())
        return None

    monkeypatch.setattr(DistributedTrainerMixin, "training_step", record)
    yield _Trainer(), seen
    fp8_linear.set_fp8_warmup(False)


def test_the_first_step_runs_the_fp8_linears_in_bf16_and_the_second_arms_them(trainer):
    trainer, seen = trainer
    trainer.fp8_warmup_steps = 1
    trainer.training_step(None, {})
    assert seen == [True] and fp8_linear.fp8_warmup()
    trainer.state.global_step = 1
    trainer.training_step(None, {})
    assert seen == [True, False] and not fp8_linear.fp8_warmup()


def test_a_run_without_a_warm_up_arms_the_fp8_linears_at_step_one(trainer):
    """A run that installs no FP8 linears leaves the class default of zero, which never holds a step in bf16."""
    trainer, seen = trainer
    assert trainer.fp8_warmup_steps == 0
    for global_step in (0, 1, 2):
        trainer.state.global_step = global_step
        trainer.training_step(None, {})
    assert seen == [False, False, False]


def test_a_warm_up_of_two_holds_the_first_two_steps_and_disarms_before_the_capture_at_step_four(trainer):
    """The step graph captures after EAGER_STEPS eager steps plus the warm up's own, so a warm up of any size leaves the
    flag off when the capture runs."""
    trainer, seen = trainer
    trainer.fp8_warmup_steps = 2
    for global_step in range(4):
        trainer.state.global_step = global_step
        trainer.training_step(None, {})
    assert seen == [True, True, False, False]


class _Chain:
    """What the eval mixin's ``super().evaluate`` reaches: records the flag the evaluation was entered with."""

    def __init__(self):
        self.seen = []

    def evaluate(self, *args, **kwargs):
        self.seen.append(fp8_linear.fp8_warmup())
        return None


class _Evaluator(EvaluationMixin, _Chain):
    """The eval mixin over that chain, with a list ``eval_dataset`` so the mixin takes its own path."""

    def __init__(self):
        super().__init__()
        self.eval_dataset = []

    def _needs_custom_accelerator(self):
        return False


def test_an_evaluation_never_inherits_the_last_training_steps_warm_up():
    """A warm up flag left by the last training step must not decide an evaluation's precision: bf16 there is a loss no
    later evaluation matches."""
    evaluator = _Evaluator()
    fp8_linear.set_fp8_warmup(True)
    try:
        evaluator.evaluate()
        assert evaluator.seen == [False], "the evaluation ran armed"
        assert not fp8_linear.fp8_warmup()
    finally:
        fp8_linear.set_fp8_warmup(False)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
