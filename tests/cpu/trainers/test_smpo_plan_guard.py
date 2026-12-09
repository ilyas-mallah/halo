#!/usr/bin/env python
"""The checkpointing plan's token-bound guard on real gloo ranks: when one rank's micro-batch is past the bound, no rank
raises or hangs, every rank checkpoints every layer for that micro-batch and has the plan's layers again at the next one,
and each rank's loss and gradients equal the run without a plan."""

import logging

import pytest
import torch
import torch.distributed as dist

from halo.callbacks import gradient_checkpointing_plan as plan_callback
from halo.callbacks.gradient_checkpointing_plan import install_token_bound_guard
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.gradient_checkpointing_plan import apply_checkpointing_policy, plan_layers
from tests.common.gloo import run_gloo_ranks
from tests.cpu.trainers.test_smpo_checkpointing_plan import _flat_inputs, _flat_trainer, _model

WORLD = 8
LONG_RANK = 3
TOLERANCE = 1e-5
PAIRS, LONG_PAIRS = 2, 7


def _micro_batch(model, rank: int, micro_batch: int, *, long: bool):
    """A rank's own flat batch: the long rank's has more pairs than any other rank's."""
    pairs = LONG_PAIRS if long and rank == LONG_RANK else PAIRS
    return _flat_inputs(model.config.vocab_size, 10 * micro_batch + rank, pairs)


def _loss_and_grads(trainer, model, inputs):
    model.zero_grad(set_to_none=True)
    out = trainer._forward_padding_free(model, *inputs)
    loss = out["chosen_sft_loss"] + torch.cat([out["chosen_logps"], out["rejected_logps"]]).mean()
    kept = tuple(not layer.gradient_checkpointing for layer in plan_layers(model))
    loss.backward()
    return loss.detach(), {name: param.grad.clone() for name, param in model.named_parameters()}, kept


class _Lines(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def _guard_worker(rank: int) -> None:
    apply_nemotron_h_patches()
    model = _model()
    trainer = _flat_trainer(model)
    layers = plan_layers(model)
    kept = frozenset(range(0, len(layers), 2))
    # micro-batch 0: one rank past the bound; micro-batch 1: every rank within it.
    plain = [_loss_and_grads(trainer, model, _micro_batch(model, rank, step, long=step == 0)) for step in range(2)]
    assert not any(plain[0][2]) and not any(plain[1][2]), "the baseline is fully checkpointed"
    bound = max(int(_micro_batch(model, other, 0, long=False)[1].sum()) for other in range(WORLD))
    assert int(_micro_batch(model, LONG_RANK, 0, long=True)[1].sum()) > bound

    apply_checkpointing_policy(model, kept)
    handle = install_token_bound_guard(model, bound, kept)
    lines = _Lines()
    plan_callback.logger.addHandler(lines)
    try:
        guarded = [
            _loss_and_grads(trainer, model, _micro_batch(model, rank, step, long=step == 0)) for step in range(2)
        ]
    finally:
        plan_callback.logger.removeHandler(lines)
        handle.remove()

    policies = [None] * WORLD
    dist.all_gather_object(policies, [guarded[0][2], guarded[1][2]])
    # Every rank, the long one and the rest, ran micro-batch 0 with every layer checkpointed and 1 with the plan's.
    assert all(
        policy == [(False,) * len(layers), tuple(i in kept for i in range(len(layers)))] for policy in policies
    ), policies
    for (loss, grads, _), (ref_loss, ref_grads, _) in zip(guarded, plain, strict=True):
        torch.testing.assert_close(loss, ref_loss, atol=TOLERANCE, rtol=TOLERANCE)
        for name, grad in grads.items():
            torch.testing.assert_close(grad, ref_grads[name], atol=TOLERANCE, rtol=TOLERANCE, msg=name)
    # One line for the event, on rank 0 only, naming the world's largest micro-batch.
    biggest = int(_micro_batch(model, LONG_RANK, 0, long=True)[1].sum())
    assert len(lines.messages) == (1 if rank == 0 else 0), lines.messages
    if rank == 0:
        assert f"fed the decoder {biggest} tokens, past the {bound}" in lines.messages[0]


def test_one_rank_past_the_bound_leaves_every_rank_on_the_same_policy_and_the_numbers_equal_to_full_checkpointing():
    run_gloo_ranks(_guard_worker, WORLD)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
