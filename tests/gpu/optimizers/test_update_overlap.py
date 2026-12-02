#!/usr/bin/env python
"""AdamWBF16 with overlap readers: bank updates on a side stream, each layer's forward waiting for its own banks. Each
update sleeps first, so a read that is not behind its event, or a gradient block the allocator reuses early, shows.
The state dict, read last, joins the side stream."""

from contextlib import nullcontext
from unittest import mock

import torch
import torch.nn as nn

from halo.optimizers.adamw_bf16 import AdamWBF16
from tests.common.harness import gpu_test_main, record_check

LAYERS, EXPERTS, WIDTH, STEPS = 4, 2, 192, 4
SLEEP_CYCLES = 30_000_000  # about 20 ms before each update, whatever the device


class Layer(nn.Module):
    """Reads its banks in its own forward, as an expert-parallel layer does."""

    def __init__(self):
        super().__init__()
        self.up = nn.Parameter(torch.randn(EXPERTS, WIDTH, WIDTH, device="cuda").bfloat16() / 8)
        self.down = nn.Parameter(torch.randn(EXPERTS, WIDTH, WIDTH, device="cuda").bfloat16() / 8)

    def forward(self, x):
        return x + torch.tanh(x @ self.up.sum(0)) @ self.down.sum(0)


def _train(*, overlap: bool, hooks: bool = True, record_streams: bool = True):
    """The losses, then the final parameters and moments, from one seed."""
    torch.manual_seed(0)
    dense = nn.Linear(WIDTH, WIDTH, bias=False, device="cuda", dtype=torch.bfloat16)
    layers = nn.ModuleList(Layer() for _ in range(LAYERS))
    model = nn.Sequential(dense, *layers)
    named = [(name, p) for name, p in model.named_parameters()]
    optimizer = AdamWBF16(named, lr=1e-2)
    if overlap:
        optimizer.overlap_updates([(layer, [layer.up, layer.down]) for layer in layers])
        if not hooks:
            optimizer._overlap.close()
    update = optimizer._update

    def slow_update(groups, scale, skip):
        torch.cuda._sleep(SLEEP_CYCLES)
        update(groups, scale, skip)

    optimizer._update = slow_update
    losses = []
    with nullcontext() if record_streams else mock.patch.object(torch.Tensor, "record_stream", lambda *_: None):
        for _ in range(STEPS):
            loss = model(torch.randn(16, WIDTH, device="cuda", dtype=torch.bfloat16)).float().pow(2).mean()
            loss.backward()
            optimizer.defer_grad_scale(1 / (1 + loss.detach()))
            optimizer.step()
            optimizer.zero_grad()
            # What the next forward allocates takes the gradient blocks just freed, unless the side stream holds them.
            churn = [torch.full((EXPERTS, WIDTH, WIDTH), float("nan"), device="cuda").bfloat16() for _ in range(8)]
            del churn
            losses.append(loss.detach())
    # The state dict joins the side stream: the parameters are read after it.
    state = [t.clone() for s in optimizer.state_dict()["state"].values() for t in s.values() if torch.is_tensor(t)]
    return [torch.stack(losses), *(p.detach().clone() for _, p in named), *state]


def _same(a, b) -> bool:
    return all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


def test_overlapped_steps_are_bitwise_the_serial_steps():
    assert _same(_train(overlap=True), _train(overlap=False))


def test_a_forward_without_its_wait_reads_stale_banks():
    assert not _same(_train(overlap=True, hooks=False), _train(overlap=False)), "the sleep exposes no race"


def test_a_gradient_block_reused_early_corrupts_the_update():
    assert not _same(_train(overlap=True, record_streams=False), _train(overlap=False)), "the churn exposes no reuse"


@gpu_test_main(exact_world_size=1, prefix="update_overlap", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "bitwise_the_serial_steps", test_overlapped_steps_are_bitwise_the_serial_steps)
    record_check(checks, "no_wait_reads_stale_banks", test_a_forward_without_its_wait_reads_stale_banks)
    record_check(checks, "early_reuse_corrupts_the_update", test_a_gradient_block_reused_early_corrupts_the_update)
    return {"checks": checks}


if __name__ == "__main__":
    run()
