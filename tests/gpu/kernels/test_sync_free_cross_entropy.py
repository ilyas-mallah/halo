#!/usr/bin/env python
"""The sync-free cross-entropy sum matches Liger's ``reduction="sum"`` bit for bit, issues no host sync, and replays
from a CUDA graph over new logits and targets exactly as it runs eager.

Shapes are Qwen3's head at 1024 tokens; the targets ignore a prompt span as completion-only SFT does."""

import torch
from liger_kernel.transformers import LigerCrossEntropyLoss

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.liger.sync_free_cross_entropy import sync_free_cross_entropy_sum
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

SEED = 42
ROWS, VOCAB = 1024, 151_936
PROMPT_ROWS = 300


def _batch(device, seed):
    generator = torch.Generator(device=device).manual_seed(seed)
    logits = torch.randn(ROWS, VOCAB, device=device, generator=generator) * 3
    target = torch.randint(0, VOCAB, (ROWS,), device=device, generator=generator)
    target[:PROMPT_ROWS] = LABEL_IGNORE_INDEX
    return logits, target, (target != LABEL_IGNORE_INDEX).sum().float()


def _loss_and_grad(cross_entropy, logits, target, num_items):
    """Over a copy, as both kernels write the gradient over their input; divided as transformers divides the sum."""
    leaf = logits.clone().requires_grad_(True)
    loss = cross_entropy(leaf, target) / num_items
    loss.backward()
    return loss.detach(), leaf.grad


def _check_matches_liger(device) -> None:
    liger = LigerCrossEntropyLoss(ignore_index=LABEL_IGNORE_INDEX, reduction="sum")
    logits, target, num_items = _batch(device, SEED)
    expected_loss, expected_grad = _loss_and_grad(liger, logits, target, num_items)
    loss, grad = _loss_and_grad(sync_free_cross_entropy_sum, logits, target, num_items)
    log(f"  loss {loss.item():.6f} against Liger's {expected_loss.item():.6f}")
    assert torch.equal(loss, expected_loss), "the loss differs from Liger's"
    assert torch.equal(grad, expected_grad), "the gradient differs from Liger's"
    unit_loss, unit_grad = _loss_and_grad(
        sync_free_cross_entropy_sum, logits, target, torch.tensor(1.0, device=device)
    )
    liger_unit_loss, liger_unit_grad = _loss_and_grad(liger, logits, target, torch.tensor(1.0, device=device))
    assert torch.equal(unit_loss, liger_unit_loss) and torch.equal(unit_grad, liger_unit_grad), (
        "an upstream gradient of one, where Liger skips the scaling, changes a bit"
    )


def _check_no_host_sync(device) -> None:
    logits, target, num_items = _batch(device, SEED + 1)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        _loss_and_grad(sync_free_cross_entropy_sum, logits, target, num_items)
    finally:
        torch.cuda.set_sync_debug_mode("default")


def _check_replays_like_eager(device) -> None:
    logits, target, num_items = _batch(device, SEED + 2)
    static_logits, static_target, static_items = logits.clone(), target.clone(), num_items.clone()
    leaf = static_logits.requires_grad_(True)
    # The eager call first, so the capture finds its kernels compiled.
    sync_free_cross_entropy_sum(leaf.detach().clone().requires_grad_(True), static_target).backward()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_loss = sync_free_cross_entropy_sum(leaf, static_target) / static_items
        static_loss.backward()
    for seed in (SEED + 3, SEED + 4):
        new_logits, new_target, new_items = _batch(device, seed)
        expected_loss, expected_grad = _loss_and_grad(sync_free_cross_entropy_sum, new_logits, new_target, new_items)
        with torch.no_grad():
            leaf.copy_(new_logits)
        static_target.copy_(new_target)
        static_items.copy_(new_items)
        graph.replay()
        assert torch.equal(static_loss, expected_loss), f"seed {seed}: the replayed loss differs from eager"
        assert torch.equal(leaf.grad, expected_grad), f"seed {seed}: the replayed gradient differs from eager"


@gpu_test_main(min_world_size=1, prefix="test_sync_free_cross_entropy")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    torch.cuda.set_device(ctx.device)
    log("\n--- against Liger's reduction='sum' ---")
    record_check(checks, "matches_liger_bitwise", lambda: _check_matches_liger(ctx.device))
    log("\n--- under sync debug mode 'error' ---")
    record_check(checks, "no_host_sync", lambda: _check_no_host_sync(ctx.device))
    log("\n--- captured and replayed over new batches ---")
    record_check(checks, "replays_like_eager", lambda: _check_replays_like_eager(ctx.device))
    return {"checks": checks}


if __name__ == "__main__":
    run()
