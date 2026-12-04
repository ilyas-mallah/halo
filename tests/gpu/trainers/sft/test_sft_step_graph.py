#!/usr/bin/env python
"""SFT on a tiny Qwen3 with its step replayed as a CUDA graph trains as the eager step does.

One-document rows of one length at batch 1, Liger at load and flash attention, as the reference SFT row runs. Two eager
runs give the run-to-run spread of the eager step; the graphed run's per-step losses, gradient norms and final weights
must sit inside that spread (equal, where the eager step repeats bit for bit), and its first eager steps must match.
The logged loss is rounded to four places, so the weights carry the exact comparison."""

import random

import torch
from datasets import Dataset
from transformers import AutoTokenizer
from trl import SFTConfig

from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.parallel.loader import load_distributed_model
from halo.trainers.loop.step_graph import EAGER_STEPS
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import QWEN3_0_6B
from tests.common.rank_log import log
from tests.common.sft_collator import build_sft_collator
from tests.common.tiny_models import TINY_DENSE_FAMILY, shared_tiny_family_checkpoint

SEED = 42
STEPS = 8
ROW_TOKENS = 96
LEARNING_RATE = 1e-3
# Token ids inside the tiny vocabulary, clear of the special ids.
TOKEN_RANGE = (10, 900)


class _EagerSFTTrainer(DistributedSFTTrainer):
    SUPPORTS_STEP_GRAPH = False


def _rows(count: int) -> Dataset:
    rng = random.Random(SEED)
    return Dataset.from_list(
        [{"input_ids": [rng.randrange(*TOKEN_RANGE) for _ in range(ROW_TOKENS)]} for _ in range(count)]
    )


def _train(ctx, checkpoint, tokenizer, trainer_cls, name):
    """Per-step losses and gradient norms, the final weights, and the trainer."""
    torch.manual_seed(SEED)
    pc = ParallelismConfig()
    model, _ = load_distributed_model(
        model_name_or_path=checkpoint,
        parallelism_config=pc,
        dtype=torch.bfloat16,
        use_liger_kernel=True,
        trust_remote_code=False,
    )
    config = SFTConfig(
        output_dir=f"{ctx.output_dir}/{name}",
        max_steps=STEPS,
        per_device_train_batch_size=1,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="constant",
        max_length=ROW_TOKENS,
        bf16=True,
        max_grad_norm=1.0,
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        seed=SEED,
        data_seed=SEED,
        dataset_kwargs={"skip_prepare_dataset": True},
        remove_unused_columns=False,
    )
    trainer = trainer_cls(
        model=model,
        args=config,
        train_dataset=_rows(STEPS),
        processing_class=tokenizer,
        data_collator=build_sft_collator(tokenizer, config, model.config, pc),
        parallelism_config=pc,
    )
    trainer.train()
    history = [entry for entry in trainer.state.log_history if "loss" in entry]
    weights = {name: p.detach().float().clone() for name, p in trainer.model.named_parameters()}
    losses, norms = [e["loss"] for e in history], [float(e["grad_norm"]) for e in history]
    log(f"  {name}: losses {[f'{x:.6f}' for x in losses]}")
    return losses, norms, weights, trainer


def _largest_gap(left: list[float], right: list[float]) -> float:
    return max(abs(a - b) for a, b in zip(left, right, strict=True))


def _weights_gap(left: dict, right: dict) -> float:
    return max((left[name] - right[name]).abs().max().item() for name in left)


@gpu_test_main(min_world_size=1, prefix="test_sft_step_graph")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    torch.cuda.set_device(ctx.device)
    tokenizer = AutoTokenizer.from_pretrained(QWEN3_0_6B)
    checkpoint = shared_tiny_family_checkpoint(ctx, TINY_DENSE_FAMILY, "tiny_step_graph", tokenizer, SEED)

    eager_losses, eager_norms, eager_weights, _ = _train(ctx, checkpoint, tokenizer, _EagerSFTTrainer, "eager")
    again_losses, again_norms, again_weights, _ = _train(ctx, checkpoint, tokenizer, _EagerSFTTrainer, "eager_again")
    graph_losses, graph_norms, graph_weights, graphed = _train(
        ctx, checkpoint, tokenizer, DistributedSFTTrainer, "graph"
    )
    spread = (
        _largest_gap(eager_losses, again_losses),
        _largest_gap(eager_norms, again_norms),
        _weights_gap(eager_weights, again_weights),
    )
    gap = (
        _largest_gap(eager_losses, graph_losses),
        _largest_gap(eager_norms, graph_norms),
        _weights_gap(eager_weights, graph_weights),
    )
    log(f"  eager against eager: loss {spread[0]:.3e} norm {spread[1]:.3e} weights {spread[2]:.3e}")
    log(f"  eager against graph: loss {gap[0]:.3e} norm {gap[1]:.3e} weights {gap[2]:.3e}")

    def captured():
        assert graphed._step_graph_off is None, graphed._step_graph_off
        assert graphed._step_graph is not None, "no step was captured"

    def warm_up_exact():
        assert graph_losses[:EAGER_STEPS] == eager_losses[:EAGER_STEPS], "the eager warm-up steps differ"

    def inside_the_eager_spread():
        # Twice the one sampled eager spread, as two draws of the same noise; none where eager repeats exactly.
        for label, own, eager in zip(("loss", "grad norm", "weights"), gap, spread, strict=True):
            assert own <= 2 * eager, f"the graphed run's {label} gap {own:.3e} exceeds twice eager's {eager:.3e}"

    record_check(checks, "captured", captured)
    record_check(checks, "warm_up_exact", warm_up_exact)
    record_check(checks, "graph_inside_the_eager_spread", inside_the_eager_spread)
    return {"checks": checks, "metrics": {"eager_spread": list(spread), "graph_gap": list(gap)}}


if __name__ == "__main__":
    run()
