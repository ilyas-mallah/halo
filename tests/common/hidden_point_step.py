"""A tiny Qwen3 trained through ``DistributedSFTTrainer`` on CPU over rows given one by one (token ids and, where a case
needs them, baked labels), once on the stock decoder and once with the SFT row's levers armed, for the hidden point
matrix: rows of any length, a batch of mixed lengths, an odd last micro batch, a window whose labels are all ignored."""

import math
import random
from dataclasses import dataclass, field

import torch
from datasets import Dataset
from transformers import Qwen3ForCausalLM
from trl import SFTConfig

from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.fp8_decoder import install_fp8_linears
from halo.models.families.qwen3 import apply_qwen3_patches
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.sft_collator import build_sft_collator
from tests.common.sft_shape_step import SEED, TOKEN_RANGE, VOCAB, stock_decoder_layer, tiny_qwen3_config
from tests.common.tiny_models import word_level_tokenizer

IGNORE = -100


@dataclass
class HiddenRecord:
    """Each logged step's entry (loss, grad_norm and every metric the trainer logged), why the step graph stayed off,
    and the weights."""

    history: list[dict]
    step_graph_off: str | None
    fp8_projections: int
    weights: dict[str, torch.Tensor] = field(repr=False)

    @property
    def losses(self) -> list[float]:
        return [float(entry["loss"]) for entry in self.history]

    @property
    def grad_norms(self) -> list[float]:
        return [float(entry["grad_norm"]) for entry in self.history]

    def non_finite_metrics(self) -> list[str]:
        """Every logged number that is NaN or infinite, as ``step: key``."""
        return [
            f"{index}: {key}"
            for index, entry in enumerate(self.history)
            for key, value in entry.items()
            if isinstance(value, float) and not math.isfinite(value)
        ]


def token_row(length: int, seed: int = 0, *, labels: str = "all") -> dict:
    """One row of ``length`` tokens. ``labels``: ``all`` leaves them to the collator (every position trained),
    ``none`` bakes a row whose labels are all ignored, ``last`` bakes a row with its last position the only label."""
    rng = random.Random(SEED + seed * 7919 + length)
    ids = [rng.randrange(*TOKEN_RANGE) for _ in range(length)]
    row = {"input_ids": ids}
    if labels == "none":
        row["labels"] = [IGNORE] * length
    elif labels == "last":
        row["labels"] = [IGNORE] * (length - 1) + ids[-1:]
    return row


def run_rows(
    rows: list[dict],
    batch_size: int,
    *,
    stack: bool,
    output_dir: str,
    max_length: int | None = None,
    steps: int | None = None,
) -> HiddenRecord:
    """Train ``steps`` steps (one per ``batch_size`` rows, the last batch holding what is left) over ``rows`` on the real
    SFT trainer; ``stack`` arms the fused add and norm and the FP8 projections as the script's default selects them."""
    steps = steps if steps is not None else -(-len(rows) // batch_size)
    if any("labels" in row for row in rows):
        # One column for the dataset: a row without baked labels trains every position, as the collator would have.
        rows = [row if "labels" in row else {**row, "labels": list(row["input_ids"])} for row in rows]
    longest = max(len(row["input_ids"]) for row in rows)
    max_length = max_length or longest
    config = tiny_qwen3_config(max(longest, max_length))
    with stock_decoder_layer():
        if stack:
            apply_qwen3_patches()
        torch.manual_seed(SEED)
        model = Qwen3ForCausalLM(config).to(torch.bfloat16)
        fp8_projections = install_fp8_linears(model, "auto", fp8_backward=True) if stack else 0
        tokenizer = word_level_tokenizer([f"w{index}" for index in range(VOCAB - 6)])
        parallelism = ParallelismConfig()
        args = SFTConfig(
            output_dir=output_dir,
            max_steps=steps,
            per_device_train_batch_size=batch_size,
            learning_rate=1e-3,
            lr_scheduler_type="constant",
            max_length=max_length,
            bf16=True,
            use_cpu=True,
            max_grad_norm=1.0,
            logging_steps=1,
            save_strategy="no",
            report_to=[],
            seed=SEED,
            data_seed=SEED,
            dataset_kwargs={"skip_prepare_dataset": True},
            remove_unused_columns=False,
            optim="adamw_torch_fused",
        )
        trainer = DistributedSFTTrainer(
            model=model,
            args=args,
            train_dataset=Dataset.from_list(rows),
            processing_class=tokenizer,
            data_collator=build_sft_collator(tokenizer, args, config, parallelism),
            parallelism_config=parallelism,
        )
        trainer.train()
    history = [entry for entry in trainer.state.log_history if "loss" in entry and "grad_norm" in entry]
    return HiddenRecord(
        history=history,
        step_graph_off=trainer._step_graph_off,
        fp8_projections=fp8_projections,
        weights={name: tensor.detach().float().clone() for name, tensor in trainer.model.named_parameters()},
    )
